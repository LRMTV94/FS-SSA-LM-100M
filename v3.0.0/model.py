# =====================================================================
#  FS^2-SSA v3.0 (Balanced K + Chunkwise Gated Delta + Spiking Head)
#  BPE GPT on FineWeb-Edu (~94M)
#  SPIKING RESIDUAL HIGHWAY EDITION (Membrane Shortcut / All-AC Block)
#
#  Single-file Colab script. Runtime > Change runtime type > GPU (A100)
#
#  When attention="ssa" with use_decay=True and data_decay=True:
#    uses GatedDeltaSpikingSelfAttention (Chunkwise WY in training,
#    exact O(1) recurrence in step() with spike-compatible eta).
#
#  Includes:
#    1) K_BALANCED per-site spike allocation (3, 4, 4, 3, 3, 3, 4)
#    2) Per-rung surrogate width c * max(T_i, h_i)
#    3) Decoupled AdamW param groups (no weight decay on FS / RMSNorm)
# =====================================================================

import glob
import json
import math
import os
import time
import urllib.request
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets import load_dataset

try:
    import tiktoken
except ImportError:
    raise SystemExit("pip install tiktoken")

# =====================================================================
#                 HARDWARE & ENVIRONMENT SETUP
# =====================================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")


def gamma_ladder(n_heads, w_min, w_max):
    r = (w_max / w_min) ** (1.0 / max(1, n_heads - 1))
    return [1.0 - 1.0 / (w_min * r ** h) for h in range(n_heads)]


# =====================================================================
#                 MODEL CONFIGURATION (~94M PARAMETERS)
#   94M:  D_MODEL=576, N_HEADS=9,  N_LAYER=16
#   200M: D_MODEL=896, N_HEADS=14, N_LAYER=16
# =====================================================================

BLOCK      = 1024
D_MODEL    = 576
N_HEADS    = 9
N_LAYER    = 16
MLP_RATIO  = 4
DROPOUT    = 0.0
CHUNK_SIZE = 64          # chunk size for Chunkwise WY in "ssa" (Gated Delta)

MAX_ITERS     = 10000    # target iterations
EVAL_INTERVAL = 250      # validation every 250 steps
EVAL_ITERS    = 80       # batches per evaluation: 80 x 8 = 640 sequences
MICRO_BATCH   = 4        # sequences per GPU forward
GRAD_ACCUM    = 16        # effective batch 64 sequences, 65,536 tokens per step
LR            = 1.0e-3   # peak learning rate
WARMUP        = 500      # linear warmup steps, 5% of 10k
MIN_LR        = 1.0e-4   # cosine floor, 10% of LR
GRAD_CLIP     = 1.0      # gradient norm clipping
SEEDS         = [1]

WIDTH          = 1.5      # surrogate half-width at start, in units of max(T_i, h_i)
WIDTH_END      = 1.0      # surrogate half-width at end of cosine
READOUT_SCALE  = 1.0      # r; neuron gain is r/s, spike count depends on s only
QK_SIGMA_MULT  = 0.75     # qk_scale  = this x measured std of RMSNormed Q/K/V
MLP_SIGMA_MULT = 1.0      # mlp_scale = this x measured std of MLP pre-activation

GEN_TOKENS      = 300
GEN_TEMPERATURE = 0.8
GEN_TOP_K       = 200

W_MIN = 8.0              # shortest window of the per-head decay ladder, in tokens
W_MAX = BLOCK            # longest window

GAMMA_MIN, GAMMA_MAX = 0.50, 0.9999

gamma_window = lambda g: float("inf") if g >= 1.0 else 1.0 / (1.0 - g)

K_SITES = ("in", "qk", "v", "o", "mlp_in", "mlp_act", "head")


def resolve_k(K):
    if isinstance(K, int):
        return {s: K for s in K_SITES}
    assert all(s in K for s in K_SITES), f"Missing K sites: {set(K_SITES) - set(K)}"
    return dict(K)


K_BALANCED = {"in": 3, "qk": 4, "v": 4, "o": 3, "mlp_in": 3, "mlp_act": 3, "head": 4}

# Configuration ladder:
# (name, attention, activation, K, signed, learnable, block, use_decay, gamma, data_decay)
CONFIGS = [
    ("ssa chunk bal3443-334 +/- L g var alpha data decay width sched spike head", "ssa", "fs", K_BALANCED, True, True, BLOCK, True, gamma_ladder(N_HEADS, W_MIN, W_MAX), True),
    # ("softmax + gelu 10k", "softmax", "gelu", 2, False, False, BLOCK, False, None, False),
]

# =====================================================================
#                     PATHS AND DIRECTORIES
# =====================================================================

USE_DRIVE = True

if USE_DRIVE:
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        OUT = "/content/drive/MyDrive/fsssa"
    except Exception as e:
        print(f"Drive not available ({e}), using local path.")
        OUT = "."
else:
    OUT = "."

os.makedirs(OUT, exist_ok=True)

TAG = "fineweb_100m"
DATASET_NAME = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"
TARGET_TOKENS = 500_000_000  # Token cache budget

TOKEN_PATH_TRAIN = f"{OUT}/{TAG}_train_gpt2.bin"
TOKEN_PATH_VAL = f"{OUT}/{TAG}_val_gpt2.bin"
META_PATH = f"{OUT}/training_meta_{TAG}.json"

lk = lambda s: s.replace(" ", "_").replace("/", "").replace("+", "p")
ckpt_path_of = lambda name, seed: f"{OUT}/ckpt_{TAG}_{lk(name)}_s{seed}.pt"
hist_path_of = lambda name, seed: f"{OUT}/history_{TAG}_{lk(name)}_s{seed}.json"


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# =====================================================================
#                DATASET LOADING & TOKENISATION (GPT-2 BPE)
# =====================================================================

tokenizer = tiktoken.get_encoding("gpt2")
VOCAB = tokenizer.n_vocab
EOT = tokenizer.eot_token
decode = lambda ids: tokenizer.decode([int(i) for i in ids])


def build_tokens(target_tokens=TARGET_TOKENS):
    if os.path.exists(TOKEN_PATH_TRAIN) and os.path.exists(TOKEN_PATH_VAL):
        print("Tokens loaded from local disk cache...")

        train_arr = np.fromfile(TOKEN_PATH_TRAIN, dtype=np.int32)
        val_arr = np.fromfile(TOKEN_PATH_VAL, dtype=np.int32)

        print(f"Cache loaded: Train {len(train_arr):,} | Val {len(val_arr):,} tokens")
        return torch.from_numpy(train_arr.astype(np.int64)), torch.from_numpy(val_arr.astype(np.int64))

    print(f"Streaming from Hugging Face ({DATASET_NAME})...")
    ds = load_dataset(DATASET_NAME, name=DATASET_CONFIG, split="train", streaming=True)

    all_tokens = []
    total_tokens = 0
    print(f"Tokenization (Target: {target_tokens:,} tokens)...")

    for entry in ds:
        text = entry["text"]
        tokens = tokenizer.encode_ordinary(text)
        tokens.append(EOT)
        all_tokens.extend(tokens)
        total_tokens += len(tokens)

        if total_tokens >= target_tokens:
            break

        if len(all_tokens) % 10_000_000 < 500:
            print(f"  Progress: {total_tokens:,} / {target_tokens:,} tokens...", flush=True)

    arr = np.asarray(all_tokens[:target_tokens], dtype=np.int32)
    n_train = int(0.9 * len(arr))

    train_arr = arr[:n_train]
    val_arr = arr[n_train:]

    train_arr.tofile(TOKEN_PATH_TRAIN)
    val_arr.tofile(TOKEN_PATH_VAL)

    print(f"Tokenization completed: {len(arr):,} tokens saved on disk.")
    return torch.from_numpy(train_arr.astype(np.int64)), torch.from_numpy(val_arr.astype(np.int64))


train_data, val_data = build_tokens(TARGET_TOKENS)

print(f"FineWeb-Edu (GPT-2 BPE): Vocab {VOCAB:,} | Train {len(train_data):,} | Val {len(val_data):,}")
print(f"  {MAX_ITERS} x {MICRO_BATCH*GRAD_ACCUM} x {BLOCK} = {MAX_ITERS*MICRO_BATCH*GRAD_ACCUM*BLOCK/1e6:.0f}M tokens")


def get_batch(split, block_size=None, generator=None):
    d = train_data if split == "train" else val_data
    if isinstance(block_size, int) and block_size > 10:
        blk = block_size
        g = generator if isinstance(generator, torch.Generator) else None
    elif isinstance(block_size, torch.Generator):
        g = block_size
        blk = BLOCK
    else:
        blk = block_size if block_size is not None else BLOCK
        g = generator if isinstance(generator, torch.Generator) else None

    ix = torch.randint(len(d) - blk - 1, (MICRO_BATCH,), generator=g)
    x = torch.stack([d[i:i + blk] for i in ix])
    y = torch.stack([d[i + 1:i + 1 + blk] for i in ix])
    return x.to(device), y.to(device)


# =====================================================================
#                    FS NEURONS & SPIKE ACCOUNTING
# =====================================================================

_SPIKE_ON = False
_WIDTH_SCALE = 1.0


def set_spike_counting(on):
    global _SPIKE_ON
    _SPIKE_ON = on


def set_width_scale(scale):
    global _WIDTH_SCALE
    _WIDTH_SCALE = scale


def reset_spike_stats(model):
    for m in model.modules():
        if hasattr(m, "spike_sum"):
            m.spike_sum, m.spike_n = 0.0, 0


def _record(module, spike_count):
    if not _SPIKE_ON:
        return
    sc = spike_count.detach()
    module.spike_sum += float(sc.sum().item())
    module.spike_n += int(sc.numel())


class TriangularSpike(torch.autograd.Function):

    ''' Heaviside step in forward pass; area-1 triangle of half-width `width` in backward pass. '''

    @staticmethod
    def forward(ctx, x, width):
        ctx.save_for_backward(x, width)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        x, width = ctx.saved_tensors
        return grad_out * torch.clamp(1.0 - x.abs() / width, min=0.0) / width, None


spike = TriangularSpike.apply


def fs_window(K, s):
    return s * (2 - 2.0 ** -(K - 1))


class FSNeuron(nn.Module):

    ''' Few-spike neuron with fixed ladders and per-rung surrogate width c * max(T_i, h_i). '''

    def __init__(self, K, width, threshold_scale, readout_scale):
        super().__init__()
        self.K = K
        self.width = width
        self.threshold_scale = threshold_scale
        self.readout_scale = readout_scale
        self.spike_sum = 0.0
        self.spike_n = 0

        geom = 2.0 ** -(torch.arange(K, dtype=torch.float32))
        self.register_buffer("T", threshold_scale * geom.clone())
        self.register_buffer("h", threshold_scale * geom.clone())
        self.register_buffer("d", readout_scale * geom.clone())

    def forward(self, x):
        w = self.width * _WIDTH_SCALE * torch.maximum(self.T, self.h)
        v = x
        out = torch.zeros_like(x)
        cnt = torch.zeros_like(x)

        for i in range(self.K):
            s = spike(v - self.T[i], w[i])
            out = out + s * self.d[i]
            v = v - s * self.h[i]
            cnt = cnt + s
        _record(self, cnt)
        return out


class LearnableFSNeuron(nn.Module):

    ''' Few-spike neuron with learnable ladders and per-rung surrogate width c * max(T_i, h_i). '''

    def __init__(self, K, surrogate_width, threshold_scale, readout_scale, per_channel, n_channels):
        super().__init__()
        self.K = K
        self.width = surrogate_width
        self.per_channel = per_channel
        self.threshold_scale = threshold_scale
        self.readout_scale = readout_scale
        self.spike_sum = 0.0
        self.spike_n = 0

        geom = 2.0 ** -(torch.arange(K, dtype=torch.float32))
        raw_thr = self._invert(threshold_scale * geom)
        raw_out = self._invert(readout_scale * geom)

        if per_channel:
            raw_thr = raw_thr[:, None].repeat(1, n_channels)
            raw_out = raw_out[:, None].repeat(1, n_channels)

        self.raw_T = nn.Parameter(raw_thr.clone())
        self.raw_h = nn.Parameter(raw_thr.clone())
        self.raw_d = nn.Parameter(raw_out.clone())

    @staticmethod
    def _invert(values):
        increments = torch.cat([values[:-1] - values[1:], values[-1:]])
        return torch.log(torch.expm1(increments.clamp(min=1e-6)))

    @staticmethod
    def _ladder(raw):
        inc = F.softplus(raw)
        return inc.flip(0).cumsum(0).flip(0)

    def thresholds(self):
        return (self._ladder(self.raw_T), self._ladder(self.raw_d), self._ladder(self.raw_h))

    def forward(self, x):
        T, d, h = self.thresholds()
        w = self.width * _WIDTH_SCALE * torch.maximum(T, h).detach()
        v = x
        out = torch.zeros_like(x)
        cnt = torch.zeros_like(x)

        for i in range(self.K):
            s = spike(v - T[i], w[i])
            out = out + s * d[i]
            v = v - s * h[i]
            cnt = cnt + s
        _record(self, cnt)
        return out

    def ladder_stats(self):
        T, _, _ = self.thresholds()
        if self.per_channel:
            return {"T_mean": T.mean(dim=1).tolist(), "T_std": T.std(dim=1).tolist()}
        return {"T": T.tolist()}


def make_fs(K, width, threshold_scale, readout_scale, learnable, per_channel, n_channels):
    if learnable:
        return LearnableFSNeuron(K, width, threshold_scale, readout_scale, per_channel, n_channels)
    return FSNeuron(K, width, threshold_scale, readout_scale)


class SignedFSNeuron(nn.Module):

    ''' Bipolar ON/OFF pair: out = alpha * (FS(x) - FS(-x)), with a learnable gain alpha per channel '''

    def __init__(self, K, width, threshold_scale, readout_scale, learnable, per_channel, n_channels):
        super().__init__()
        self.K = K
        self.width = width
        self.fs_on = make_fs(K, width, threshold_scale, readout_scale, learnable, per_channel, n_channels)
        self.fs_off = make_fs(K, width, threshold_scale, readout_scale, learnable, per_channel, n_channels)
        self.alpha1 = nn.Parameter(0.1 + 0.9 * torch.rand(n_channels))

    def forward(self, x):
        return self.alpha1 * (self.fs_on(x) - self.fs_off(-x))


def make_activation(kind, K, width, threshold_scale, readout_scale, learnable, per_channel, n_channels):
    if kind == "gelu":
        return nn.GELU()
    if kind == "fs":
        return make_fs(K, width, threshold_scale, readout_scale, learnable, per_channel, n_channels)
    raise ValueError(f"unknown activation: {kind}")


# =====================================================================
#                    CORE TRANSFORMER BLOCKS
# =====================================================================


class RMSNorm(nn.Module):

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class CausalSelfAttention(nn.Module):

    def __init__(self, d_model, n_heads, dropout, block):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(block, block, dtype=torch.bool)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        h = lambda t: t.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = h(q), h(k), h(v)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(~self.mask[:T, :T], float("-inf")).softmax(dim=-1)
        att = self.attn_drop(att)
        return self.resid_drop(self.proj((att @ v).transpose(1, 2).reshape(B, T, C)))


class CausalSpikingSelfAttention(nn.Module):

    ''' Base Softmax-free causal spiking attention (used for fixed-decay / sanity checks). '''

    def __init__(self, d_model, n_heads, K, width, qk_scale, readout_scale, signed, learnable, dropout, block, use_decay, gamma, w_min=W_MIN, w_max=W_MAX):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.attn_scale = 1.0 / math.sqrt(self.d_head)
        self.signed = signed
        self.learnable = learnable
        self.recurrent = False

        k = resolve_k(K)

        self.norm_in = RMSNorm(d_model)
        self.fs_in = SignedFSNeuron(k["in"], width, qk_scale, readout_scale, learnable, True, d_model)

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.norm_q = RMSNorm(d_model)
        self.norm_k = RMSNorm(d_model)
        self.norm_v = RMSNorm(d_model)

        def enc(k_val):
            if signed:
                return SignedFSNeuron(k_val, width, qk_scale, readout_scale, learnable, True, d_model)
            return make_fs(k_val, width, qk_scale, readout_scale, learnable, True, d_model)

        self.fs_q = enc(k["qk"])
        self.fs_k = enc(k["qk"])
        self.fs_v = make_fs(k["v"], width, qk_scale, readout_scale, learnable, True, d_model)

        self.norm_o = RMSNorm(d_model)
        self.fs_o = SignedFSNeuron(k["o"], width, qk_scale, readout_scale, learnable, True, d_model)
        self.resid_drop = nn.Dropout(dropout)

        self.register_buffer("mask", torch.tril(torch.ones(block, block)))
        self.register_buffer("n_keys", torch.arange(1, block + 1, dtype=torch.float32))

        self.use_decay = use_decay
        self.gammas = None

        if use_decay:
            if gamma is None:
                self.gammas = gamma_ladder(n_heads, w_min, w_max if w_max is not None else block / 2)
            elif isinstance(gamma, (int, float)):
                self.gammas = [float(gamma)] * n_heads
            else:
                self.gammas = [float(g) for g in gamma]

            assert len(self.gammas) == n_heads, f"Needed {n_heads} gamma, have {len(self.gammas)}"
            assert all(0.0 < g <= 1.0 for g in self.gammas), "gamma out of interval (0, 1]"

            g = torch.tensor(self.gammas, dtype=torch.float32)[:, None, None]
            idx = torch.arange(block, dtype=torch.float32)

            dist = (idx[:, None] - idx[None, :]).clamp(min=0)
            D = torch.pow(g, dist[None]) * self.mask
            self.register_buffer("decay", D)
            self.register_buffer("decay_sum", D.sum(-1, keepdim=True))

    def decay_stats(self):
        if not self.use_decay:
            return None
        return {"gamma": [round(g, 5) for g in self.gammas], "window": [round(gamma_window(g), 1) for g in self.gammas], "learned": False}

    def gamma_per_head(self):
        if self.use_decay:
            return self.decay[:, 1, 0]
        return torch.ones(self.n_heads, device=self.mask.device, dtype=self.mask.dtype)

    def encode(self, x):
        s_in = self.fs_in(self.norm_in(x))
        q, k, v = self.qkv(s_in).chunk(3, dim=-1)
        return self.fs_q(self.norm_q(q)), self.fs_k(self.norm_k(k)), self.fs_v(self.norm_v(v))

    def mix_parallel(self, q, k, v):
        T = q.shape[2]
        att = (q @ k.transpose(-2, -1)) * self.attn_scale
        if self.use_decay:
            att = att * self.decay[None, :, :T, :T]
            att = att / self.decay_sum[None, :, :T]
        else:
            att = att * self.mask[:T, :T]
            att = att / self.n_keys[:T][None, None, :, None]
        return att @ v

    def mix_recurrent(self, q, k, v):
        B, H, T, Dh = q.shape
        g = self.gamma_per_head().to(q.dtype)[None, :, None, None]
        S = q.new_zeros(B, H, Dh, Dh)
        Z = q.new_zeros(B, H, 1, 1)
        out = []
        for t in range(T):
            S = g * S + k[:, :, t, :, None] * v[:, :, t, None, :]
            Z = g * Z + 1.0
            out.append((q[:, :, t, None, :] @ S) * self.attn_scale / Z)
        return torch.cat(out, dim=2)

    def step(self, x_t, state):
        B, C = x_t.shape
        H, Dh = self.n_heads, self.d_head

        s_in = self.fs_in(self.norm_in(x_t))
        q, k, v = self.qkv(s_in).chunk(3, dim=-1)

        q = self.fs_q(self.norm_q(q)).reshape(B, H, Dh)
        k = self.fs_k(self.norm_k(k)).reshape(B, H, Dh)
        v = self.fs_v(self.norm_v(v)).reshape(B, H, Dh)

        g = self.gamma_per_head().to(x_t.dtype)[None, :, None, None]
        S, Z = (x_t.new_zeros(B, H, Dh, Dh), x_t.new_zeros(B, H, 1, 1)) if state is None else state
        S = g * S + k[..., :, None] * v[..., None, :]
        Z = g * Z + 1.0
        o = (q[..., None, :] @ S) * self.attn_scale / Z

        o_spikes = self.fs_o(self.norm_o(o.reshape(B, C)))
        return self.resid_drop(self.proj(o_spikes)), (S, Z)

    def forward(self, x):
        B, T, C = x.shape
        h = lambda t: t.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k, v = (h(t) for t in self.encode(x))
        o = self.mix_recurrent(q, k, v) if self.recurrent else self.mix_parallel(q, k, v)
        o_flat = o.transpose(1, 2).reshape(B, T, C)
        o_spikes = self.fs_o(self.norm_o(o_flat))
        return self.resid_drop(self.proj(o_spikes))


# =====================================================================
#        DATA-DEPENDENT DECAY & GATED DELTA CHUNKWISE WY ("ssa")
# =====================================================================

class DataDecay(nn.Module):

    ''' log gamma per token and head, from the spike input of W_qkv; at init it is the fixed ladder '''

    def __init__(self, d_model, n_heads, gammas):
        super().__init__()
        g = torch.tensor(gammas, dtype=torch.float32).clamp(max=1.0 - 1e-6)
        self.register_buffer("base", torch.log(torch.expm1(-torch.log(g))))
        self.weight = nn.Parameter(torch.zeros(n_heads, d_model))
        self.bias = nn.Parameter(torch.zeros(n_heads))

    def forward(self, s):
        return -F.softplus(F.linear(s, self.weight, self.bias) + self.base)


class BetaGate(nn.Module):

    ''' Write/erase rate beta in (0, 1) from spike input s_in; starts at 0.5.
    Stored as raw weight/bias (not nn.Linear) so FSGPT._init leaves them at 0. '''

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_heads, d_model))
        self.bias = nn.Parameter(torch.zeros(n_heads))

    def forward(self, s):
        return torch.sigmoid(F.linear(s, self.weight, self.bias))


class ChunkDeltaSpikingSelfAttention(CausalSpikingSelfAttention):

    ''' Softmax-free Gated Delta Rule Spiking Self-Attention (assigned to attention="ssa").
    Training form uses exact Chunkwise WY representation (CHUNK_SIZE=64);
    step() and mix_recurrent() compute the exact O(1) delta update per token. '''

    def __init__(self, d_model, n_heads, K, width, qk_scale, readout_scale, signed, learnable, dropout, block, use_decay, gamma, w_min=W_MIN, w_max=W_MAX, chunk_size=CHUNK_SIZE):
        super().__init__(d_model, n_heads, K, width, qk_scale, readout_scale, signed, learnable, dropout, block, use_decay, gamma, w_min, w_max)
        assert use_decay, "the gate starts from the decay ladder: use_decay must be on"
        self.chunk_size = chunk_size
        self.gate = DataDecay(d_model, n_heads, self.gammas)
        self.beta_gate = BetaGate(d_model, n_heads)

        del self.decay
        del self.decay_sum

    def decay_stats(self):
        return {"gamma": [round(g, 5) for g in self.gammas], "window": [round(gamma_window(g), 1) for g in self.gammas], "learned": True, "delta_chunk": self.chunk_size}

    def gamma_per_head(self):
        return torch.exp(-F.softplus(self.gate.base + self.gate.bias))

    def encode(self, x):
        s_in = self.fs_in(self.norm_in(x))
        q, k, v = self.qkv(s_in).chunk(3, dim=-1)
        return (
            self.fs_q(self.norm_q(q)),
            self.fs_k(self.norm_k(k)),
            self.fs_v(self.norm_v(v)),
            self.gate(s_in),
            self.beta_gate(s_in),
        )

    def mix_parallel(self, q, k, v, log_g, beta):

        B, H, T, Dh = q.shape
        acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        C = min(self.chunk_size, max(1, T))
        T_pad = ((T + C - 1) // C) * C
        pad = T_pad - T

        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            log_g = F.pad(log_g, (0, pad))
            beta = F.pad(beta, (0, pad))

        N = T_pad // C
        qc = q.to(acc_dtype).view(B, H, N, C, Dh)
        kc = k.to(acc_dtype).view(B, H, N, C, Dh)
        vc = v.to(acc_dtype).view(B, H, N, C, Dh)

        lg = log_g.to(acc_dtype).view(B, H, N, C)
        bt = beta.to(acc_dtype).view(B, H, N, C)

        eta = bt / (kc.pow(2).sum(dim=-1) + 1e-6)

        c = lg.cumsum(dim=-1)
        g_from_start = torch.exp(c)
        g_to_end = torch.exp(c[..., -1:] - c)
        g_chunk_total = torch.exp(c[..., -1])

        mask_c = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool))
        mask_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
        diff = c[..., :, None] - c[..., None, :]
        D_c = torch.exp(diff.masked_fill(~mask_c, float("-inf")))
        D_strict = torch.exp(diff.masked_fill(~mask_strict, float("-inf")))

        KK = kc @ kc.transpose(-2, -1)
        M = eta[..., :, None] * D_strict * KK
        eye = torch.eye(C, device=q.device, dtype=acc_dtype)
        A = eye + M

        rhs_v = eta[..., None] * vc
        rhs_k = (eta * g_from_start)[..., None] * kc
        sol = torch.linalg.solve_triangular(A, torch.cat([rhs_v, rhs_k], dim=-1), upper=False, unitriangular=True)
        U_all, Wb_all = sol.split(Dh, dim=-1)

        QK_D = (qc @ kc.transpose(-2, -1)) * D_c
        K_end = g_to_end[..., None] * kc

        S = q.new_zeros(B, H, Dh, Dh, dtype=acc_dtype)
        outs = []
        for n in range(N):
            W = U_all[:, :, n] - Wb_all[:, :, n] @ S
            o_inter = g_from_start[:, :, n, :, None] * (qc[:, :, n] @ S)
            o_intra = QK_D[:, :, n] @ W
            outs.append((o_inter + o_intra) * self.attn_scale)
            S = g_chunk_total[:, :, n, None, None] * S + K_end[:, :, n].transpose(-2, -1) @ W

        return torch.cat(outs, dim=2)[:, :, :T, :].to(q.dtype)

    def mix_recurrent(self, q, k, v, log_g, beta):
        B, H, T, Dh = q.shape
        S = q.new_zeros(B, H, Dh, Dh)
        outs = []

        for t in range(T):
            g = log_g[:, :, t, None, None].exp()
            b = beta[:, :, t, None]
            kt, vt, qt = k[:, :, t], v[:, :, t], q[:, :, t]

            eta = b / (kt.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
            S_dec = g * S
            v_hat = (kt[:, :, None, :] @ S_dec).squeeze(-2)
            scaled_err = eta * (vt - v_hat)
            S = S_dec + kt[..., :, None] * scaled_err[..., None, :]
            outs.append((qt[:, :, None, :] @ S) * self.attn_scale)
        return torch.cat(outs, dim=2)

    def step(self, x_t, state):
        B, C = x_t.shape
        H, Dh = self.n_heads, self.d_head

        s_in = self.fs_in(self.norm_in(x_t))
        q, k, v = self.qkv(s_in).chunk(3, dim=-1)

        q = self.fs_q(self.norm_q(q)).reshape(B, H, Dh)
        k = self.fs_k(self.norm_k(k)).reshape(B, H, Dh)
        v = self.fs_v(self.norm_v(v)).reshape(B, H, Dh)

        g = self.gate(s_in).exp()[..., None, None]
        b = self.beta_gate(s_in)[..., None]

        S = x_t.new_zeros(B, H, Dh, Dh) if state is None else state
        eta = b / (k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        S_dec = g * S
        v_hat = (k[:, :, None, :] @ S_dec).squeeze(-2)
        scaled_err = eta * (v - v_hat)
        S = S_dec + k[..., :, None] * scaled_err[..., None, :]
        o = (q[:, :, None, :] @ S).squeeze(-2) * self.attn_scale

        o_spikes = self.fs_o(self.norm_o(o.reshape(B, C)))
        return self.resid_drop(self.proj(o_spikes)), S

    def forward(self, x):
        B, T, C = x.shape
        h = lambda t: t.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k, v, log_g, beta = self.encode(x)
        q, k, v = h(q), h(k), h(v)
        log_g = log_g.transpose(1, 2)
        beta = beta.transpose(1, 2)

        o = self.mix_recurrent(q, k, v, log_g, beta) if self.recurrent else self.mix_parallel(q, k, v, log_g, beta)
        o_flat = o.transpose(1, 2).reshape(B, T, C)
        o_spikes = self.fs_o(self.norm_o(o_flat))
        return self.resid_drop(self.proj(o_spikes))


class SpikingMLP(nn.Module):

    def __init__(self, d_model, hidden, K, width, in_scale, scale, readout_scale, learnable, dropout):
        super().__init__()
        k = resolve_k(K)

        self.norm = RMSNorm(d_model)
        self.fs_in = SignedFSNeuron(k["mlp_in"], width, in_scale, readout_scale, learnable, True, d_model)
        self.fc1 = nn.Linear(d_model, hidden)

        self.act = make_activation("fs", k["mlp_act"], width, scale, readout_scale, learnable, True, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        s_in = self.fs_in(self.norm(x))
        h = self.fc1(s_in)
        h_spikes = self.act(h)
        return self.drop(self.fc2(h_spikes))


class Block(nn.Module):

    def __init__(self, d_model, n_heads, attention, activation, K, width, qk_scale, mlp_scale, readout_scale, signed, learnable, dropout, block, use_decay, gamma, data_decay):
        super().__init__()
        hidden = d_model * MLP_RATIO

        if attention == "softmax":
            self.norm1 = RMSNorm(d_model)
            self.attn = CausalSelfAttention(d_model, n_heads, dropout, block)
            self.norm2 = RMSNorm(d_model)

            self.mlp = nn.Sequential(
                nn.Linear(d_model, hidden),
                make_activation(activation, resolve_k(K)["mlp_act"], width, mlp_scale, readout_scale, learnable, True, hidden),
                nn.Linear(hidden, d_model),
                nn.Dropout(dropout),
            )
            self.is_spiking_highway = False

        elif attention == "ssa":
            attn_cls = ChunkDeltaSpikingSelfAttention if (use_decay and data_decay) else CausalSpikingSelfAttention
            self.attn = attn_cls(d_model, n_heads, K, width, qk_scale, readout_scale, signed, learnable, dropout, block, use_decay, gamma)
            self.mlp = SpikingMLP(d_model, hidden, K, width, qk_scale, mlp_scale, readout_scale, learnable, dropout)
            self.is_spiking_highway = True

        else:
            raise ValueError(attention)

    def forward(self, x):
        if self.is_spiking_highway:
            x = x + self.attn(x)
            x = x + self.mlp(x)
        else:
            x = x + self.attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
        return x


class FSGPT(nn.Module):

    def __init__(self, attention, activation, K, signed, learnable, qk_scale, mlp_scale, block, use_decay, gamma, data_decay):
        super().__init__()
        self.block = block
        self.tok = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(block, D_MODEL)
        self.drop = nn.Dropout(DROPOUT)

        self.blocks = nn.ModuleList([
            Block(D_MODEL, N_HEADS, attention, activation, K, WIDTH, qk_scale, mlp_scale, READOUT_SCALE, signed, learnable, DROPOUT, block, use_decay, gamma, data_decay)
            for _ in range(N_LAYER)
        ])

        self.norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

        # Spiking output head
        self.fs_head = None
        if attention == "ssa":
            rng = torch.get_rng_state()
            k = resolve_k(K)
            self.fs_head = SignedFSNeuron(k["head"], WIDTH, qk_scale, READOUT_SCALE, learnable, True, D_MODEL)
            torch.set_rng_state(rng)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def read_head(self, x):
        h = self.norm(x)
        if self.fs_head is not None:
            h = self.fs_head(h)
        return self.head(h)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        for blk in self.blocks:
            x = blk(x)
        logits = self.read_head(x)

        if targets is None:
            return logits, None

        loss = F.cross_entropy(logits.view(-1, VOCAB), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block:])
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
        return idx

    def set_recurrent(self, on=True):
        for blk in self.blocks:
            if isinstance(blk.attn, CausalSpikingSelfAttention):
                blk.attn.recurrent = on
        return self

    def step(self, idx_t, t, states):
        x = self.drop(self.tok(idx_t) + self.pos.weight[t])
        new_states = []
        for blk, st in zip(self.blocks, states):
            if blk.is_spiking_highway:
                a, st = blk.attn.step(x, st)
                x = x + a
                x = x + blk.mlp(x)
            else:
                a, st = blk.attn.step(blk.norm1(x), st)
                x = x + a
                x = x + blk.mlp(blk.norm2(x))
            new_states.append(st)
        return self.read_head(x), new_states

    @torch.no_grad()
    def generate_recurrent(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        assert all(isinstance(b.attn, CausalSpikingSelfAttention) for b in self.blocks), "SSA model only"
        assert idx.shape[1] + max_new_tokens <= self.block, "Position bound reached"

        states = [None] * len(self.blocks)
        for t in range(idx.shape[1]):
            logits, states = self.step(idx[:, t], t, states)

        for i in range(max_new_tokens):
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
            if i < max_new_tokens - 1:
                logits, states = self.step(nxt[:, 0], idx.shape[1] - 1, states)
        return idx

    def spike_stats(self):
        leaves = lambda m: [x for x in m.modules() if isinstance(x, (FSNeuron, LearnableFSNeuron))]

        def rate(sites):
            tot, cnt = 0.0, 0
            for s in sites:
                ls = leaves(s)
                if not ls or ls[0].spike_n == 0:
                    continue
                tot += sum(x.spike_sum for x in ls)
                cnt += ls[0].spike_n
            return tot / cnt if cnt else float("nan")

        attn, mlp = [], []
        for blk in self.blocks:
            if blk.is_spiking_highway:
                attn += [getattr(blk.attn, nm) for nm in ("fs_in", "fs_q", "fs_k", "fs_v", "fs_o") if getattr(blk.attn, nm, None) is not None]
                mlp += [blk.mlp.fs_in, blk.mlp.act]
            else:
                attn += [getattr(blk.attn, nm) for nm in ("fs_q", "fs_k", "fs_v") if getattr(blk.attn, nm, None) is not None]
                if leaves(blk.mlp[1]):
                    mlp.append(blk.mlp[1])

        stats = {"attention": rate(attn), "mlp": rate(mlp)}
        if self.fs_head is not None:
            stats["head"] = rate([self.fs_head])
        return stats

    def decay_stats(self):
        return [blk.attn.decay_stats() for blk in self.blocks if getattr(blk.attn, "use_decay", False)]


# =====================================================================
#                 THRESHOLD CALIBRATION AND CHECKS
# =====================================================================


@torch.no_grad()
def measure_scales():
    torch.manual_seed(0)
    m = FSGPT("ssa", "fs", 2, False, False, QK_SIGMA_MULT, 1.0, BLOCK, False, None, False).to(device)
    qkv, pre = [], []
    hq = m.blocks[0].attn.norm_q.register_forward_hook(lambda mo, i, o: qkv.append(o.std().item()))
    hm = m.blocks[0].mlp.fc1.register_forward_hook(lambda mo, i, o: pre.append(o.std().item()))
    m.eval()
    for _ in range(4):
        m(get_batch("train")[0])
    hq.remove()
    hm.remove()
    del m
    return float(sum(qkv) / len(qkv)), float(sum(pre) / len(pre))


SIGMA_QK, SIGMA_MLP = measure_scales()
QK_SCALE = QK_SIGMA_MULT * SIGMA_QK
MLP_SCALE = MLP_SIGMA_MULT * SIGMA_MLP

print(f"\nmeasured std  Q/K/V after RMSNorm {SIGMA_QK:.4f} | MLP pre-activation {SIGMA_MLP:.4f}")
print(f"derived  qk_scale {QK_SCALE:.4f} ({QK_SIGMA_MULT:g} sigma) | mlp_scale {MLP_SCALE:.4f} ({MLP_SIGMA_MULT:g} sigma)")


def sanity_checks():
    print("\n--- FS & Chunk Delta sanity checks ---")
    x = torch.randn(4000, 8)

    for k in (1, 2, 3):
        a = make_fs(k, WIDTH, QK_SCALE, READOUT_SCALE, False, True, 8)
        b = make_fs(k, WIDTH, QK_SCALE, READOUT_SCALE, True, True, 8)
        err = (a(x) - b(x)).abs().max().item()
        assert err < 1e-5, f"K={k}: learnable does not start from fixed ({err:.2e})"
    print(f"  learnable == fixed at init : OK (max err {err:.2e})")

    hi = fs_window(2, QK_SCALE)
    z = hi * torch.rand(4000, 8)
    u = make_fs(2, WIDTH, QK_SCALE, QK_SCALE, False, True, 8)
    c = make_fs(2, WIDTH, QK_SCALE, READOUT_SCALE, False, True, 8)
    assert (c(z) - (READOUT_SCALE / QK_SCALE) * u(z)).abs().max() < 1e-5, "r is not a pure gain"
    print(f"  r is a pure gain           : OK ({READOUT_SCALE / QK_SCALE:.2f}x)")

    m_sg = FSGPT("ssa", "fs", 2, True, False, QK_SCALE, MLP_SCALE, BLOCK, False, None, False)
    n_sg = sum(isinstance(b.attn.fs_q, SignedFSNeuron) and isinstance(b.attn.fs_k, SignedFSNeuron) for b in m_sg.blocks)
    assert n_sg == N_LAYER, "`signed` is not reaching Q and K"
    print(f"  signed reaches Q and K     : OK ({n_sg}/{N_LAYER} layers)")

    seen = []
    hook = m_sg.head.register_forward_hook(lambda mo, i, o: seen.append(i[0].detach()))
    with torch.no_grad():
        m_sg(torch.randint(0, VOCAB, (2, 64)))
    hook.remove()
    h_in = seen[0].reshape(-1, D_MODEL)
    levels = max(torch.unique(h_in[:, c_idx]).numel() for c_idx in range(D_MODEL))
    assert isinstance(m_sg.fs_head, SignedFSNeuron) and levels <= 2 ** 3 - 1
    print(f"  head reads spikes          : OK (at most {levels} values per channel at K=2)")
    del m_sg

    g = gamma_ladder(N_HEADS, W_MIN, W_MAX)
    for data_decay, cls in ((False, CausalSpikingSelfAttention), (True, ChunkDeltaSpikingSelfAttention)):
        m_dd = FSGPT("ssa", "fs", 2, True, False, QK_SCALE, MLP_SCALE, BLOCK, True, g, data_decay)
        assert sum(type(b.attn) is cls for b in m_dd.blocks) == N_LAYER
        del m_dd
    print("  ssa kind reaches blocks    : OK (fixed and chunk-delta)")

    m_bal = FSGPT("ssa", "fs", K_BALANCED, True, True, QK_SCALE, MLP_SCALE, BLOCK, True, g, True)
    assert m_bal.blocks[0].attn.fs_q.K == 4 and m_bal.blocks[0].attn.fs_k.K == 4
    assert m_bal.blocks[0].attn.fs_v.K == 4
    assert m_bal.blocks[0].attn.fs_in.K == 3 and m_bal.blocks[0].attn.fs_o.K == 3
    assert m_bal.blocks[0].mlp.fs_in.K == 3 and m_bal.blocks[0].mlp.act.K == 3
    assert m_bal.fs_head.K == 4
    del m_bal
    print("  balanced K sites           : OK")

    # Causality check on ChunkDeltaSpikingSelfAttention (non-multiple T=137)
    torch.manual_seed(0)
    m = FSGPT("ssa", "fs", K_BALANCED, True, True, QK_SCALE, MLP_SCALE, BLOCK, True, g, True).to(device).eval()
    with torch.no_grad():
        a = torch.randint(0, VOCAB, (2, 137), device=device)
        b = a.clone()
        b[:, 65:] = torch.randint(0, VOCAB, (2, 72), device=device)
        d = (m(a)[0][:, :65] - m(b)[0][:, :65]).abs().max().item()
    assert d < 1e-4, f"causality violated: {d:.2e}"
    print(f"  causal mask (chunk delta)  : OK (max leak {d:.2e})")
    del m

    # Exact float64 equivalence: Chunkwise WY vs recurrent vs step()
    torch.manual_seed(0)
    da = ChunkDeltaSpikingSelfAttention(64, 4, K_BALANCED, WIDTH, QK_SCALE, READOUT_SCALE, True, True, 0.0, 256, True, gamma_ladder(4, W_MIN, 256), chunk_size=CHUNK_SIZE).double()
    nn.init.normal_(da.gate.weight, std=0.1)
    nn.init.normal_(da.beta_gate.weight, std=0.2)
    x64 = torch.randn(2, 137, 64, dtype=torch.float64)

    with torch.no_grad():
        da.recurrent = False
        y_par = da(x64)
        da.recurrent = True
        y_rec = da(x64)
        st, outs = None, []
        for t in range(x64.shape[1]):
            yt, st = da.step(x64[:, t], st)
            outs.append(yt)
        y_step = torch.stack(outs, dim=1)
    err_rec = (y_par - y_rec).abs().max().item()
    err_stp = (y_par - y_step).abs().max().item()
    assert err_rec < 1e-11 and err_stp < 1e-11, f"Chunk Delta equivalence mismatch: {err_rec:.2e}, {err_stp:.2e}"
    print(f"  chunk WY == recurrent/step : OK (float64 max err {max(err_rec, err_stp):.2e})")

    # Backward gradient flow check through solve_triangular & BetaGate
    da32 = ChunkDeltaSpikingSelfAttention(64, 4, K_BALANCED, WIDTH, QK_SCALE, READOUT_SCALE, True, True, 0.0, 256, True, gamma_ladder(4, W_MIN, 256), chunk_size=CHUNK_SIZE).to(device)
    x32 = torch.randn(2, 137, 64, device=device, requires_grad=True)
    da32(x32).pow(2).mean().backward()
    assert x32.grad is not None and torch.isfinite(x32.grad).all()
    for p_name, p in da32.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {p_name}"
    del da32
    print("  chunk WY backward grads    : OK (all finite)")

    for c_val in (WIDTH, WIDTH_END):
        w = torch.full((1,), c_val * QK_SCALE, dtype=torch.float64)
        xg = torch.linspace(-3.0, 3.0, 60001, dtype=torch.float64, requires_grad=True)
        spike(xg, w).sum().backward()
        area = (xg.grad.sum() * (xg[1] - xg[0])).item()
        assert abs(area - 1.0) < 1e-3, f"surrogate area {area:.4f} at width {c_val} s"
    print(f"  surrogate area 1           : OK at {WIDTH} s and {WIDTH_END} s")
    print("--- end checks ---\n")


sanity_checks()

# =====================================================================
#                 TRAINING METADATA VERIFICATION
# =====================================================================

CURRENT_SETUP = {
    "tag": TAG,
    "vocab": VOCAB,
    "d_model": D_MODEL,
    "n_layer": N_LAYER,
    "n_heads": N_HEADS,
    "block": BLOCK,
    "eff_batch": MICRO_BATCH * GRAD_ACCUM,
    "lr": LR,
    "min_lr": MIN_LR,
    "warmup": WARMUP,
    "max_iters": MAX_ITERS,
}


def verify_and_update_metadata():
    if os.path.exists(META_PATH):
        with open(META_PATH, "r") as f:
            saved_meta = json.load(f)

        arch_keys = ["vocab", "d_model", "n_layer", "n_heads", "block"]
        for k in arch_keys:
            if saved_meta.get(k) != CURRENT_SETUP[k]:
                raise SystemExit(
                    f"Architecture mismatch for parameter '{k}'.\n"
                    f"  On disk: {saved_meta.get(k)} | Current: {CURRENT_SETUP[k]}\n"
                    f"Change TAG or remove {META_PATH} to start a new architecture."
                )

        prev_iters = saved_meta.get("max_iters", 0)
        if MAX_ITERS > prev_iters:
            print(f"Extending budget: {prev_iters} -> {MAX_ITERS} iterations.")
        elif MAX_ITERS < prev_iters:
            print(f"Warning: MAX_ITERS ({MAX_ITERS}) is lower than previous target ({prev_iters}).")

    atomic_json(CURRENT_SETUP, META_PATH)
    print(f"Training metadata saved to: {META_PATH}")


verify_and_update_metadata()

# =====================================================================
#                          SCHEDULER & LOSS
# =====================================================================


def lr_at(it):
    if it < WARMUP:
        return LR * (it + 1) / WARMUP
    r = min(1.0, max(0.0, (it - WARMUP) / max(1, MAX_ITERS - WARMUP)))
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * r))


def width_scale_at(it):
    if it < WARMUP:
        return 1.0
    end = WIDTH_END / WIDTH
    return end + (1.0 - end) * (lr_at(it) - MIN_LR) / (LR - MIN_LR)


print("surrogate half-width: " + ", ".join(f"{WIDTH * width_scale_at(i):.2f} s at {i}" for i in (0, WARMUP, MAX_ITERS // 2, 3 * MAX_ITERS // 4, MAX_ITERS)))


@torch.no_grad()
def estimate_loss(model, block):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)
        for i in range(EVAL_ITERS):
            x, y = get_batch(split, block)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# =====================================================================
#                     TRAINING SINGLE RUN
# =====================================================================


def train_single_run(name, attention, activation, K, signed, learnable, block, use_decay, gamma, data_decay, seed):
    torch.manual_seed(seed)
    model = FSGPT(attention, activation, K, signed, learnable, QK_SCALE, MLP_SCALE, block, use_decay, gamma, data_decay).to(device)

    decay_params, no_decay_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ("gate." in n and "beta_gate." not in n) or (p.ndim >= 2 and "raw_" not in n):
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.15},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=LR,
        betas=(0.9, 0.999),
    )

    hist = []
    best = {"val": float("inf"), "iter": -1, "train": float("nan")}
    start_it = 0
    resumed_at = -1

    pt_file = ckpt_path_of(name, seed)
    json_hist_file = hist_path_of(name, seed)

    past = None
    if os.path.exists(json_hist_file):
        with open(json_hist_file, "r") as f:
            past = json.load(f)

    if not os.path.exists(pt_file) and past is not None and past.get("last_iter", 0) > 0:
        raise SystemExit(
            f"{json_hist_file} reaches step {past['last_iter']} but there is no checkpoint.\n"
            f"Not starting from scratch, so the history is not overwritten: move or rename it to restart."
        )

    if os.path.exists(pt_file):
        ck = torch.load(pt_file, map_location=device)

        if past is not None and ck["iter"] < past.get("best_iter", -1):
            raise SystemExit(
                f"{pt_file} stops at step {ck['iter']}, but the history has its best at step {past['best_iter']}:\n"
                f"the checkpoint of that best was never saved. Not resuming, so the history is not overwritten."
            )

        model.load_state_dict(ck["model_state_dict"])

        for b in model.blocks:
            if getattr(b.attn, "use_decay", False):
                g = torch.tensor(b.attn.gammas, device=b.attn.mask.device)
                ladder = torch.exp(-F.softplus(b.attn.gate.base)) if hasattr(b.attn, "gate") else b.attn.decay[:, 1, 0]
                assert torch.allclose(ladder, g, rtol=1e-5), f"{pt_file} was trained with other gammas"

        opt.load_state_dict(ck["optimizer_state_dict"])

        start_it = ck["iter"]
        resumed_at = start_it
        best = ck["best"]
        hist = ck.get("history", [])

        if "cpu_rng" in ck and ck["cpu_rng"] is not None:
            try:
                cpu_rng = ck["cpu_rng"]
                if isinstance(cpu_rng, torch.Tensor):
                    cpu_rng = cpu_rng.to(dtype=torch.uint8, device="cpu")
                else:
                    cpu_rng = torch.tensor(cpu_rng, dtype=torch.uint8, device="cpu")
                torch.set_rng_state(cpu_rng)
            except Exception as err:
                print(f"Warning: Failed to restore CPU RNG ({err}). Skipping.")

        if device == "cuda" and ck.get("cuda_rng") is not None:
            try:
                cuda_rng = ck["cuda_rng"]
                if isinstance(cuda_rng, torch.Tensor):
                    cuda_rng = cuda_rng.to(dtype=torch.uint8, device="cpu")
                else:
                    cuda_rng = torch.tensor(cuda_rng, dtype=torch.uint8, device="cpu")
                torch.cuda.set_rng_state(cuda_rng)
            except Exception as err:
                print(f"Warning: Failed to restore CUDA RNG ({err}). Skipping.")

        print(f"   Checkpoint loaded: resuming from step {start_it}/{MAX_ITERS} (Best Val: {best['val']:.4f})")

    model.train()
    grad_norm = float("nan")

    for it in range(start_it, MAX_ITERS + 1):

        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        set_width_scale(width_scale_at(it))

        if (it % EVAL_INTERVAL == 0 or it == MAX_ITERS) and it != resumed_at:
            L = estimate_loss(model, block)
            ppl_val = math.exp(L["val"])
            hist.append({"iter": it, "train": L["train"], "val": L["val"], "ppl": ppl_val})

            if L["val"] < best["val"]:
                best = {"val": L["val"], "train": L["train"], "iter": it, "ppl": ppl_val}
                atomic_save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": opt.state_dict(),
                        "iter": it,
                        "best": best,
                        "history": hist,
                        "cpu_rng": torch.get_rng_state().to(dtype=torch.uint8),
                        "cuda_rng": torch.cuda.get_rng_state().to(dtype=torch.uint8) if device == "cuda" else None,
                    },
                    pt_file,
                )

            mem = f" | {torch.cuda.max_memory_allocated()/2**30:.1f} GB" if device == "cuda" else ""
            curr_lr = opt.param_groups[0]["lr"]
            print(f"   it {it:>5}/{MAX_ITERS} | lr {curr_lr:.2e} | width {WIDTH * width_scale_at(it):.2f} s | grad {grad_norm:.2f} | train {L['train']:.4f} | val {L['val']:.4f} (ppl {ppl_val:.2f}) | best {best['val']:.4f} @ {best['iter']}{mem}", flush=True)

            atomic_json(
                {
                    "name": name,
                    "seed": seed,
                    "max_iters": MAX_ITERS,
                    "best_val": best["val"],
                    "best_iter": best["iter"],
                    "best_ppl": best["ppl"],
                    "last_iter": it,
                    "history": hist,
                },
                json_hist_file,
            )

        if it == MAX_ITERS:
            break

        opt.zero_grad(set_to_none=True)
        for _ in range(GRAD_ACCUM):
            x, y = get_batch("train", block)
            _, loss = model(x, y)
            (loss / GRAD_ACCUM).backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
        opt.step()

    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"   Configuration completed at step {MAX_ITERS}.\n")
    return best


# =====================================================================
#                     MAIN RESUMABLE SWEEP LOOP
# =====================================================================

print("\n" + "=" * 78)
print(f"STARTING SWEEP | Target: {MAX_ITERS} iterations | Output: {OUT}")
print("=" * 78)

for name, attn, act, K, sg, ln, blk, use_dec, gmm, dd in CONFIGS:
    for seed in SEEDS:
        key = f"{name}_s{seed}"
        json_file = hist_path_of(name, seed)

        if os.path.exists(json_file):
            try:
                with open(json_file, "r") as f:
                    past_data = json.load(f)
                last_it = past_data.get("last_iter", 0)

                if last_it >= MAX_ITERS:
                    print(f"Skip {key}: already completed at {last_it}/{MAX_ITERS} steps.")
                    continue
                else:
                    print(f"Resume {key}: found at step {last_it}. Resuming to {MAX_ITERS}...")
            except Exception:
                print(f"Warning: {key} history file corrupted, restarting from scratch...")
        else:
            print(f"Start {key}: starting from step 0...")

        train_single_run(name, attn, act, K, sg, ln, blk, use_dec, gmm, dd, seed)

print("\nProcess finished. Checkpoints and histories updated.\n")
