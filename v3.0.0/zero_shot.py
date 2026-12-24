# --------------------------------------------------------------------
#       ZERO-SHOT BENCHMARKS, v3.0.0: ARC-EASY, PIQA, HELLASWAG
# --------------------------------------------------------------------
#
#  v3.0 (Chunkwise Gated Delta + per-site K), v2.3 and v2.2 next to the
#  dense control on multiple-choice benchmarks, zero shot, through the
#  LM Evaluation Harness of EleutherAI (lm-eval).
#    acc       the choice with the highest log-likelihood
#    acc_norm  the same, with the log-likelihood divided by the length
#              of the choice in characters, so that a long answer is
#              not penalised for its length
#
#  Compatible with:
#    - Dense_Baseline/model.pt (Softmax + GELU)
#    - v2.2.0/model.pt (DataDecay SSA + K=3 + float head)
#    - v2.3.0/model.pt (DataDecay SSA + K=3 + spiking head)
#    - v3.0.0/model.pt (ChunkDelta SSA + per-site K + spiking head)
#
#  Use this command before launching the script:
#  !pip install -q lm-eval tiktoken
# --------------------------------------------------------------------

import json
import math
import os
import time
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from lm_eval import evaluator
from lm_eval.api.model import LM

HF_REPO = "Matt-94/FS-SSA-LM-100M"

BLOCK      = 1024
D_MODEL    = 576
N_HEADS    = 9
N_LAYER    = 16
MLP_RATIO  = 4
DROPOUT    = 0.0
CHUNK_SIZE = 64

WIDTH          = 1.5
READOUT_SCALE  = 1.0
QK_SIGMA_MULT  = 0.75
MLP_SIGMA_MULT = 1.0
QK_SCALE  = QK_SIGMA_MULT * 1.000
MLP_SCALE = MLP_SIGMA_MULT * 0.271

W_MIN = 8.0
W_MAX = BLOCK


# =====================================================================
#                       HELPERS AND TOKENIZER
# =====================================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = tiktoken.get_encoding("gpt2")
VOCAB = tokenizer.n_vocab
encode = tokenizer.encode_ordinary
decode = lambda ids: tokenizer.decode([int(i) for i in ids])
_record = lambda module, spike_count: None


def gamma_ladder(n_heads, w_min, w_max):
    r = (w_max / w_min) ** (1.0 / max(1, n_heads - 1))
    return [1.0 - 1.0 / (w_min * r ** h) for h in range(n_heads)]


gamma_window = lambda g: float("inf") if g >= 1.0 else 1.0 / (1.0 - g)

_WIDTH_SCALE = 1.0

K_SITES = ("in", "qk", "v", "o", "mlp_in", "mlp_act", "head")


def resolve_k(K):
    if isinstance(K, int):
        return {s: K for s in K_SITES}
    assert all(s in K for s in K_SITES), f"Missing K sites: {set(K_SITES) - set(K)}"
    return dict(K)


def infer_k_from_sd(sd, default=3):
    def get_k(*keys):
        for k in keys:
            if k in sd:
                return int(sd[k].shape[0])
        return default

    return {
        "in": get_k("blocks.0.attn.fs_in.fs_on.raw_T", "blocks.0.attn.fs_in.fs_on.T"),
        "qk": get_k("blocks.0.attn.fs_q.fs_on.raw_T", "blocks.0.attn.fs_q.raw_T", "blocks.0.attn.fs_q.fs_on.T"),
        "v": get_k("blocks.0.attn.fs_v.raw_T", "blocks.0.attn.fs_v.T"),
        "o": get_k("blocks.0.attn.fs_o.fs_on.raw_T", "blocks.0.attn.fs_o.fs_on.T"),
        "mlp_in": get_k("blocks.0.mlp.fs_in.fs_on.raw_T", "blocks.0.mlp.fs_in.fs_on.T"),
        "mlp_act": get_k("blocks.0.mlp.act.raw_T", "blocks.0.mlp.act.T"),
        "head": get_k("fs_head.fs_on.raw_T", "fs_head.fs_on.T"),
    }


# =====================================================================
#                    FS NEURONS + SPIKE ACCOUNTING
# =====================================================================

class TriangularSpike(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, width):
        ctx.save_for_backward(x, width)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        x, width = ctx.saved_tensors
        return grad_out * torch.clamp(1.0 - x.abs() / width, min=0.0) / width, None


spike = TriangularSpike.apply


class FSNeuron(nn.Module):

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
#                              MODEL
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
#        DATA-DEPENDENT DECAY & GATED DELTA CHUNKWISE WY
# =====================================================================

class DataDecay(nn.Module):

    def __init__(self, d_model, n_heads, gammas):
        super().__init__()
        g = torch.tensor(gammas, dtype=torch.float32).clamp(max=1.0 - 1e-6)
        self.register_buffer("base", torch.log(torch.expm1(-torch.log(g))))
        self.weight = nn.Parameter(torch.zeros(n_heads, d_model))
        self.bias = nn.Parameter(torch.zeros(n_heads))

    def forward(self, s):
        return -F.softplus(F.linear(s, self.weight, self.bias) + self.base)


class BetaGate(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n_heads, d_model))
        self.bias = nn.Parameter(torch.zeros(n_heads))

    def forward(self, s):
        return torch.sigmoid(F.linear(s, self.weight, self.bias))


class DataDecaySpikingSelfAttention(CausalSpikingSelfAttention):

    def __init__(self, d_model, n_heads, K, width, qk_scale, readout_scale, signed, learnable, dropout, block, use_decay, gamma, w_min=W_MIN, w_max=W_MAX):
        super().__init__(d_model, n_heads, K, width, qk_scale, readout_scale, signed, learnable, dropout, block, use_decay, gamma, w_min, w_max)
        assert use_decay, "the gate starts from the decay ladder: use_decay must be on"
        self.gate = DataDecay(d_model, n_heads, self.gammas)
        del self.decay
        del self.decay_sum

    def gamma_per_head(self):
        return torch.exp(-F.softplus(self.gate.base + self.gate.bias))

    def encode(self, x):
        s_in = self.fs_in(self.norm_in(x))
        q, k, v = self.qkv(s_in).chunk(3, dim=-1)
        return self.fs_q(self.norm_q(q)), self.fs_k(self.norm_k(k)), self.fs_v(self.norm_v(v)), self.gate(s_in)

    def mix_parallel(self, q, k, v, log_g):
        T = q.shape[2]
        c = log_g.cumsum(dim=-1)
        D = torch.exp((c[..., :, None] - c[..., None, :]).masked_fill(self.mask[:T, :T] == 0, float("-inf")))
        att = (q @ k.transpose(-2, -1)) * self.attn_scale * D
        return (att / D.sum(-1, keepdim=True)) @ v

    def mix_recurrent(self, q, k, v, log_g):
        B, H, T, Dh = q.shape
        S = q.new_zeros(B, H, Dh, Dh)
        Z = q.new_zeros(B, H, 1, 1)
        out = []
        for t in range(T):
            g = log_g[:, :, t, None, None].exp()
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
        g = self.gate(s_in).exp()[..., None, None]

        S, Z = (x_t.new_zeros(B, H, Dh, Dh), x_t.new_zeros(B, H, 1, 1)) if state is None else state
        S = g * S + k[..., :, None] * v[..., None, :]
        Z = g * Z + 1.0
        o = (q[..., None, :] @ S) * self.attn_scale / Z

        o_spikes = self.fs_o(self.norm_o(o.reshape(B, C)))
        return self.resid_drop(self.proj(o_spikes)), (S, Z)

    def forward(self, x):
        B, T, C = x.shape
        h = lambda t: t.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k, v, log_g = self.encode(x)
        q, k, v = h(q), h(k), h(v)
        log_g = log_g.transpose(1, 2)
        o = self.mix_recurrent(q, k, v, log_g) if self.recurrent else self.mix_parallel(q, k, v, log_g)
        o_flat = o.transpose(1, 2).reshape(B, T, C)
        o_spikes = self.fs_o(self.norm_o(o_flat))
        return self.resid_drop(self.proj(o_spikes))


class ChunkDeltaSpikingSelfAttention(CausalSpikingSelfAttention):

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

        elif attention in ("ssa", "delta"):
            if attention == "delta":
                assert use_decay and data_decay, "delta mode requires use_decay=True and data_decay=True"
                attn_cls = ChunkDeltaSpikingSelfAttention
            else:
                attn_cls = DataDecaySpikingSelfAttention if use_decay and data_decay else CausalSpikingSelfAttention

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
            for _ in range(N_LAYER)])

        self.norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

        self.fs_head = None
        if attention in ("ssa", "delta"):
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
        assert all(isinstance(b.attn, CausalSpikingSelfAttention) for b in self.blocks), "SSA/Delta model only"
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


# --------------------------------------------------------------------
#                            CONFIGURATIONS
# --------------------------------------------------------------------

CONFIGS = [

    ("Dense_Baseline/model.pt", "dense, softmax + GELU", "softmax", "gelu", 2, False, False, BLOCK, False, None, False),

    ("v2.2.0/model.pt", "v2.2, float head", "ssa", "fs", None, True, True, BLOCK, True, gamma_ladder(N_HEADS, W_MIN, W_MAX), True),

    ("v2.3.0/model.pt", "v2.3, spiking head", "ssa", "fs", None, True, True, BLOCK, True, gamma_ladder(N_HEADS, W_MIN, W_MAX), True),

    ("v3.0.0/model.pt", "v3.0, chunk delta + K opt", "ssa", "fs", None, True, True, BLOCK, True, gamma_ladder(N_HEADS, W_MIN, W_MAX), True),
]

TASKS = ["arc_easy", "piqa", "hellaswag"]
LIMIT = None

try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/fsssa/eval_v3.0.0"
except Exception:
    OUT = "."


# --------------------------------------------------------------------
#                                 LOAD
# --------------------------------------------------------------------

def load_one(hf_file, label, attn, act, K, sg, ln, blk_cfg, use_dec, gmm, dd):
    try:
        path = hf_hub_download(repo_id=HF_REPO, filename=hf_file)
    except Exception as e:
        print(f"\n### {label}: {hf_file} could not be downloaded from {HF_REPO} ({type(e).__name__})")
        return None

    ck = torch.load(path, map_location="cpu")
    sd = ck.get("model", ck.get("model_state_dict", ck))
    blk = sd["pos.weight"].shape[0] if "pos.weight" in sd else blk_cfg

    has_beta = any(".beta_gate." in k for k in sd)
    attn_eff = "delta" if (attn == "ssa" and has_beta) else attn
    K_eff = infer_k_from_sd(sd) if K is None else K

    model = FSGPT(attn_eff, act, K_eff, sg, ln, QK_SCALE, MLP_SCALE, blk, use_dec, gmm, dd)

    spike_head = any(k.startswith("fs_head.") for k in sd)
    if not spike_head:
        model.fs_head = None

    own = set(model.state_dict())
    sd = {k: v for k, v in sd.items()
          if k in own or k.rsplit(".", 1)[-1] not in ("decay", "decay_sum", "mask", "n_keys", "dist")}
    model.load_state_dict(sd)

    best = ck.get("best", {})
    if attn == "softmax":
        arch_tag = "softmax"
    else:
        k_info = f"K={K_eff['in']}/{K_eff['qk']}/{K_eff['v']}/{K_eff['mlp_act']}/{K_eff['head']}" if isinstance(K_eff, dict) else f"K={K_eff}"
        arch_tag = f"{'chunk-delta' if has_beta else 'ssa'}, {k_info}, {'spiking' if spike_head else 'float'} head"

    print("\n" + "#" * 70)
    print(f"#  {label}")
    print(f"#  {path}")
    print(f"#  step {ck.get('iter')}, best val {best.get('val', float('nan')):.4f}"
          f", context {blk}, {sum(p.numel() for p in model.parameters()):,} params, {arch_tag}")
    print("#" * 70)
    del ck, sd
    return {"label": label, "model": model.to(device).eval(), "block": blk}


# --------------------------------------------------------------------
#                            LM-EVAL WRAPPER
# --------------------------------------------------------------------

class FS2SSA(LM):

    def __init__(self, model, block):
        super().__init__()
        self.model = model
        self.block = block

    def encode_pair(self, context, continuation):
        if context == "":
            return [tokenizer.eot_token], encode(continuation)

        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole = encode(context + continuation)
        ctx = encode(context)
        return ctx, whole[len(ctx):]

    @torch.no_grad()
    def loglikelihood(self, requests):
        out = []
        start = time.time()

        for i, req in enumerate(requests):
            ctx, cont = self.encode_pair(*req.args)
            seq = (ctx + cont)[-(self.block + 1):]
            idx = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            logp = self.model(idx)[0][0, -len(cont):].log_softmax(-1)
            tok = torch.tensor(cont, dtype=torch.long, device=device)
            ll = logp.gather(1, tok[:, None]).sum().item()
            greedy = bool((logp.argmax(-1) == tok).all())
            out.append((ll, greedy))

            if (i + 1) % 1000 == 0 or i + 1 == len(requests):
                print(f"   {i + 1:,} of {len(requests):,} requests, {time.time() - start:.0f} s")

        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("not used by the multiple-choice tasks")

    def generate_until(self, requests):
        raise NotImplementedError("not used by the multiple-choice tasks")


# --------------------------------------------------------------------
#                               QUESTIONS
# --------------------------------------------------------------------

def chars(continuation):
    return len(continuation) - 1 if continuation.startswith(" ") else len(continuation)


def question_row(task, label, s):
    ll = [float(r[0]) for r in s["filtered_resps"]]
    n = [chars(a[1]) for a in s["arguments"]]
    norm = [l / c for l, c in zip(ll, n)]
    gold = int(s["target"])

    row = {"task": task, "arm": label, "doc_id": s["doc_id"], "gold": gold, "ll": ll, "chars": n}
    row["acc"] = float(s["acc"])
    row["acc_norm"] = float(s["acc_norm"])
    row["margin"] = ll[gold] - max(l for j, l in enumerate(ll) if j != gold)
    row["margin_norm"] = norm[gold] - max(l for j, l in enumerate(norm) if j != gold)
    return row


# --------------------------------------------------------------------
#                                 RUN
# --------------------------------------------------------------------

SAMPLES = os.path.join(OUT, "zero_shot_samples.jsonl")
RESULTS = os.path.join(OUT, "zero_shot_results.json")


def write_atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


os.makedirs(OUT, exist_ok=True)

rows = []
if os.path.exists(SAMPLES):
    with open(SAMPLES) as f:
        rows = [json.loads(line) for line in f if line.strip()]

summary = {}
if os.path.exists(RESULTS):
    with open(RESULTS) as f:
        summary = json.load(f)

done = {(r["task"], r["arm"]) for r in rows}

for task in TASKS:
    for c in CONFIGS:
        if (task, c[1]) in done:
            print(f"{task}, {c[1]}: already in {SAMPLES}, not run again")
            continue

        arm = load_one(*c)
        if arm is None:
            continue

        res = evaluator.simple_evaluate(model=FS2SSA(arm["model"], arm["block"]), tasks=[task], num_fewshot=0, limit=LIMIT, log_samples=True)
        rows += [question_row(task, arm["label"], s) for s in res["samples"][task]]
        summary.setdefault(task, {})[arm["label"]] = {k.split(",")[0]: v for k, v in res["results"][task].items() if k.endswith(",none")}

        write_atomic(SAMPLES, "".join(json.dumps(r) + "\n" for r in rows))
        write_atomic(RESULTS, json.dumps(summary, indent=2))
        print(f"{task}, {arm['label']}: written to {OUT}")

        del arm, res
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

assert rows, "no arm evaluated"


# --------------------------------------------------------------------
#                                REPORT
# --------------------------------------------------------------------

def mean(v):
    return sum(v) / len(v)

T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t95(df):
    if df <= len(T95):
        return T95[max(df, 1) - 1]
    z = 1.959964
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)


def interval(v):
    m = mean(v)
    sd = (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5
    return m, t95(len(v) - 1) * sd / len(v) ** 0.5


def questions(task, label):
    return [r for r in rows if r["task"] == task and r["arm"] == label]


labels = [c[1] for c in CONFIGS if any(r["arm"] == c[1] for r in rows)]
tasks = [t for t in TASKS if any(r["task"] == t for r in rows)]
width = max(len(l) for l in labels)

for task in tasks:
    here = [lab for lab in labels if questions(task, lab)]
    first = questions(task, here[0])
    chance = mean([1 / len(r["ll"]) for r in first])

    print("\n" + "=" * 92)
    print(f" {task}, zero shot: {len(first):,} questions, chance {100 * chance:.1f}%; 95% intervals over the questions")
    print("=" * 92)
    print(f"   {'arm':<{width}}  {'acc':>14}  {'acc_norm':>14}  {'margin, nats':>15}")

    for lab in here:
        q = questions(task, lab)
        acc, acc_ci = interval([r["acc"] for r in q])
        norm, norm_ci = interval([r["acc_norm"] for r in q])
        margin, margin_ci = interval([r["margin"] for r in q])
        print(f"   {lab:<{width}}  {100 * acc:6.2f} ± {100 * acc_ci:5.2f}  {100 * norm:6.2f} ± {100 * norm_ci:5.2f}  {margin:+7.3f} ± {margin_ci:5.3f}")

    for n, lab_a in enumerate(here):
        for lab_b in here[n + 1:]:
            a = {r["doc_id"]: r for r in questions(task, lab_a)}
            b = {r["doc_id"]: r for r in questions(task, lab_b)}
            ids = [i for i in a if i in b]
            print(f"\n   paired, {lab_a} minus {lab_b}, {len(ids):,} questions: above zero, the first arm is better")

            for key, unit, scale in (("acc", "points", 100), ("acc_norm", "points", 100), ("margin", "nats", 1), ("margin_norm", "nats per character", 1)):
                m, ci = interval([a[i][key] - b[i][key] for i in ids])
                print(f"     {key:<12} {scale * m:+7.3f} ± {scale * ci:.3f} {unit}")

            both = sum(1 for i in ids if a[i]["acc"] and b[i]["acc"])
            only_a = sum(1 for i in ids if a[i]["acc"] and not b[i]["acc"])
            only_b = sum(1 for i in ids if b[i]["acc"] and not a[i]["acc"])
            print(f"     acc: right in both {both:,}, only in {lab_a} {only_a:,}, only in {lab_b} {only_b:,}")

print("\n" + "=" * 92)
print(" ladder, zero shot: acc_norm in percent, 95% intervals over the questions, and the mean over the tasks")
print("=" * 92)
print(f"   {'arm':<{width}}  " + "  ".join(f"{t:>14}" for t in tasks) + f"  {'mean':>7}")

for lab in labels:
    cells = []
    values = []
    for task in tasks:
        q = questions(task, lab)
        if q:
            m, ci = interval([r["acc_norm"] for r in q])
            cells.append(f"{100 * m:6.2f} ± {100 * ci:5.2f}")
            values.append(m)
        else:
            cells.append(f"{'n/a':>14}")
    last = f"{100 * mean(values):7.2f}" if len(values) == len(tasks) else f"{'n/a':>7}"
    print(f"   {lab:<{width}}  " + "  ".join(cells) + f"  {last}")

print(f"\nwritten to {os.path.abspath(OUT)}: zero_shot_samples.jsonl, zero_shot_results.json")
