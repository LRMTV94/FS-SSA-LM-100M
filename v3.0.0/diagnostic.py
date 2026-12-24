# =====================================================================
#        DIAGNOSTIC, v3.0.0: THE GATED DELTA RULE AND K PER SITE
# =====================================================================
#
#  The diagnostic of v2.4.0 for the two runs of v3.0.0: the model with
#  the gated delta rule and K per site, K=4 on q, k, v and the head,
#  and its variant with K=2 at the MLP activation. Both are set against
#  the dense control of v2.4.0, trained on the same 10,000 steps,
#  learning rate and data, and against v2.2 and v2.3. v2.2 is read from
#  ../v2.2.0/results/history, v2.3 from ../v2.3.0/results/history, the
#  dense control from ../v2.4.0/results/history and the two runs of
#  v3.0.0 from results/history. Each run is found by the name, the seed
#  and the number of steps stored in its history, whatever the name of
#  the file.
#
#  The evaluations of v3.0.0 average 320 sequences, those of the other
#  runs 640, and one evaluation of v3.0.0 scatters by about 0.020 nats
#  against 0.010: the means over the windows are the measure, not the
#  best.
#
#  Prints the best of every run against the dense control, the runs at
#  equal steps and over three windows, and writes next to itself:
#    figures/validation.png  the validation loss of every run
#    figures/difference.png  v2.3 and the two runs of v3.0.0 minus the
#                            dense control at equal steps, above the
#                            learning rate of the runs
#  Every evaluation is a point; only the learning rate, a schedule and
#  not a measure, is a line.
# =====================================================================

import glob
import json
import math
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
V22_HISTORY = os.path.join(HERE, "..", "v2.2.0", "results", "history")
V23_HISTORY = os.path.join(HERE, "..", "v2.3.0", "results", "history")
V24_HISTORY = os.path.join(HERE, "..", "v2.4.0", "results", "history")
V30_HISTORY = os.path.join(HERE, "results", "history")
FIGURES = os.path.join(HERE, "figures")

# (key, folder, names the history may carry, label)
RUNS = [
    ("dense", V24_HISTORY, ("softmax + gelu 10k",), "dense, softmax + GELU"),
    ("v22", V22_HISTORY, ("ssa K=3 +/- L g var alpha app data decay width sched",), "v2.2, K=3, float head"),
    ("v23", V23_HISTORY, ("ssa K=3 +/- L g var alpha app data decay width sched spike head",), "v2.3, K=3, spiking head"),
    ("v30", V30_HISTORY, ("ssa chunk bal3443-334 +/- L g var alpha data decay width sched spike head",), "v3.0, gated delta rule, K per site"),
    ("v30k2", V30_HISTORY, ("ssa chunk bal3443-324 +/- L g var alpha data decay width sched spike head",), "v3.0, K=2 at the MLP activation"),
]
REQUIRED = ("dense", "v23", "v30")
LABELS = {key: label for key, _, _, label in RUNS}
SHORT = {"v23": "v2.3, spiking head", "v30": "v3.0", "v30k2": "v3.0, K=2 at the MLP activation"}   # legend of the difference

# the schedule of every run: v2.2.0, v2.3.0, v2.4.0 and v3.0.0/model.py
WARMUP, MAX_ITERS, LR, MIN_LR = 500, 10000, 1.0e-3, 1.0e-4

STEPS = (1000, 2000, 3000, 5000, 7500, 9500, 10000)
WINDOWS = ((1500, 3000), (4000, 6000), (8000, 10000))    # the windows of the v2.1 README
TAIL_FROM = 7500                                         # start of the gain to the best
FIRST_STEP = 1000                                        # first evaluation drawn
DODGE = 45                                               # steps between the points of one evaluation in the difference

# surfaces and text of the figures
THEME = {"surface": "#ffffff", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#c3c2b7", "axis": "#c3c2b7", "frame": "#000000", "schedule": "#2a78d6"}

# (color, marker, filled) of each run, those of v2.4.0/diagnostic.py for the runs it draws: the dense control in
# the grey of the text, yellow for v2.2, magenta for v2.3; v3.0 takes the next slot, violet, and its variant with
# K=2 at the MLP activation is drawn hollow
SERIES = {"dense": ("#52514e", "s", True), "v22": ("#eda100", "P", True), "v23": ("#e87ba4", "^", True),
          "v30": ("#7a5af5", "o", True), "v30k2": ("#7a5af5", "o", False)}


def lr_at(it, max_iters=MAX_ITERS):
    if it < WARMUP:
        return LR * (it + 1) / WARMUP
    r = min(1.0, max(0.0, (it - WARMUP) / max(1, max_iters - WARMUP)))
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * r))


def find(folder, names, seed=1, max_iters=MAX_ITERS):
    ''' Validation loss per evaluated step, best loss and best step of the history in folder whose name is
    one of names, whose seed is seed and whose schedule is max_iters steps long, or None '''
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(path) as f:
            d = json.load(f)
        if isinstance(d, dict) and d.get("name") in names and d.get("seed", 1) == seed and d.get("max_iters", max_iters) == max_iters:
            return {e["iter"]: e["val"] for e in d["history"]}, d["best_val"], d["best_iter"]
    return None


def mean(values):
    return sum(values) / len(values)


def windowed(a, b):
    ''' Mean of a minus b over each window, and its standard error over the evaluations of the window '''
    common = sorted(set(a) & set(b))
    cells = []
    for lo, hi in WINDOWS:
        diffs = [a[it] - b[it] for it in common if lo <= it <= hi]
        m = mean(diffs)
        se = math.sqrt(sum((x - m) ** 2 for x in diffs) / (len(diffs) - 1) / len(diffs))
        cells.append(f"{m:+.4f} ± {se:.4f} over {lo:>5} to {hi:>5}")
    return "   ".join(cells)


# =====================================================================
#                                TABLES
# =====================================================================

def report(runs):

    # ----------------------------------------------------------------
    #          Every run against the dense control of v2.4
    # ----------------------------------------------------------------

    ref = runs["dense"]
    print("\n" + "=" * 92)
    print(" best of each run, against the dense control on 10,000 steps")
    print("=" * 92)
    for key, (vals, best, it) in runs.items():
        row = f" {LABELS[key]:<40} {best:.4f} at {it:>5}   ppl {math.exp(best):6.2f}"
        if key != "dense":
            row += f"   {best - ref[1]:+.4f} nats   {math.exp(best) - math.exp(ref[1]):+.2f} ppl"
        print(row)

    # ----------------------------------------------------------------
    #     v2.3 and v3.0 against the dense control at equal steps:
    #          the same steps, learning rate and data
    # ----------------------------------------------------------------

    d = ref[0]
    print("\n" + "=" * 92)
    print(" v2.3 and v3.0 against the dense control: the same 10,000 steps, learning rate and data")
    print("=" * 92)
    print(f" {'step':>6} | {'learning rate':>13} | {'dense':>7} | {'v2.3':>7} | {'v3.0':>7} | {'v2.3 - dense':>12} | {'v3.0 - dense':>12}")
    for it in STEPS:
        if it in d and it in runs["v23"][0] and it in runs["v30"][0]:
            b = runs["v23"][0][it]
            a = runs["v30"][0][it]
            print(f" {it:>6} | {lr_at(it):13.2e} | {d[it]:7.4f} | {b:7.4f} | {a:7.4f} | {b - d[it]:+12.4f} | {a - d[it]:+12.4f}")

    print("\n mean difference from the dense control at equal steps, ± its standard error")
    for key in ("v22", "v23", "v30", "v30k2"):
        if key in runs:
            print(f"   {LABELS[key]:<40} {windowed(runs[key][0], d)}")

    print("\n v3.0 against v2.3, and its variant against it, at equal steps")
    print(f"   {'v3.0 minus v2.3':<40} {windowed(runs['v30'][0], runs['v23'][0])}")
    if "v30k2" in runs:
        print(f"   {'K=2 at the MLP activation minus v3.0':<40} {windowed(runs['v30k2'][0], runs['v30'][0])}")

    if TAIL_FROM in d:
        print(f"\n gain from step {TAIL_FROM} to the best of the run")
        print("   " + "   ".join(f"{key}: {runs[key][0][TAIL_FROM] - runs[key][1]:.4f} nats" for key in ("dense", "v23", "v30", "v30k2") if key in runs and TAIL_FROM in runs[key][0]))


# =====================================================================
#                               FIGURES
# =====================================================================

def style(ax, frame=False):
    ax.set_facecolor(THEME["surface"])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(frame or side in ("left", "bottom"))
        ax.spines[side].set_color(THEME["frame"] if frame else THEME["axis"])
        ax.spines[side].set_linewidth(1)

    ax.tick_params(colors=THEME["muted"], labelcolor=THEME["muted"], length=0, pad=6)
    ax.grid(True, axis="both", color=THEME["grid"], linewidth=0.7, linestyle="--")
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v / 1000:g}K" if v else "0"))


def points(ax, xs, ys, key, size, label=None):
    color, marker, filled = SERIES[key]
    face = color if filled else THEME["surface"]
    edge = THEME["surface"] if filled else color
    ax.plot(xs, ys, linestyle="None", marker=marker, markersize=size, color=color, markerfacecolor=face, markeredgecolor=edge, markeredgewidth=0.8 if filled else 1.3, label=label)


def legend(ax, loc):
    ''' Legend in a black box with square corners '''
    leg = ax.legend(loc=loc, frameon=True, fancybox=False, framealpha=1.0, facecolor=THEME["surface"], edgecolor=THEME["frame"], fontsize=9, handletextpad=0.3, markerscale=1.2)
    leg.get_frame().set_linewidth(1)
    for text in leg.get_texts():
        text.set_color(THEME["ink2"])


def draw(out, runs):
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    fig.patch.set_facecolor(THEME["surface"])

    style(ax, frame=True)
    lo, hi = float("inf"), 0.0

    for key, (vals, best, it) in runs.items():
        xs = [i for i in sorted(vals) if i >= FIRST_STEP]
        ys = [vals[i] for i in xs]
        lo, hi = min(lo, min(ys)), max(hi, max(ys))
        points(ax, xs, ys, key, 6, f"{LABELS[key]}, best {math.exp(best):.2f}")

    ax.set_xlim(FIRST_STEP - 150, MAX_ITERS + 150)
    ax.set_xticks(range(FIRST_STEP, MAX_ITERS + 1, 1000))
    ax.set_ylim(math.floor((lo - 0.01) * 20) / 20, math.ceil(hi * 20) / 20)      # the lowest point clear of the frame
    ax.set_title("Validation loss, steps 1,000 to 10,000", loc="left", color=THEME["ink"], fontsize=11, pad=10)
    ax.set_ylabel("Validation loss (nats)", color=THEME["ink2"])
    ax.set_xlabel("Training step", color=THEME["ink2"])

    legend(ax, "upper right")
    fig.subplots_adjust(left=0.1, right=0.97, top=0.91, bottom=0.11)
    fig.savefig(out, facecolor=THEME["surface"])
    plt.close(fig)


def difference(out, runs):

    fig = plt.figure(figsize=(8.5, 5.4), dpi=160)
    fig.patch.set_facecolor(THEME["surface"])

    grid = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.42)
    ax_diff = fig.add_subplot(grid[0])
    ax_lr = fig.add_subplot(grid[1], sharex=ax_diff)

    # ----------------------------------------------------------------
    #   Top: v2.3 and the two runs of v3.0 minus the dense control,
    #   in nats; the points of one evaluation are set apart by a few
    #                             steps
    # ----------------------------------------------------------------

    d = runs["dense"][0]
    style(ax_diff, frame=True)
    ax_diff.axhline(0.0, color=THEME["grid"], linewidth=0.7, linestyle="--")
    keys = [key for key in ("v23", "v30", "v30k2") if key in runs]
    lo, hi = 0.0, 0.0
    for n, key in enumerate(keys):
        vals = runs[key][0]
        common = [it for it in sorted(set(vals) & set(d)) if it >= FIRST_STEP]
        ys = [vals[it] - d[it] for it in common]
        lo, hi = min(lo, min(ys)), max(hi, max(ys))
        shift = (n - (len(keys) - 1) / 2) * DODGE
        points(ax_diff, [it + shift for it in common], ys, key, 6, SHORT[key])
    ax_diff.set_ylim(math.floor(lo * 20) / 20, math.ceil(hi * 20) / 20)
    ax_diff.set_title("Validation loss minus the dense control at equal steps: above zero, the spiking model is behind", loc="left", color=THEME["ink"], fontsize=11, pad=10)
    ax_diff.set_ylabel("Difference (nats)", color=THEME["ink2"])
    ax_diff.tick_params(labelbottom=False)
    legend(ax_diff, "lower left")

    # ----------------------------------------------------------------
    #    Bottom: the learning rate of every run, the same one, which
    #       the surrogate half-width of the spiking runs follows
    # ----------------------------------------------------------------

    xs = list(range(FIRST_STEP, MAX_ITERS + 1, 50))
    style(ax_lr, frame=True)
    ax_lr.plot(xs, [lr_at(it) for it in xs], color=THEME["schedule"], linewidth=2, label="10,000 steps: every run")
    ax_lr.set_ylim(0.0, 1.1e-3)
    ax_lr.set_yticks([MIN_LR, 5.0e-4, LR])
    ax_lr.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0e}".replace("e-0", "e-")))
    ax_lr.set_title("Learning rate, cosine after 500 warmup steps; the surrogate half-width of the spiking runs follows it", loc="left", color=THEME["ink2"], fontsize=9, pad=6)
    ax_lr.set_xlim(FIRST_STEP - 150, MAX_ITERS + 150)
    ax_lr.set_xticks(range(FIRST_STEP, MAX_ITERS + 1, 1000))
    ax_lr.set_xlabel("Training step", color=THEME["ink2"])
    legend(ax_lr, "upper right")

    fig.subplots_adjust(left=0.1, right=0.97, top=0.92, bottom=0.1)
    fig.savefig(out, facecolor=THEME["surface"])
    plt.close(fig)


def main():

    # ----------------------------------------------------------------
    #                     Find the histories
    # ----------------------------------------------------------------

    runs = {}
    for key, folder, names, label in RUNS:
        found = find(folder, names)
        if found:
            runs[key] = found
        elif key in REQUIRED:
            raise SystemExit(f"history of '{names[0]}' on {MAX_ITERS:,} steps not found in {os.path.normpath(folder)}")
        else:
            print(f"history of '{names[0]}' not found in {os.path.normpath(folder)}: the table and the figure go on without it")
    report(runs)

    os.makedirs(FIGURES, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        draw(os.path.join(FIGURES, "validation.png"), runs)
        difference(os.path.join(FIGURES, "difference.png"), runs)
    print(f"\nfigures written to {os.path.normpath(FIGURES)}")


if __name__ == "__main__":
    main()
