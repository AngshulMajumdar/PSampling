#!/usr/bin/env python3
"""
Generate all 20 figures for the PSampling blog post.
Every number plotted here is taken verbatim from the tables of
"PSampling: A Tree-Structured Framework for Parallel Sampling".
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------
INK = "#1B1F23"
MUTED = "#6A737D"
GRID = "#DFE2E5"
PANEL = "#FFFFFF"

C = {
    "PSampling":       "#0B7285",
    "P-seq. Gibbs":    "#5C7CFA",
    "P-seq. MALA":     "#5C7CFA",
    "AIES-128":        "#F59F00",
    "PT-5":            "#E8590C",
    "MTM-5":           "#C2255C",
}
ACCENT = "#0B7285"
ACCENT_L = "#99E9F2"
WARN = "#C2255C"

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "figure.facecolor": PANEL,
    "axes.facecolor": PANEL,
    "savefig.facecolor": PANEL,
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "axes.linewidth": 1.1,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.frameon": False,
    "legend.fontsize": 11,
    "grid.color": GRID,
    "grid.linewidth": 0.9,
    "lines.linewidth": 2.6,
    "lines.markersize": 7,
})


def frame(ax, xlab=None, ylab=None, title=None, sub=None, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, zorder=0)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    if xlab:
        ax.set_xlabel(xlab)
    if ylab:
        ax.set_ylabel(ylab)
    if title and sub:
        ax.text(0.0, 1.125, title, transform=ax.transAxes, fontsize=15,
                fontweight="bold", color=INK, ha="left", va="bottom")
        ax.text(0.0, 1.035, sub, transform=ax.transAxes, fontsize=11,
                color=MUTED, ha="left", va="bottom")
    elif title:
        ax.text(0.0, 1.035, title, transform=ax.transAxes, fontsize=15,
                fontweight="bold", color=INK, ha="left", va="bottom")


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    print("wrote", name)


def tag(ax, text, x=0.98, y=0.96, color=ACCENT, size=13, ha="right", va="top"):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va,
            fontsize=size, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.45", fc="#E3FAFC", ec=color, lw=1.2))


# ======================================================================
# FIG 01 -- the whole pitch: L sequential steps vs log2(L) tree levels
# ======================================================================
def fig01():
    L = np.array([16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536])
    seq = L.astype(float)
    tree = np.ceil(np.log2(L))

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.plot(L, seq, "-o", color=WARN, label="Sequential sampler: L ordered transitions")
    ax.plot(L, tree, "-o", color=ACCENT, label="PSampling: ⌈log₂ L⌉ dependent levels")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    frame(ax, "Chain length L (transfer blocks)", "Dependent steps on the critical path",
          "One number explains the whole method",
          "Dependency depth required to produce one complete sample")
    ax.legend(loc="upper left")
    ax.annotate("65,536 steps", xy=(65536, 65536), xytext=(4200, 45000),
                color=WARN, fontsize=11.5, fontweight="bold")
    ax.annotate("16 levels", xy=(65536, 16), xytext=(5000, 6),
                color=ACCENT, fontsize=11.5, fontweight="bold")
    ax.annotate("", xy=(65536, 20), xytext=(65536, 50000),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.6))
    ax.text(52000, 1200, "4096×\nshallower", ha="right", color=MUTED,
            fontsize=11.5, fontweight="bold")
    save(fig, "fig01_depth_pitch.png")


# ======================================================================
# FIG 02 -- schematic of the contraction tree
# ======================================================================
def fig02():
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    nleaf = 8
    xs = np.linspace(0.9, 9.1, nleaf)
    ylev = [0.75, 2.0, 3.15, 4.25]

    def box(x, y, w, h, fc, ec, txt, fs=10, tc=INK, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.035,rounding_size=0.09",
                                    fc=fc, ec=ec, lw=1.5, zorder=3))
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=tc,
                zorder=4, fontweight="bold" if bold else "normal")

    # leaves
    for i, x in enumerate(xs):
        box(x, ylev[0], 0.86, 0.5, "#FFFFFF", ACCENT, f"K{chr(0x2080+i+1)}", 10.5)
    # level 1
    l1 = [(xs[i] + xs[i + 1]) / 2 for i in range(0, 8, 2)]
    for x in l1:
        box(x, ylev[1], 1.5, 0.5, "#E3FAFC", ACCENT, "K·K", 10.5)
    # level 2
    l2 = [(l1[0] + l1[1]) / 2, (l1[2] + l1[3]) / 2]
    for x in l2:
        box(x, ylev[2], 2.1, 0.5, "#C5F6FA", ACCENT, "interval transfer", 10)
    # root
    box(5.0, ylev[3], 2.6, 0.55, ACCENT, ACCENT, "root", 11, "white", True)

    def link(x0, y0, x1, y1, color, lw=1.6, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-",
                                     color=color, lw=lw, ls=ls,
                                     connectionstyle="arc3,rad=0.0", zorder=1))

    for i, x in enumerate(xs):
        link(x, ylev[0] + 0.25, l1[i // 2], ylev[1] - 0.25, GRID)
    for i, x in enumerate(l1):
        link(x, ylev[1] + 0.25, l2[i // 2], ylev[2] - 0.25, GRID)
    for x in l2:
        link(x, ylev[2] + 0.25, 5.0, ylev[3] - 0.28, GRID)

    ax.annotate("", xy=(0.35, 4.35), xytext=(0.35, 0.75),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2.4))
    ax.text(0.12, 2.55, "contract  ⌈log₂L⌉ levels", rotation=90, va="center",
            ha="center", color=ACCENT, fontsize=11, fontweight="bold")

    ax.annotate("", xy=(9.72, 0.75), xytext=(9.72, 4.35),
                arrowprops=dict(arrowstyle="->", color=WARN, lw=2.4))
    ax.text(9.95, 2.55, "bridge-sample  ⌈log₂L⌉ levels", rotation=90, va="center",
            ha="center", color=WARN, fontsize=11, fontweight="bold")

    ax.text(0.0, 5.25, "Up once, down once — and every midpoint on a level is drawn in parallel",
            fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(0.0, 4.92, "Associative contraction of positive transfer operators, then midpoint bridge conditionals",
            fontsize=11, color=MUTED, ha="left", va="top")
    save(fig, "fig02_tree_schematic.png")


# ======================================================================
# FIG 03 -- executed levels are exactly log2 L (measured)
# ======================================================================
def fig03():
    L = np.array([32, 64, 128, 256, 512])
    lev = np.array([5, 6, 7, 8, 9])
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = np.arange(len(L))
    ax.bar(x, lev, width=0.5, color=ACCENT, zorder=3, label="executed barriers (instrumented)")
    ax.plot(x, np.log2(L), "o--", color=WARN, ms=11, mfc="none", mew=2.6,
            label="⌈log₂ L⌉ (theory)")
    for xi, v in zip(x, lev):
        ax.text(xi, v + 0.22, str(v), ha="center", fontweight="bold", color=ACCENT, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L = {v}" for v in L])
    ax.set_ylim(0, 11)
    frame(ax, None, "Executed synchronisation barriers",
          "Not a bound — a measurement",
          "Downward bridge recursion, instrumented level by level")
    ax.legend(loc="upper left")
    tag(ax, "theory hit exactly, 5 for 5", x=0.98, y=0.55)
    save(fig, "fig03_executed_levels.png")


# ======================================================================
# FIG 04 -- critical path (log) vs one-worker wall time (linear)
# ======================================================================
def fig04():
    L = np.array([32, 64, 128, 256, 512])
    tcrit = np.array([1.00, 1.22, 1.44, 1.58, 2.03])
    L4 = np.array([32, 64, 128, 256])
    w1 = np.array([5.65, 11.22, 22.14, 45.29])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    ax = axes[0]
    lv = np.log2(L)
    ax.plot(lv, tcrit, "-o", color=ACCENT)
    p = np.polyfit(lv, tcrit, 1)
    xs = np.linspace(4.8, 9.2, 50)
    ax.plot(xs, np.polyval(p, xs), "--", color=MUTED, lw=1.8)
    ax.set_xticks(lv)
    ax.set_xticklabels([f"{v}\n(L={l})" for v, l in zip(lv.astype(int), L)])
    frame(ax, "log₂ L", "Instrumented critical path (normalised)",
          "Critical path: affine in log₂ L")
    ax.text(0.04, 0.90, "R² = 0.962", transform=ax.transAxes, color=ACCENT,
            fontsize=12.5, fontweight="bold")

    ax = axes[1]
    ax.plot(L4, w1, "-o", color=WARN)
    ax.set_xscale("log", base=2)
    ax.set_xticks(L4)
    ax.set_xticklabels([str(v) for v in L4])
    frame(ax, "L", "One-worker wall time (ms)", "Total work: linear in L")
    ax.text(0.04, 0.90, "8× L → 8× time", transform=ax.transAxes, color=WARN,
            fontsize=12.5, fontweight="bold")
    fig.suptitle("Depth and work are different quantities — and they measure differently",
                 x=0.005, y=1.045, ha="left", fontsize=15, fontweight="bold")
    save(fig, "fig04_critical_path.png")


# ======================================================================
# FIG 05 -- raw throughput, Gaussian calibration
# ======================================================================
METHODS = ["PSampling", "P-seq. Gibbs", "AIES-128", "PT-5", "MTM-5"]
RANKCAL = {  # r -> method -> (wall, samp/s k, cov, W2, ESS, ESS/s k)
    2: {"PSampling": (.0037, 1123.5, .0806, .0281, 4096, 1123.5),
        "P-seq. Gibbs": (.0264, 155.0, .0977, .0343, 657, 24.9),
        "AIES-128": (.0874, 47.0, .6804, .1664, 726, 8.34),
        "PT-5": (.2743, 14.9, .5502, .1779, 18.5, .0675),
        "MTM-5": (1.2078, 3.39, .4606, .1597, 35.1, .0291)},
    4: {"PSampling": (.0038, 1103.4, .0714, .0297, 4096, 1103.4),
        "P-seq. Gibbs": (.0557, 152.8, .1154, .0361, 540, 20.4),
        "AIES-128": (.0938, 44.0, .6667, .2141, 727, 7.79),
        "PT-5": (.2888, 14.2, .4838, .1983, 15.9, .0553),
        "MTM-5": (1.1803, 3.47, .4190, .1551, 24.4, .0206)},
    8: {"PSampling": (.0038, 1089.9, .0728, .0309, 4096, 1089.9),
        "P-seq. Gibbs": (.0276, 156.6, .1075, .0379, 381, 14.5),
        "AIES-128": (.0972, 42.4, .6405, .2239, 731, 7.57),
        "PT-5": (.2826, 14.5, .5069, .1841, 15.2, .0541),
        "MTM-5": (1.2000, 3.42, .4452, .1364, 16.1, .0132)},
    16: {"PSampling": (.0049, 838.1, .0805, .0283, 4096, 838.1),
         "P-seq. Gibbs": (.0336, 136.9, .1321, .0543, 472, 16.0),
         "AIES-128": (.1043, 39.9, .6247, .2365, 740, 7.24),
         "PT-5": (.2990, 13.7, .5784, .1887, 15.9, .0524),
         "MTM-5": (1.2510, 3.28, .4470, .1611, 29.0, .0231)},
}


def fig05():
    vals = [RANKCAL[2][m][1] for m in METHODS]
    fig, ax = plt.subplots(figsize=(10, 5.3))
    y = np.arange(len(METHODS))[::-1]
    cols = [C[m] for m in METHODS]
    ax.barh(y, vals, height=0.55, color=cols, zorder=3)
    ax.set_xscale("log")
    for yi, v, m in zip(y, vals, METHODS):
        ax.text(v * 1.25, yi, f"{v:,.1f}k/s", va="center", fontsize=11.5,
                fontweight="bold", color=C[m])
    ax.set_yticks(y)
    ax.set_yticklabels(METHODS)
    ax.set_xlim(1, 6000)
    frame(ax, "Samples per second  (thousands, log scale)", None,
          "1.12 million samples per second",
          "d = 64 Gaussian, B = 4096, retained rank r = 2, five-core CPU", grid="x")
    tag(ax, "331× faster than MTM-5", x=0.98, y=0.22)
    save(fig, "fig05_throughput.png")


# ======================================================================
# FIG 06 -- ESS per second, the headline ratio
# ======================================================================
def fig06():
    fig, ax = plt.subplots(figsize=(10, 5.3))
    y = np.arange(len(METHODS))[::-1]
    vals = [RANKCAL[2][m][5] for m in METHODS]
    ax.barh(y, vals, height=0.55, color=[C[m] for m in METHODS], zorder=3)
    ax.set_xscale("log")
    for yi, v, m in zip(y, vals, METHODS):
        lab = f"{v:,.1f}k" if v >= 1 else f"{v*1000:,.1f}/s"
        ax.text(v * 1.35, yi, lab, va="center", fontsize=11.5,
                fontweight="bold", color=C[m])
    ax.set_yticks(y)
    ax.set_yticklabels(METHODS)
    ax.set_xlim(1e-2, 2e4)
    frame(ax, "Effective sample size per second  (thousands, log scale)", None,
          "Every PSampling draw is independent, so ESS = B",
          "d = 64 Gaussian, r = 2. Baseline ESS from the same autocorrelation estimator", grid="x")
    tag(ax, "38,600× the ESS/s of MTM-5\n16,600× that of PT-5", x=0.98, y=0.26, size=12.5)
    save(fig, "fig06_ess_per_second.png")


# ======================================================================
# FIG 07 -- wall time across retained ranks
# ======================================================================
def fig07():
    ranks = [2, 4, 8, 16]
    fig, ax = plt.subplots(figsize=(10.4, 5.3))
    w = 0.16
    x = np.arange(len(ranks))
    for k, m in enumerate(METHODS):
        vals = [RANKCAL[r][m][0] for r in ranks]
        ax.bar(x + (k - 2) * w, vals, width=w, color=C[m], label=m, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"retained rank r = {r}" for r in ranks])
    ax.set_ylim(1e-3, 5)
    frame(ax, None, "Wall time for 4096 draws (s, log scale)",
          "Flat in rank, and three orders of magnitude below the loop-based baselines")
    ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig07_walltime_by_rank.png")


# ======================================================================
# FIG 08 -- accuracy plane
# ======================================================================
def fig08():
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    for m in METHODS:
        cov = [RANKCAL[r][m][2] for r in (2, 4, 8, 16)]
        w2 = [RANKCAL[r][m][3] for r in (2, 4, 8, 16)]
        ax.scatter(cov, w2, s=190 if m == "PSampling" else 110,
                   color=C[m], label=m, zorder=4,
                   edgecolor="white", linewidth=1.6)
    ax.add_patch(Rectangle((0.055, 0.020), 0.075, 0.045, fc="#E3FAFC",
                           ec=ACCENT, ls="--", lw=1.6, zorder=1))
    ax.text(0.135, 0.030, "PSampling + parallel Gibbs\nlive down here", color=ACCENT,
            fontsize=11.5, fontweight="bold", va="center")
    frame(ax, "Relative covariance error", "Sliced 2-Wasserstein distance",
          "Bottom-left corner is the whole game",
          "Each method plotted at all four retained ranks (r = 2, 4, 8, 16)", grid="both")
    ax.legend(loc="upper right")
    save(fig, "fig08_accuracy_plane.png")


# ======================================================================
# FIG 09 / 10 -- multimodal stress test
# ======================================================================
MIX = {  # Delta -> method -> (wall, mode err, cov err, W2, trans/1k or None)
    2: {"PSampling": (.0049, .0058, .0700, .0392, None),
        "P-seq. Gibbs": (.0084, .0181, .0695, .0409, 267.3),
        "AIES-128": (.3736, .4564, .7978, .3979, 4.87),
        "PT-5": (1.472, .0693, .6440, .2422, 47.13),
        "MTM-5": (2.570, .1496, .4007, .1733, 28.82)},
    4: {"PSampling": (.0047, .0063, .0453, .0378, None),
        "P-seq. Gibbs": (.0069, .0577, .0523, .0709, 44.53),
        "AIES-128": (.3475, .4998, .8971, .5722, .084),
        "PT-5": (1.501, .2543, .6186, .3957, 36.22),
        "MTM-5": (2.458, .1411, .3437, .2052, 5.78)},
    6: {"PSampling": (.0044, .0121, .0281, .0381, None),
        "P-seq. Gibbs": (.0072, .0836, .0472, .1271, 2.77),
        "AIES-128": (.3604, .5000, .9596, .7693, 0.0),
        "PT-5": (1.526, .4045, .6976, .6267, 22.79),
        "MTM-5": (2.475, .3996, .6717, .5830, .73)},
    8: {"PSampling": (.0045, .0083, .0229, .0409, None),
        "P-seq. Gibbs": (.0068, .5000, .9282, .7442, 0.0),
        "AIES-128": (.3589, .5000, .9753, .8136, 0.0),
        "PT-5": (1.366, .4368, .7528, .7009, 10.01),
        "MTM-5": (2.302, .5000, .9297, .7398, 0.0)},
}
DELTAS = [2, 4, 6, 8]


def fig09():
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for m in METHODS:
        v = [MIX[d][m][1] for d in DELTAS]
        ax.plot(DELTAS, v, "-o", color=C[m], label=m,
                lw=3.4 if m == "PSampling" else 2.2,
                ms=10 if m == "PSampling" else 7)
    ax.axhline(0.5, color=MUTED, ls=":", lw=1.6)
    ax.text(8.05, 0.505, "total failure\n(all mass in one mode)", color=MUTED,
            fontsize=10.5, va="bottom", ha="right")
    ax.set_xticks(DELTAS)
    frame(ax, "Mahalanobis separation Δ between the two modes", "Mode-mass error",
          "The representation does not care how far apart the modes are",
          "d = 64 two-component Gaussian mixture, rank(U) = 8, 4096 retained samples")
    ax.set_ylim(-0.03, 0.74)
    ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    tag(ax, "PSampling: .0058 → .0083\nacross the whole sweep", x=0.98, y=0.36, size=12)
    save(fig, "fig09_mode_error_vs_delta.png")


def fig10():
    fig, ax = plt.subplots(figsize=(10, 5.4))
    bmeth = ["P-seq. Gibbs", "AIES-128", "PT-5", "MTM-5"]
    x = np.arange(len(DELTAS))
    w = 0.19
    for k, m in enumerate(bmeth):
        v = [MIX[d][m][4] for d in DELTAS]
        b = ax.bar(x + (k - 1.5) * w, np.maximum(v, 1e-3), width=w,
                   color=C[m], label=m, zorder=3)
        for xi, vi, rect in zip(x + (k - 1.5) * w, v, b):
            if vi == 0:
                ax.text(xi, 1.4e-3, "0", ha="center", va="bottom",
                        color=C[m], fontsize=10.5, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Δ = {d}" for d in DELTAS])
    ax.set_ylim(1e-3, 2e3)
    frame(ax, None, "Mode transitions per 1000 states (log scale)",
          "Chains stop crossing. PSampling never had to cross.",
          "Independent draws have the symmetric i.i.d. transition rate by construction")
    ax.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.axhspan(1e-3, 3e-3, color="#FFF0F6", zorder=0)
    save(fig, "fig10_mode_transitions.png")


if __name__ == "__main__":
    fig01(); fig02(); fig03(); fig04(); fig05()
    fig06(); fig07(); fig08(); fig09(); fig10()
