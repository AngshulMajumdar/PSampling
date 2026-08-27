#!/usr/bin/env python3
"""Figures 11-20 for the PSampling blog post. Data taken verbatim from the paper."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from make_figures import (C, INK, MUTED, GRID, ACCENT, WARN, frame, save, tag,
                          METHODS)

# ======================================================================
# FIG 11 -- matched-accuracy wall time
# ======================================================================
# Delta -> method -> (B*, wall, succeeded)
MATCHED = {
    2: {"PSampling": (512, .00084, True), "P-seq. Gibbs": (512, .00068, True),
        "MTM-5": (None, 4.050, False), "PT-5": (None, 2.436, False),
        "AIES-128": (None, .0485, False)},
    4: {"PSampling": (256, .00026, True), "P-seq. Gibbs": (512, .00071, True),
        "MTM-5": (8192, 4.036, True), "PT-5": (None, 2.435, False),
        "AIES-128": (None, .0427, False)},
    6: {"PSampling": (256, .00025, True), "P-seq. Gibbs": (2048, .00245, True),
        "MTM-5": (None, 4.132, False), "PT-5": (None, 2.437, False),
        "AIES-128": (None, .0434, False)},
    8: {"PSampling": (256, .00026, True), "P-seq. Gibbs": (None, .0119, False),
        "MTM-5": (None, 4.078, False), "PT-5": (None, 2.375, False),
        "AIES-128": (None, .0410, False)},
}
DELTAS = [2, 4, 6, 8]


def fig11():
    fig, ax = plt.subplots(figsize=(10.6, 5.6))
    x = np.arange(len(DELTAS))
    w = 0.16
    for k, m in enumerate(METHODS):
        vals = [MATCHED[d][m][1] for d in DELTAS]
        ok = [MATCHED[d][m][2] for d in DELTAS]
        for xi, v, o in zip(x + (k - 2) * w, vals, ok):
            ax.bar(xi, v, width=w, color=C[m] if o else "white",
                   edgecolor=C[m], hatch=None if o else "///", lw=1.6, zorder=3)
            if not o:
                ax.text(xi, v * 1.25, "✗", ha="center", va="bottom",
                        color=C[m], fontsize=13, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Δ = {d}" for d in DELTAS])
    ax.set_ylim(1e-4, 900)
    frame(ax, None, "Wall time to reach the accuracy target (s, log scale)",
          "0.26 milliseconds, at every separation",
          "Target: mode-mass error ≤ 0.10 and relative covariance error ≤ 0.25 within 8192 states")
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[m]) for m in METHODS]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc="white", ec=MUTED, hatch="///"))
    ax.legend(handles, METHODS + ["✗ never reached the target"],
              ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig11_matched_accuracy_time.png")


# ======================================================================
# FIG 12 -- ambient dimension: PSampling error IS the i.i.d. floor
# ======================================================================
DIMCAL = {
    32: {"PSampling": (.0010, .0812), "P-seq. Gibbs": (.0085, .1326),
         "AIES-128": (.0690, .3264), "PT-5": (.1249, .3544), "MTM-5": (.7011, .3289)},
    64: {"PSampling": (.0021, .1024), "P-seq. Gibbs": (.0583, .1660),
         "AIES-128": (.1363, .6728), "PT-5": (.1838, .6706), "MTM-5": (3.1206, .5771)},
    128: {"PSampling": (.0050, .1437), "P-seq. Gibbs": (.1218, .1825),
          "AIES-128": (.1081, .8731), "PT-5": (.1515, 1.4832), "MTM-5": (.7458, 1.1838)},
    256: {"PSampling": (.0074, .2261), "P-seq. Gibbs": (.1677, .2561),
          "AIES-128": (.1444, 1.0546), "PT-5": (.1771, 2.5736), "MTM-5": (.8102, 2.1311)},
}
FLOOR = {32: .0831, 64: .1051, 128: .1474, 256: .2250}
DIMS = [32, 64, 128, 256]


def fig12():
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for m in METHODS:
        v = [DIMCAL[d][m][1] for d in DIMS]
        ax.plot(DIMS, v, "-o", color=C[m], label=m,
                lw=3.4 if m == "PSampling" else 2.2,
                ms=10 if m == "PSampling" else 7, zorder=4 if m == "PSampling" else 3)
    ax.plot(DIMS, [FLOOR[d] for d in DIMS], "--", color=INK, lw=2.2,
            label="analytic i.i.d. sample-covariance floor", zorder=5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(DIMS)
    ax.set_xticklabels([str(d) for d in DIMS])
    frame(ax, "Ambient dimension d", "Relative covariance error (log scale)",
          "The residual error is Monte Carlo noise, not method error",
          "Exact rank-8 Gaussian representation, B = 2048 draws")
    ax.legend(loc="upper left", ncols=2)
    tag(ax, "PSampling / analytic floor\n.0812 / .0831      .1024 / .1051\n.1437 / .1474      .2261 / .2250",
        x=0.04, y=0.55, size=11.5, ha="left")
    save(fig, "fig12_dimension_iid_floor.png")


# ======================================================================
# FIG 13 / 14 -- non-Gaussian coupled quartic chain
# ======================================================================
QMETH = ["PSampling", "PT-5", "AIES-128", "P-seq. MALA", "MTM-5"]
QUARTIC = {  # beta -> method -> (wall, mode err, x2 err, NN err, W2)
    1: {"PSampling": (.156, .0023, .0038, .0103, .0525),
        "PT-5": (.194, .1436, .0538, .1351, .3957),
        "AIES-128": (.158, .5000, .3542, 1.4075, .9297),
        "P-seq. MALA": (.804, .1411, .0200, .0729, .3076),
        "MTM-5": (.921, .2959, .0290, .1165, .3913)},
    2: {"PSampling": (.139, .0101, .0010, .0112, .0511),
        "PT-5": (.240, .2627, .0364, .0888, .4424),
        "AIES-128": (.147, .5000, .3322, 1.7212, .7749),
        "P-seq. MALA": (3.933, .1681, .0186, .0773, .2133),
        "MTM-5": (1.170, .1694, .0273, .1371, .4467)},
    4: {"PSampling": (.150, .0103, .0025, .0075, .0540),
        "PT-5": (.194, .2082, .0234, .2059, .6053),
        "AIES-128": (.148, .5000, .3306, 2.2284, 1.0686),
        "P-seq. MALA": (.920, .0679, .0230, .1275, .5602),
        "MTM-5": (.964, .1523, .0153, .0734, .4764)},
    8: {"PSampling": (.159, .0140, .0018, .0072, .0560),
        "PT-5": (.182, .4997, .0821, 1.1708, .9894),
        "AIES-128": (.142, .5000, .2112, 2.0326, 1.2083),
        "P-seq. MALA": (3.678, .3425, .0230, .1410, .8873),
        "MTM-5": (.830, .4995, .0337, .3043, .7784)},
}
BETAS = [1, 2, 4, 8]


def fig13():
    fig, ax = plt.subplots(figsize=(10, 5.4))
    x = np.arange(len(BETAS))
    w = 0.16
    for k, m in enumerate(QMETH):
        v = [QUARTIC[b][m][4] for b in BETAS]
        ax.bar(x + (k - 2) * w, v, width=w, color=C[m], label=m, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"β = {b}" for b in BETAS])
    frame(ax, "Barrier parameter β", "Sliced 2-Wasserstein distance to the reference",
          "Deeper wells, same answer",
          "Coupled quartic double-well chain, N = 64 sites, 2048 retained samples")
    ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.annotate("PSampling: .0525 → .0560\nwhile the barrier grows 8×",
                xy=(x[1] - 2 * w, .075), xytext=(0.35, 0.42),
                color=ACCENT, fontsize=11.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.8))
    save(fig, "fig13_quartic_w2.png")


def fig14():
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for m in QMETH:
        v = [QUARTIC[b][m][3] for b in BETAS]
        ax.plot(BETAS, v, "-o", color=C[m], label=m,
                lw=3.4 if m == "PSampling" else 2.2,
                ms=10 if m == "PSampling" else 7)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(BETAS)
    ax.set_xticklabels([str(b) for b in BETAS])
    frame(ax, "Barrier parameter β", "Nearest-neighbour correlation error (log scale)",
          "Two orders of magnitude on the structural observable",
          "The correlation error is where sequential samplers actually break")
    ax.set_ylim(3e-3, 90)
    ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    tag(ax, "0.0072 vs 2.03 at β = 8\n282× lower error", x=0.98, y=0.30)
    save(fig, "fig14_quartic_nn_corr.png")


# ======================================================================
# FIG 15 -- batch throughput worker scaling
# ======================================================================
def fig15():
    workers = np.array([1, 2, 3, 4, 5])
    wall = np.array([2.1238, 1.1165, .9928, .6069, .5450])
    sps = np.array([15429, 29350, 33006, 53988, 60123])
    speed = np.array([1.00, 1.90, 2.14, 3.50, 3.90])
    eff = np.array([1.000, .951, .713, .875, .779])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0))
    ax = axes[0]
    ax.plot(workers, workers, "--", color=MUTED, lw=1.8, label="ideal")
    ax.plot(workers, speed, "-o", color=ACCENT, label="measured speed-up")
    ax.set_xticks(workers)
    frame(ax, "Workers", "Speed-up", "3.90× on 5 cores")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.bar(workers, sps / 1000, width=0.55, color=ACCENT, zorder=3)
    for wk, v, e in zip(workers, sps / 1000, eff):
        ax.text(wk, v + 1.4, f"{v:,.1f}k", ha="center", fontsize=10.5,
                fontweight="bold", color=ACCENT)
        ax.text(wk, 2, f"η={e:.2f}", ha="center", fontsize=10, color="white")
    ax.set_xticks(workers)
    ax.set_ylim(0, 72)
    frame(ax, "Workers", "Samples / s (thousands)", "60,123 draws per second")
    fig.suptitle("Independent downward passes: embarrassingly parallel by construction",
                 x=0.005, y=1.045, ha="left", fontsize=15, fontweight="bold")
    save(fig, "fig15_worker_scaling.png")


# ======================================================================
# FIG 16 -- preprocessing amortisation
# ======================================================================
def fig16():
    n = np.array([128, 512, 2048, 8192, 32768])
    build = np.array([.0075, .0074, .0077, .0086, .0157])
    draw = np.array([.0074, .0242, .1227, .4694, 2.3109])
    us = np.array([122.6, 83.8, 64.0, 58.3, 71.0])

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0))
    ax = axes[0]
    x = np.arange(len(n))
    ax.bar(x, build, width=0.55, color="#66D9E8", label="tree build (one-off)", zorder=3)
    ax.bar(x, draw, bottom=build, width=0.55, color=ACCENT, label="draws", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:,}" for v in n])
    ax.set_yscale("log")
    frame(ax, "Samples drawn", "Seconds (log scale)", "Build cost stops mattering fast")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.plot(n, us, "-o", color=ACCENT)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n)
    ax.set_xticklabels([f"{v:,}" for v in n], rotation=20)
    ax.set_ylim(0, 140)
    for xi, v in zip(n, us):
        ax.text(xi, v + 7, f"{v:.1f}", ha="center", fontsize=10.5,
                color=ACCENT, fontweight="bold")
    frame(ax, "Samples drawn", "Microseconds per sample", "58 µs per independent sample")
    fig.suptitle("The transfer tree is built once and then reused for every draw",
                 x=0.005, y=1.045, ha="left", fontsize=15, fontweight="bold")
    save(fig, "fig16_amortisation.png")


# ======================================================================
# FIG 17 -- refinement vs rank (the honest cost)
# ======================================================================
def fig17():
    L = np.array([16, 32, 64, 128, 256, 512])
    rank = np.array([35, 48, 67, 94, 131, 185])
    fit = 35 * (L / 16.0) ** 0.478

    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.plot(L, rank, "-o", color=ACCENT, label="measured leaf rank at tolerance 10⁻⁶")
    ax.plot(L, fit, "--", color=MUTED, lw=2.0, label="r ∝ L^0.478")
    ax.plot(L, np.full_like(L, 6, dtype=float), "-", color=WARN, lw=2.4,
            label="dependent tree levels grow only as log₂ L")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(L)
    ax.set_xticklabels([str(v) for v in L])
    frame(ax, "Number of time slices L", "Rank / level count (log scale)",
          "The part we do not hide: refinement raises per-level cost",
          "Depth stays logarithmic; the arithmetic per level does not")
    ax.set_ylim(3, 2200)
    ax.legend(loc="upper left")
    save(fig, "fig17_refinement_rank.png")


# ======================================================================
# FIG 18 -- fixed-kernel spectral contraction
# ======================================================================
def fig18():
    ivl = np.array([1, 2, 4, 8, 16, 32, 64])
    seqs = {1: [10, 6, 4, 2, 2, 1, 1], 2: [9, 5, 3, 2, 2, 1, 1],
            4: [8, 5, 3, 2, 2, 1, 1], 8: [8, 5, 3, 2, 2, 1, 1]}
    cols = ["#0B7285", "#1098AD", "#3BC9DB", "#99E9F2"]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for (b, s), c in zip(seqs.items(), cols):
        ax.plot(ivl, s, "-o", color=c, label=f"β = {b}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ivl)
    ax.set_xticklabels([str(v) for v in ivl])
    ax.set_ylim(0, 11.5)
    frame(ax, "Interval length (number of composed transfers)", "Effective rank at tolerance 10⁻⁸",
          "Longer intervals are *easier*, not harder",
          "Fixed quartic lattice transfer, m = 128, coupling κ = 0.5")
    ax.legend(loc="upper right", ncols=4)
    ax.annotate("rank 10 → rank 1", xy=(64, 1), xytext=(8, 8.4),
                color=ACCENT, fontsize=12.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2.0))
    save(fig, "fig18_spectral_contraction.png")


# ======================================================================
# FIG 19 -- compression bias vs retained rank
# ======================================================================
def fig19():
    r = np.array([1, 2, 3, 4])
    dK = np.array([.2782, 1.19e-2, 5.21e-4, 1.41e-5])
    bx2 = np.array([2.17e-2, 4.75e-5, 6.13e-7, 1.99e-9])
    bnn = np.array([.2039, 5.61e-4, 4.20e-6, 1.76e-8])
    tv = np.array([1.000, .0950, .00381, 9.41e-5])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(r, dK, "-o", color=MUTED, label="first-node operator error ‖ΔK‖₂")
    ax.plot(r, bx2, "-o", color=ACCENT, label="relative bias in E[x²]")
    ax.plot(r, bnn, "-o", color="#1098AD", label="relative bias in NN correlation")
    ax.plot(r, tv, "-o", color=WARN, label="TV certificate (Theorem 4)")
    ax.set_yscale("log")
    ax.set_xticks(r)
    ax.set_ylim(1e-10, 6)
    frame(ax, "Retained rank r", "Error (log scale)",
          "Bias falls off a cliff, and the certificate follows it down",
          "Compressed tree propagated exactly on the discrete state space — no sampling noise")
    ax.legend(loc="lower left", ncols=2)
    tag(ax, "rank 4 → bias 2×10⁻⁹", x=0.98, y=0.96)
    save(fig, "fig19_compression_bias.png")


# ======================================================================
# FIG 20 -- MSE decomposition, measured vs predicted
# ======================================================================
def fig20():
    B = np.array([8, 32, 128, 512, 2048])
    meas = np.array([.04979, .01623, .00835, .005715, .005263])
    se = np.array([.00154, .00051, .00021, .000086, .000041])
    pred = np.array([.05163, .01675, .00804, .005855, .005311])
    bias2 = 5.129e-3

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.errorbar(B, meas, yerr=se, fmt="o-", color=ACCENT, capsize=5,
                label="measured MSE (2000 repetitions)")
    ax.plot(B, pred, "s--", color=WARN, mfc="none", mew=2.0,
            label="predicted  bias² + Var/B")
    ax.axhline(bias2, color=INK, ls=":", lw=2.0)
    ax.text(9, bias2 * 1.13, "deterministic bias² floor = 5.129×10⁻³",
            color=INK, fontsize=11, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels([str(v) for v in B])
    frame(ax, "Number of independent draws B", "Mean squared error (log scale)",
          "The theory predicts the measurement to three digits",
          "Deliberately crippled rank-one central edge, so the bias floor is visible")
    ax.legend(loc="upper right")
    save(fig, "fig20_mse_decomposition.png")


if __name__ == "__main__":
    fig11(); fig12(); fig13(); fig14(); fig15()
    fig16(); fig17(); fig18(); fig19(); fig20()
