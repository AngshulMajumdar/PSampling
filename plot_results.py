"""Generate project-page figures from the archived numerical records only."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
E = ROOT / "experiments"
F = ROOT / "figures"
F.mkdir(exist_ok=True)
def read(name):
    return json.loads((E / (name + ".json")).read_text())

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})
def save(fig, name):
    fig.tight_layout()
    fig.savefig(F / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

co = read("coarea_results")["rows"]
fig, ax = plt.subplots(figsize=(7.2, 4.5))
for d in sorted({r["delta"] for r in co}, reverse=True):
    rows = sorted([r for r in co if r["delta"] == d], key=lambda r:r["n"])
    ax.loglog([r["n"] for r in rows], [r["full_tv_upper_estimate"] for r in rows],
              marker="o", label=f"δ = {d:g}")
ax.set(xlabel="Cells per coordinate per energy band", ylabel="Estimated full-TV upper bound",
       title="Coupled coarea reconstruction")
ax.set_xticks([16, 32, 64, 128], labels=["16","32","64","128"])
ax.grid(True, which="both", alpha=.2); ax.legend()
save(fig, "revised_coarea.png")

q = read("quartic_results")
rows = [r for r in q["sweep"] if r["cap"] in [16,32,48,64]]
rows = sorted(rows, key=lambda r:r["cap"])
fig, ax = plt.subplots(figsize=(7.2, 4.5))
for key,label,marker in [("C_weighted","Stored-marginal certificate","o"),
                          ("reference_tv_bound","Independent endpoint-sum bound","s"),
                          ("observable_bias","Maximum reconstructed moment bias","^")]:
    ax.plot([r["cap"] for r in rows], [r[key] for r in rows], marker=marker, label=label)
ax.set_yscale("symlog", linthresh=1e-9)
ax.set_xticks([16,32,48,64]); ax.set(xlabel="Positive group cap", ylabel="Bound / bias",
                                      title="Quartic lattice: positive compression")
ax.grid(True, alpha=.2); ax.legend(fontsize=9)
save(fig, "revised_certificate.png")

fig, ax = plt.subplots(figsize=(7.2, 4.8))
for method in dict.fromkeys(r["method"] for r in q["matched"]):
    rows = sorted([r for r in q["matched"] if r["method"]==method], key=lambda r:r["B"])
    ax.loglog([r["total_s"] for r in rows], [r["max_rmse"] for r in rows],
              marker="o", label=method, linewidth=1.6)
ax.set(xlabel="Archived end-to-end time (s)", ylabel="Maximum observable RMSE",
       title="Lossy quartic-chain benchmark: point estimates")
ax.grid(True, which="both", alpha=.2); ax.legend(fontsize=8)
save(fig, "revised_matched_accuracy.png")

r = read("refinement_extra_results")
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for tol in sorted({v["tol"] for v in r},reverse=True):
    rows = sorted([v for v in r if v["tol"]==tol], key=lambda v:v["n"])
    ax.plot([v["n"] for v in rows], [v["selected_cap"]/v["n"] for v in rows],
            marker="o", label=f"TV tolerance {tol:g}")
ax.set(xlabel="Spatial grid size n", ylabel="Accepted group cap / n",
       title="Coupled refinement: compression versus fallback")
ax.set_xticks([24,48,96,192]); ax.set_ylim(0,1.05)
ax.grid(True, alpha=.2); ax.legend(fontsize=9)
save(fig, "revised_refinement.png")
