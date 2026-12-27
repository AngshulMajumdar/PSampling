"""Minimal example using the unchanged audited implementation (not a benchmark)."""
import argparse
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "experiments"))
from quartic import make, select_tree, certificate, tree_draw, obs

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nodes", type=int, default=64)
    p.add_argument("--transfers", type=int, default=63)
    p.add_argument("--tolerance", type=float, default=1e-4)
    p.add_argument("--draws", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.nodes < 2 or a.transfers < 2 or a.draws < 1 or not 0 <= a.tolerance <= 1:
        p.error("require nodes >= 2, transfers >= 2, draws >= 1, and tolerance in [0,1]")
    x, w, K, _ = make(a.nodes, a.transfers)
    caps = sorted({max(1, a.nodes // 4), max(1, a.nodes // 2), max(1, 3 * a.nodes // 4), a.nodes})
    root, cache, cap, attempts = select_tree(K, a.transfers, w, caps, a.tolerance)
    d = certificate(root, w, cache)
    X = tree_draw(root, w, x, a.draws, np.random.default_rng(a.seed))
    print("Accepted group cap:", cap, "/", a.nodes)
    print("Stored-marginal TV certificate (finite grid):", d["C_weighted"])
    print("Attempts:", attempts)
    print("Draw array shape:", X.shape)
    print("Observable means:", np.mean(obs(X), axis=0))

if __name__ == "__main__":
    main()
