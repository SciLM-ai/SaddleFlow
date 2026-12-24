"""How many distinct saddles does each model find per minimum? Reads eval_connected_uncond.py output directories.

    python examples/MaterialsSaddles/saddle_diversity.py soft=<connected dir> soft10=<connected dir> fm2=<connected dir>

Each minimum has --n_evals rollouts. A rollout counts when its verdict is success or near success (a connected
first-order saddle within 0.2 A of the endpoint, barrier at most 1 eV): the saddle it found is the one Sella refined
it to. Two of a minimum's saddles are the same when no atom differs by more than --same A (minimum image, rigid shift
removed for cells with no fixed atoms: eval_connected_uncond.distance).

Per model:
    minima        minima with at least one counted rollout, of all minima
    distinct      distinct saddles per minimum: mean and median over all minima (0 for a minimum with none)
    >= 2          share of minima with two or more distinct saddles
    total         distinct saddles summed over the minima
    per success   distinct saddles / counted rollouts (1 = every success a new saddle, low = the same one again)

The first model is the baseline: for each other one, the Wilcoxon p of the per-minimum distinct counts against it (the
runs must share --dataset, --n_minima and --seed, so minimum i is the same structure in every run).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).parent))
from eval_connected_uncond import distance, verdict  # noqa: E402

COUNTED = ("success", "near success")


def distinct_saddles(run_dir, same):
    """{minimum index: list of distinct saddles (Atoms)} and {minimum index: counted rollouts}, for one run."""
    run_dir = Path(run_dir)
    minima = read(run_dir / "minima.traj", ":")
    rows = json.loads((run_dir / "results.json").read_text())
    saddles = {i: [] for i in range(len(minima))}
    counted = {i: 0 for i in range(len(minima))}
    for row in rows:
        if row.get("error") or verdict(row) not in COUNTED:
            continue
        i = row["minimum"]
        counted[i] += 1
        saddle = minima[i].copy()
        saddle.positions = np.array(row["refined_positions"])
        if all(distance(saddle, other) > same for other in saddles[i]):
            saddles[i].append(saddle)
    return saddles, counted


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=<eval_connected_uncond.py out dir>; the first is the baseline")
    p.add_argument("--same", type=float, default=0.1, help="A: two saddles closer than this are the same saddle")
    args = p.parse_args()

    counts = {}
    print(f"Distinct connected first-order saddles per minimum (same saddle: within {args.same} A)\n")
    print(f"{'model':<12} {'minima':>9} {'mean':>6} {'median':>6} {'>= 2':>6} {'total':>6} {'per success':>12}  vs first")
    for k, run in enumerate(args.runs):
        name, run_dir = run.split("=", 1)
        saddles, counted = distinct_saddles(run_dir, args.same)
        n = np.array([len(saddles[i]) for i in sorted(saddles)])
        counts[name] = n
        found = int((n > 0).sum())
        successes = sum(counted.values())
        per_success = n.sum() / successes if successes else float("nan")
        vs = ""
        if k > 0:
            base = counts[next(iter(counts))]
            if len(base) != len(n):
                vs = "different minima: not paired"
            elif np.any(base != n):
                vs = f"Wilcoxon p = {wilcoxon(n, base).pvalue:.3g} (mean {n.mean() - base.mean():+.2f})"
            else:
                vs = "identical counts"
        print(f"{name:<12} {found:>4}/{len(n):<4} {n.mean():>6.2f} {np.median(n):>6.1f} {(n >= 2).mean():>6.0%} "
              f"{n.sum():>6} {per_success:>12.2f}  {vs}")


if __name__ == "__main__":
    main()
