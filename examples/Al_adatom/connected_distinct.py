"""
Distinct connected saddles found by several models on the same Al draws, from eval_connected_uncond.py runs.

    python examples/Al_adatom/connected_distinct.py flags=<eval dir> soft=<eval dir> soft_zero_condition=<eval dir> \\
        --out <report.txt>

Each run is one model's eval_connected_uncond.py output on the same endpoints (connected_inputs.py: the same sample.py
draws, paired by eval). A draw finds a saddle when its verdict is success or near success: Sella refined it to a
first-order saddle within 0.2 A of the endpoint, connected to the minimum, with a barrier at most the run's
--max-barrier.

The saddles of every run are pooled and grouped two ways (sella_check.Geometry, symmetry_balance):
    structures   within 0.2 A of each other, identical atoms allowed to swap
    classes      structures one in-plane symmetry operation about the adatom apart (rotations by 90, 180, 270, four
                 mirrors): the same hop at another orientation
and each class is marked as in the dataset when one of its structures matches a dataset saddle (any operation).

Per run: verdicts; distinct structures and classes found, split into in the dataset and new. Between every pair of
runs: the difference in distinct classes and structures, what only one of the two found, and a paired swap test: on
every draw the two runs' results are exchanged at random, and p is the share of such swaps whose difference is at
least as large as the observed one (two-sided). A bootstrap over draws is not used: resampling loses rare saddles, so
it biases distinct counts and their differences. --barrier also counts only saddles at most that high (e.g. 1 eV).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sella_check import SAME, Geometry                          # noqa: E402
from symmetry_balance import classes, may_match, signature      # noqa: E402

FOUND = ("success", "near success")


def read_rows(directory):
    rows = json.loads((Path(directory) / "results.json").read_text())
    return {int(r["eval"]): r for r in rows}


def structures(geo, positions):
    """Greedy grouping of saddles (mobile atoms) within SAME, relabelled atoms allowed: (labels, representatives)."""
    reps, rep_sig, labels = [], [], []
    for pos in positions:
        sig = signature(geo, pos)
        for k, (r, rs) in enumerate(zip(reps, rep_sig)):
            if may_match(sig, rs) and geo.set_distance(pos, r) < SAME:
                labels.append(k)
                break
        else:
            reps.append(pos); rep_sig.append(sig); labels.append(len(reps) - 1)
    return labels, reps


def in_dataset(geo, reps, rep_class):
    """Classes that hold a dataset saddle: a representative one operation (or none) away from one."""
    ref_sig = [signature(geo, r) for r in geo.ref]
    known = set()
    for k, pos in enumerate(reps):
        if rep_class[k] in known:
            continue
        moved = [geo.apply(pos, M) for M in geo.ops.values()]
        sig = signature(geo, pos)                           # the operations leave the signature unchanged
        for j, r in enumerate(geo.ref):
            if may_match(sig, ref_sig[j]) and any(geo.set_distance(m, r) < SAME for m in moved):
                known.add(rep_class[k])
                break
    return known


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=<eval_connected_uncond.py --out-dir>; the first is the baseline")
    p.add_argument("--barrier", type=float, default=None, help="also count only saddles at most this high (eV)")
    p.add_argument("--traj", default=str(HERE / "al_triplets.traj"))
    p.add_argument("--swaps", type=int, default=2000, help="random swaps for the paired test")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    geo = Geometry(a.traj)
    names = [r.split("=", 1)[0] for r in a.runs]
    runs = {n: read_rows(r.split("=", 1)[1]) for n, r in zip(names, a.runs)}
    draws = sorted(set.intersection(*(set(v) for v in runs.values())))
    if any(len(v) != len(draws) for v in runs.values()):
        print(f"warning: runs differ in draws; using the {len(draws)} they share", flush=True)

    found = []                                               # (run, draw, barrier, mobile positions)
    for n in names:
        for d in draws:
            r = runs[n][d]
            if r.get("verdict") in FOUND:
                found.append((n, d, r["barrier"], np.array(r["refined_positions"])[geo.mobile]))
    s_label, reps = structures(geo, [f[3] for f in found])
    rep_class = classes(geo, reps)
    known = in_dataset(geo, reps, rep_class)
    caps = sorted({runs[n][d].get("max_barrier", 1.0) for n in names for d in draws})

    lines = [f"Connected saddles from the same {len(draws)} Al draws per model (eval_connected_uncond.py; barrier limit "
             f"{', '.join(f'{c:g}' for c in caps)} eV; hessian "
             f"{', '.join(sorted({str(runs[n][d].get('hessian', 'dense')) for n in names for d in draws}))})",
             f"pooled: {len(found)} saddles found, {len(reps)} distinct structures, {len(set(rep_class))} classes "
             f"({len({rep_class[k] for k in range(len(reps))} & known)} hold a dataset saddle)", ""]

    lines += ["VERDICTS", "  run                         " + "".join(f"{v:>22s}" for v in
                                                                           ("success", "near success", "stayed",
                                                                            "failure", "error"))]
    for n in names:
        c = Counter(runs[n][d].get("verdict") for d in draws)
        cells = [c.get("success", 0), c.get("near success", 0), c.get("stayed at the minimum", 0), c.get("failure", 0),
                 c.get("error", 0)]
        lines.append(f"  {n:28s}" + "".join(f"{x:>14d} ({100 * x / len(draws):4.1f}%)" for x in cells))
    lines.append("")

    for cap in ([None] + ([a.barrier] if a.barrier is not None else [])):
        per = {n: {} for n in names}                         # run -> draw -> (structure, class)
        for (n, d, b, _), s in zip(found, s_label):
            if cap is None or b <= cap:
                per[n][d] = (s, rep_class[s])
        title = "ALL FOUND SADDLES" if cap is None else f"SADDLES AT MOST {cap:g} eV"
        lines += [title, f"  {'run':28s} {'found':>6s} {'structures':>11s} {'(new)':>7s} {'classes':>8s} {'(new)':>7s}"]
        for n in names:
            st = {v[0] for v in per[n].values()}
            cl = {v[1] for v in per[n].values()}
            new_st = [x for x in st if rep_class[x] not in known]
            lines.append(f"  {n:28s} {len(per[n]):6d} {len(st):11d} {len(new_st):7d} {len(cl):8d} {len(cl - known):7d}")
        rng = np.random.default_rng(0)
        lines.append(f"  paired differences (swap test over the {len(draws)} draws, {a.swaps} swaps)")
        for i, x in enumerate(names):
            for y in names[:i]:
                out = []
                for k, what in ((1, "classes"), (0, "structures")):
                    lx = [per[x][d][k] if d in per[x] else None for d in draws]
                    ly = [per[y][d][k] if d in per[y] else None for d in draws]
                    X, Y = set(lx) - {None}, set(ly) - {None}
                    obs = len(X) - len(Y)
                    null = []
                    for _ in range(a.swaps):
                        swap = rng.random(len(draws)) < 0.5
                        sx = {u if not w else v for u, v, w in zip(lx, ly, swap)} - {None}
                        sy = {v if not w else u for u, v, w in zip(lx, ly, swap)} - {None}
                        null.append(len(sx) - len(sy))
                    pval = (1 + sum(abs(n) >= abs(obs) for n in null)) / (1 + len(null))
                    out.append(f"{what} {obs:+d} (p {pval:.3f}), only {x} {len(X - Y)} / only {y} {len(Y - X)}")
                lines.append(f"    {x} - {y}: " + ";  ".join(out))
        lines.append("")

    text = "\n".join(lines)
    Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
