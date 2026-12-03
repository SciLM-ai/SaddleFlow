"""
Distinct connected saddles found by several models on the same Al draws, from eval_connected_uncond.py runs.

    python examples/Al_adatom/connected_distinct.py flags=<eval dir> soft=<eval dir> soft_zero_condition=<eval dir> \\
        --out <report.txt>

Each run is one model's eval_connected_uncond.py output on the same endpoints (connected_inputs.py: the same sample.py
draws, paired by eval). A draw finds a saddle when its verdict is success or near success: Sella refined it to a
first-order saddle within 0.2 A of the endpoint, connected to the minimum, with a barrier at most the run's
--max-barrier.

The saddles of every run are pooled and grouped two ways (sella_check.Geometry):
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
from sella_check import SAME, Geometry      # noqa: E402

FOUND = ("success", "near success")


# Symmetry classes of saddles: a saddle and its copies under the in-plane operations about the adatom
# (sella_check.Geometry) are one class. Moved here from the mirror-symmetry balance analysis so this evaluation needs
# nothing else.
OFF_SITE = 0.3      # A: an atom this far from every site of the minimum has left its site


def off_site(geo, pos):
    """The atoms (mobile-atom indices, ascending) more than OFF_SITE from every site of the minimum. An atom within
    OFF_SITE of its own site is not one, so only the others are compared with every site."""
    sites = geo.minimum.positions[geo.mobile]
    idx = np.flatnonzero(np.linalg.norm(geo.mic(pos - sites), axis=1) > OFF_SITE)
    if len(idx):
        d = np.linalg.norm(geo.mic(pos[idx][:, None, :] - sites[None, :, :]), axis=-1).min(1)
        idx = idx[d > OFF_SITE]
    return idx


def covers(geo, points, pos):
    """Whether every one of `points` is within SAME of some atom of `pos`: necessary for set_distance < SAME."""
    if len(points) == 0:
        return True
    return bool((np.linalg.norm(geo.mic(points[:, None, :] - pos[None, :, :]), axis=-1).min(1) < SAME).all())


def signature(geo, pos):
    """What the operations leave unchanged: the sorted in-plane distances from the adatom's column and the sorted
    heights of the atoms that have left their sites, and the sorted heights of all atoms."""
    off = pos[off_site(geo, pos)]
    rel = geo.mic(off - geo.centre)
    return np.sort(np.linalg.norm(rel[:, :2], axis=1)), np.sort(off[:, 2]), np.sort(pos[:, 2])


def may_match(a, b):
    """A necessary condition for two structures to be one operation apart (within SAME)."""
    return all(len(x) == len(y) and (len(x) == 0 or np.abs(x - y).max() < SAME) for x, y in zip(a, b))


def _heights(sigs):
    """The sorted heights of all atoms (the last part of every signature), stacked: a vectorised first filter."""
    return np.stack([s[2] for s in sigs]) if sigs else np.zeros((0, 0))


def classes(geo, saddles=None):
    """Union-find over saddles (mobile-atom positions; default the dataset's): i and j are one class when an operation
    maps saddle i onto saddle j. Returns each saddle's class label (the index of a member)."""
    saddles = geo.ref if saddles is None else saddles
    parent = list(range(len(saddles)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sig = [signature(geo, r) for r in saddles]
    off = [r[off_site(geo, r)] for r in saddles]
    z = _heights(sig)
    for i, r in enumerate(saddles):
        close = i + 1 + np.flatnonzero(np.abs(z[i + 1:] - z[i]).max(1) < SAME) if i + 1 < len(saddles) else []
        candidates = [int(j) for j in close if root(j) != root(i) and may_match(sig[i], sig[j])]
        for M in geo.ops.values():
            if not candidates:
                break
            moved, moved_off = geo.apply(r, M), geo.apply(off[i], M)      # the operations map sites onto sites
            for j in list(candidates):
                if (covers(geo, moved_off, saddles[j]) and covers(geo, off[j], moved)
                        and geo.set_distance(moved, saddles[j]) < SAME):
                    parent[root(j)] = root(i)
                    candidates.remove(j)
    return [root(i) for i in range(len(saddles))]


def read_rows(directory):
    rows = json.loads((Path(directory) / "results.json").read_text())
    return {int(r["eval"]): r for r in rows}


def structures(geo, positions):
    """Greedy grouping of saddles (mobile atoms) within SAME, relabelled atoms allowed: (labels, representatives).
    Each structure joins the first earlier representative it matches."""
    reps, rep_sig, rep_off, labels = [], [], [], []
    z = None                                                 # the representatives' sorted heights, grown as needed
    for pos in positions:
        sig = signature(geo, pos)
        off = pos[off_site(geo, pos)]
        hit = None
        if reps:
            for k in np.flatnonzero(np.abs(z[: len(reps)] - sig[2]).max(1) < SAME):
                if (may_match(sig, rep_sig[k]) and covers(geo, off, reps[k]) and covers(geo, rep_off[k], pos)
                        and geo.set_distance(pos, reps[k]) < SAME):
                    hit = int(k)
                    break
        if hit is None:
            if z is None or len(reps) == len(z):
                z = np.concatenate([z, np.zeros_like(z)]) if z is not None else np.zeros((64, len(sig[2])))
            z[len(reps)] = sig[2]
            reps.append(pos); rep_sig.append(sig); rep_off.append(off); hit = len(reps) - 1
        labels.append(hit)
    return labels, reps


def swap_test(lx, ly, swaps, rng):
    """Paired swap test of distinct counts: lx, ly are the two runs' labels per draw (None: nothing found). Returns
    (observed difference in distinct labels, two-sided p, only in x, only in y)."""
    X, Y = set(lx) - {None}, set(ly) - {None}
    obs = len(X) - len(Y)
    null = []
    for _ in range(swaps):
        swap = rng.random(len(lx)) < 0.5
        sx = {u if not w else v for u, v, w in zip(lx, ly, swap)} - {None}
        sy = {v if not w else u for u, v, w in zip(lx, ly, swap)} - {None}
        null.append(len(sx) - len(sy))
    return obs, (1 + sum(abs(n) >= abs(obs) for n in null)) / (1 + len(null)), len(X - Y), len(Y - X)


def in_dataset(geo, reps, rep_class):
    """Classes that hold a dataset saddle: a representative one operation (or none) away from one."""
    ref_sig = [signature(geo, r) for r in geo.ref]
    ref_off = [r[off_site(geo, r)] for r in geo.ref]
    known = set()
    for k, pos in enumerate(reps):
        if rep_class[k] in known:
            continue
        off = pos[off_site(geo, pos)]
        moved = [(geo.apply(pos, M), geo.apply(off, M)) for M in geo.ops.values()]
        sig = signature(geo, pos)                           # the operations leave the signature unchanged
        for j, r in enumerate(geo.ref):
            if may_match(sig, ref_sig[j]) and any(covers(geo, mo, r) and covers(geo, ref_off[j], m)
                                                  and geo.set_distance(m, r) < SAME for m, mo in moved):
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
                    obs, pval, only_x, only_y = swap_test(lx, ly, a.swaps, rng)
                    out.append(f"{what} {obs:+d} (p {pval:.3f}), only {x} {only_x} / only {y} {only_y}")
                lines.append(f"    {x} - {y}: " + ";  ".join(out))
        lines.append("")

    text = "\n".join(lines)
    Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
