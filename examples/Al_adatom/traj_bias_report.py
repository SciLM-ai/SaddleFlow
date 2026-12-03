"""
The trajectory-bias test on Al(100) + adatom: sample.py ball draws with and without --traj_bias, and, once they exist,
eval_connected_uncond.py's checks of the same draws.

    python examples/Al_adatom/traj_bias_report.py plain=<sample.py --out> traj_bias=<sample.py --out> ... \\
        [--connected plain=<eval dir> traj_bias=<eval dir> ...] --out <report.txt>

The first run is the baseline. Every run must be the same draws (sample.py --mode ball with the same --seed: the same
centre atom and the same start noise for draw j), so a difference between runs comes from the bias alone; runs of
different lengths are compared on the draws they share (the first ones). Draws at the same centre atom are the
repeated searches the bias is meant to spread: every draw sees the hills of the draws in earlier batches.

ENDPOINTS (sample.py output only; no saddle search)
    each endpoint against the dataset (as score.py: within 0.2 A of a dataset saddle, of the minimum, or elsewhere);
    the endpoints of all runs pooled and grouped into structures (within 0.2 A, identical atoms allowed to swap) and
    symmetry classes (one in-plane operation about the adatom apart), as connected_distinct.py does for saddles.
    Per run: distinct structures and classes (new: no dataset saddle in the class), repeats (a draw on a structure an
    earlier draw at the same centre reached), discovery per centre (distinct structures among a centre's first m
    draws, averaged over the centres with at least m), endpoint forces (sample.py --endpoint-fmax) and what the bias
    did (draws pushed, turn, push / model move, cap, angle from the endpoint to the nearest earlier hill).
    Against the baseline: the paired swap test of connected_distinct.py on distinct structures and classes.
    Distinct endpoints are not distinct saddles: a bias that only scattered endpoints around the same saddles would
    raise them too. The endpoint forces and the next section tell the two apart.

SADDLES (--connected: eval_connected_uncond.py on each run's endpoints, from connected_inputs.py; the draws checked
in every run)
    the same counts over the draws whose verdict is success or near success (Sella reached a first-order saddle within
    0.2 A of the endpoint, connected to the minimum, barrier within the run's limit), on the refined saddles; and the
    share of draws that found one, which a bias that pushes the model off its field would lower.
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ase.io import read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from connected_distinct import FOUND, classes, in_dataset, read_rows, structures, swap_test   # noqa: E402
from sella_check import SAME, Geometry                                                       # noqa: E402

BIAS_KEYS = ("traj_bias_steps", "traj_bias_turn", "traj_bias_max_ratio", "traj_bias_capped", "traj_bias_nearest_end")


def pairs(args):
    out = {}
    for a in args:
        if "=" not in a:
            raise SystemExit(f"expected name=<directory>, got {a!r}")
        name, path = a.split("=", 1)
        out[name] = Path(path)
    return out


def dataset_labels(geo, positions):
    """Per endpoint: the dataset saddle it is within SAME of (atom by atom, as score.py), -1 for the minimum, None."""
    ref = np.stack([geo.minimum.positions[geo.mobile]] + list(geo.ref))
    out = []
    for pos in positions:
        d = np.linalg.norm(geo.mic(pos[None] - ref), axis=-1).max(1)
        k = int(d.argmin())
        out.append(None if d[k] >= SAME else k - 1)
    return out


def discovery(labels, centres, depths):
    """Mean over centres of the distinct labels among each centre's first m draws, for every m in depths."""
    by = defaultdict(list)
    for lab, c in zip(labels, centres):
        by[c].append(lab)
    out = {}
    for m in depths:
        rows = [len(set(v[:m]) - {None}) for v in by.values() if len(v) >= m]
        out[m] = (float(np.mean(rows)), len(rows)) if rows else (float("nan"), 0)
    return out


def repeats(labels, centres):
    """Share of the draws with a label whose label an earlier draw at the same centre already had."""
    seen, rep, n = defaultdict(set), 0, 0
    for lab, c in zip(labels, centres):
        if lab is None:
            continue
        n += 1
        rep += lab in seen[c]
        seen[c].add(lab)
    return rep / max(n, 1)


def depths_for(centres):
    per = Counter(centres)
    top = sorted(per.values())[len(per) // 2] if per else 0          # at least half the centres reach it
    return [m for m in (2, 4, 8, 16, 32, 64) if m <= top] or [1]


def compare(lines, names, labels, rep_class, known, centres, swaps):
    """Distinct structures and classes per run, per-centre discovery, and the swap test against the first run."""
    depths = depths_for(centres)
    lines.append(f"  {'run':24s} {'found':>6s} {'structures':>11s} {'(new)':>6s} {'classes':>8s} {'(new)':>6s} "
                 f"{'repeats':>8s}   distinct structures per centre after m draws: "
                 + "  ".join(f"m={m}" for m in depths))
    for n in names:
        lab = labels[n]
        st = set(lab) - {None}
        cl = {rep_class[s] for s in st}
        new_st = [s for s in st if rep_class[s] not in known]
        disc = discovery(lab, centres, depths)
        lines.append(f"  {n:24s} {sum(x is not None for x in lab):6d} {len(st):11d} {len(new_st):6d} {len(cl):8d} "
                     f"{len(cl - known):6d} {repeats(lab, centres):8.2f}   "
                     + "  ".join(f"{disc[m][0]:.2f}" for m in depths)
                     + f"   (centres: {', '.join(str(disc[m][1]) for m in depths)})")
    base = names[0]
    rng = np.random.default_rng(0)
    lines.append(f"  paired swap test against {base} ({len(centres)} draws, {swaps} swaps)")
    for n in names[1:]:
        out = []
        for what, f in (("classes", lambda s: rep_class[s]), ("structures", lambda s: s)):
            lx = [None if s is None else f(s) for s in labels[n]]
            ly = [None if s is None else f(s) for s in labels[base]]
            obs, p, only_x, only_y = swap_test(lx, ly, swaps, rng)
            out.append(f"{what} {obs:+d} (p {p:.3f}), only {n} {only_x} / only {base} {only_y}")
        lines.append(f"    {n} - {base}: " + ";  ".join(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=<sample.py --out directory>; the first is the baseline")
    p.add_argument("--connected", nargs="*", default=[], help="name=<eval_connected_uncond.py --out-dir> per run")
    p.add_argument("--barrier", type=float, default=None, help="also count only saddles at most this high (eV)")
    p.add_argument("--traj", default=str(HERE / "al_triplets.traj"))
    p.add_argument("--swaps", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    geo = Geometry(a.traj)
    runs = pairs(a.runs)
    names = list(runs)
    ends = {n: read(d / "endpoints.traj", ":") for n, d in runs.items()}
    n_draws = min(len(v) for v in ends.values())
    ends = {n: v[:n_draws] for n, v in ends.items()}
    centres = [e.info.get("centre") for e in ends[names[0]]]
    for n in names:
        if [e.info.get("centre") for e in ends[n]] != centres:
            raise SystemExit(f"{n} has other centre atoms than {names[0]}: not the same draws (sample.py --seed)")
    lines = [f"Trajectory bias on Al(100) + adatom: {len(names)} runs, the same {n_draws} ball draws "
             f"({len(set(centres))} centre atoms, median {int(np.median(list(Counter(centres).values())))} draws each)",
             ""]
    lens = {n: len(read(runs[n] / 'endpoints.traj', ':')) for n in names}
    if len(set(lens.values())) > 1:
        lines += [f"(runs of {', '.join(f'{n} {k}' for n, k in lens.items())} draws: compared on the first {n_draws})",
                  ""]

    # ------------------------------------------------------------------ endpoints
    pos = {n: [e.positions[geo.mobile] for e in ends[n]] for n in names}
    data = {n: dataset_labels(geo, pos[n]) for n in names}
    keep = {n: [k for k, lab in enumerate(data[n]) if lab != -1] for n in names}      # fell back: found nothing
    flat = [pos[n][k] for n in names for k in keep[n]]
    s_label, reps = structures(geo, flat)
    rep_class = classes(geo, reps)
    known = in_dataset(geo, reps, rep_class)
    labels, it = {}, iter(s_label)
    for n in names:
        lab = [None] * n_draws
        for k in keep[n]:
            lab[k] = next(it)
        labels[n] = lab
    lines += ["ENDPOINTS (no saddle search)",
              f"  pooled: {len(flat)} endpoints off the minimum, {len(reps)} distinct structures, {len(set(rep_class))} "
              f"classes ({len(known)} hold a dataset saddle)",
              f"  {'run':24s} {'dataset':>8s} {'minimum':>8s} {'elsewhere':>10s} {'dataset saddles':>16s} "
              f"{'endpoint fmax median / p90 (eV/A)':>36s}"]
    for n in names:
        d = data[n]
        hit = [x for x in d if x is not None and x >= 0]
        f = [e.info["endpoint_fmax"] for e in ends[n] if "endpoint_fmax" in e.info]
        fs = f"{np.median(f):.3f} / {np.percentile(f, 90):.3f}" if len(f) == n_draws else "-"
        lines.append(f"  {n:24s} {len(hit) / n_draws:8.1%} {d.count(-1) / n_draws:8.1%} "
                     f"{d.count(None) / n_draws:10.1%} {len(set(hit)):16d} {fs:>36s}")
    lines.append("")
    compare(lines, names, labels, rep_class, known, centres, a.swaps)
    lines.append("")

    biased = [n for n in names if all(k in ends[n][0].info for k in BIAS_KEYS)]
    if biased:
        lines.append(f"  {'what the bias did':24s} {'pushed':>7s} {'turn (deg)':>11s} {'push/move med / p90':>20s} "
                     f"{'capped steps':>13s} {'endpoint to nearest hill (deg) med / p10':>42s}")
        for n in biased:
            st = {k: np.array([e.info[k] for e in ends[n]], float) for k in BIAS_KEYS}
            pushed = st["traj_bias_steps"] > 0
            pr = st["traj_bias_max_ratio"][pushed]
            near = st["traj_bias_nearest_end"]
            near = near[~np.isnan(near)]
            lines.append(f"  {n:24s} {pushed.mean():7.1%} "
                         f"{np.median(st['traj_bias_turn'][pushed]) if pushed.any() else 0:11.1f} "
                         f"{(f'{np.median(pr):.2f} / {np.percentile(pr, 90):.2f}') if pushed.any() else '-':>20s} "
                         f"{st['traj_bias_capped'].sum() / max(st['traj_bias_steps'].sum(), 1):13.1%} "
                         f"{(f'{np.median(near):.0f} / {np.percentile(near, 10):.0f}') if len(near) else '-':>42s}")
        lines.append("")

    # ------------------------------------------------------------------ Sella-verified saddles
    if a.connected:
        conn = pairs(a.connected)
        cnames = [n for n in names if n in conn] + [n for n in conn if n not in names]
        missing = [n for n in cnames if n not in runs]
        if missing:
            raise SystemExit(f"--connected runs {missing} have no sample.py run of the same name")
        rows = {n: read_rows(conn[n]) for n in cnames}
        evals = sorted(set.intersection(*(set(v) for v in rows.values())))
        evals = [j for j in evals if j < n_draws]
        cc = [centres[j] for j in evals]
        found = {n: [] for n in cnames}
        flat, owner = [], []
        for n in cnames:
            for k, j in enumerate(evals):
                r = rows[n][j]
                if r.get("verdict") in FOUND and (a.barrier is None or r["barrier"] <= a.barrier):
                    flat.append(np.array(r["refined_positions"])[geo.mobile])
                    owner.append((n, k))
        s_label, reps = structures(geo, flat)
        rep_class = classes(geo, reps)
        known = in_dataset(geo, reps, rep_class)
        labels = {n: [None] * len(evals) for n in cnames}
        for (n, k), s in zip(owner, s_label):
            labels[n][k] = s
        caps = sorted({rows[n][j].get("max_barrier", 1.0) for n in cnames for j in evals})
        lines += [f"SADDLES (eval_connected_uncond.py on the {len(evals)} draws checked in every run; barrier limit "
                  f"{', '.join(f'{c:g}' for c in caps)} eV"
                  + (f", counted at most {a.barrier:g} eV" if a.barrier is not None else "") + ")",
                  f"  pooled: {len(flat)} saddles found, {len(reps)} distinct structures, {len(set(rep_class))} classes "
                  f"({len(known)} hold a dataset saddle)",
                  f"  {'run':24s} " + "".join(f"{v:>14s}" for v in ("success", "near success", "stayed", "failure",
                                                                    "error")) + f"{'barrier median (eV)':>21s}"]
        for n in cnames:
            c = Counter(rows[n][j].get("verdict") for j in evals)
            b = [rows[n][j]["barrier"] for j in evals if rows[n][j].get("verdict") in FOUND]
            lines.append(f"  {n:24s} " + "".join(f"{c.get(v, 0) / len(evals):14.1%}" for v in
                                                 ("success", "near success", "stayed at the minimum", "failure",
                                                  "error")) + f"{np.median(b) if b else float('nan'):21.2f}")
        lines.append("")
        compare(lines, cnames, labels, rep_class, known, cc, a.swaps)
        lines.append("")

    text = "\n".join(lines)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
