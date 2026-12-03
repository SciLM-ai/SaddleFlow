"""
Run a SaddleFlow model from the Al(100) + adatom minimum and save the endpoints for score.py. The model is a released one
(SciLM/SaddleFlow, --revision fm2) or train.py's <run>/release. The noised (and, for FM2, flagged) atoms are:
  movers  for every saddle in al_triplets.traj, its own moving atoms (more than --thresh from the minimum, plus the
          most-moving one), --n draws each: does the model reach that saddle when told which atoms react?
  all     every mobile atom, --n draws
  ball    the mobile atoms within --radius of an atom of the top layer or the adatom (z within 2.5 A of the highest atom),
          a random one per draw, --n draws: an atom of interest and a cutoff, as a user would choose

    python examples/Al_adatom/sample.py --model examples/Al_adatom/runs/fm2_ft/release --mode movers --n 10 \\
        --out examples/Al_adatom/runs/fm2_ft/movers
    python examples/Al_adatom/sample.py --model SciLM/SaddleFlow --revision fm2 --mode ball --n 2000 \\
        --out examples/Al_adatom/runs/fm2/ball

A model trained with the soft-mode condition (train.py --soft-modes; its config has "soft_condition") gets, for every
draw, a random combination of the minimum's softest modes (saddleflow.flow.soft_modes.random_condition). For a model
with local modes (config radius), the modes are those within that radius of the draw's centre: in ball mode the atom
whose neighbourhood is noised and flagged, in all mode a random adatom or top-layer atom, in movers mode the saddle's
most-moving atom (movers mode is told the reacting atoms anyway). In ball and all mode no saddle is used.
--soft-condition off runs it with the zero condition instead; --soft-condition-k, --soft-condition-radius and
--soft-modes default to the model's training values.

--traj_bias turns on the trajectory bias (saddleflow.flow.traj_bias): metadynamics-style hills along the trajectories
of the draws already made, so that later draws are turned away from the hops earlier ones took. Draws are made in
batches of --batch-size in order, and every draw sees the hills of all earlier batches (one set of hills for the Al
minimum, shared by every centre and draw). The other --traj_bias_* options set its parameters and are ignored without
--traj_bias; left unset they take the defaults of saddleflow.flow.traj_bias. --traj_bias_symmetric also drops a copy
of every hill under each in-plane symmetry operation about the adatom that maps the minimum onto itself, so a hop also
blocks its copies at the other orientations. The hills are saved to <out>/hills.npz (--traj_bias_hills continues from
such a file, with its settings).

    python examples/Al_adatom/sample.py --model <release> --mode ball --n 2000 --traj_bias --traj_bias_width 20 \\
        --out examples/Al_adatom/runs/fm2_ft/ball_traj_bias

--endpoint-fmax also records each endpoint's largest force on a mobile atom (UMA-S-1.2, task oc20; eV/A) in
`endpoint_fmax`, a cheap check that the bias does not leave endpoints further from a saddle.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write

from saddleflow import SaddleFlow

HERE = Path(__file__).resolve().parent
SYMMETRY_TOL = 0.05     # A: an atom maps onto a site of the minimum this closely under a symmetry operation


def symmetries(traj):
    """The in-plane operations about the adatom that map the minimum onto itself (sella_check.Geometry), as the
    (perm, rot) pairs saddleflow.flow.traj_bias takes: mobile atom i goes to mobile atom perm[i]."""
    sys.path.insert(0, str(HERE))
    from sella_check import Geometry
    geo = Geometry(traj)
    pos = geo.minimum.positions
    mobile = np.flatnonzero(geo.mobile)
    ops = []
    for name, M in geo.ops.items():
        if name == "identity":
            continue
        moved = geo.apply(pos[mobile], M)
        d = np.linalg.norm(geo.mic(moved[:, None, :] - pos[mobile][None, :, :]), axis=-1)
        j = d.argmin(1)
        if d[np.arange(len(mobile)), j].max() > SYMMETRY_TOL or len(set(j.tolist())) != len(j):
            raise SystemExit(f"{name} does not map the mobile atoms onto each other")
        perm = np.arange(len(pos))
        perm[mobile] = mobile[j]
        rot = np.eye(3)
        rot[:2, :2] = M
        ops.append((perm, rot))
    return ops


def endpoint_fmax(ends, mobile):
    """Largest force (eV/A) on a mobile atom at each endpoint, UMA-S-1.2 with task oc20."""
    import torch
    from saddleflow.classical_saddle_search.pes_backend import make_uma_calculator
    calc = make_uma_calculator("uma-s-1p2", "cuda" if torch.cuda.is_available() else "cpu", "oc20")[0]
    out = []
    for e in ends:
        at = e.copy()
        at.info = dict(task_name="oc20", charge=0, spin=0)
        at.calc = calc
        out.append(float(np.linalg.norm(at.get_forces(apply_constraint=False)[mobile], axis=1).max()))
    return out


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hub repo or a directory with config.json and model.safetensors")
    p.add_argument("--revision", default=None)
    p.add_argument("--mode", choices=["movers", "all", "ball"], required=True)
    p.add_argument("--n", type=int, default=10, help="draws (per saddle for --mode movers)")
    p.add_argument("--thresh", type=float, default=0.5, help="--mode movers: displacement threshold (A)")
    p.add_argument("--radius", type=float, default=4.0, help="--mode ball: radius (A)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--draws", default=None, metavar="START:STOP",
                   help="--mode ball: only draws START..STOP-1 of the --n-draw run, each with its centre and noise in "
                        "that run (split a long run into short jobs; with the bias, continue from the previous "
                        "piece's hills.npz and start at a multiple of --batch-size)")
    p.add_argument("--traj", default=str(here / "al_triplets.traj"))
    p.add_argument("--out", required=True)
    p.add_argument("--soft-condition", choices=["random", "off"], default="random",
                   help="a model with a soft-mode condition input: random soft-mode combinations, or the zero field")
    p.add_argument("--soft-modes", default=None, help="modes of the minimum (.npz); default: the model's training file")
    p.add_argument("--soft-condition-k", type=int, default=None, help="default: the model's training k")
    p.add_argument("--soft-condition-radius", type=float, default=None, help="default: the model's training radius")
    p.add_argument("--soft-condition-weighting", choices=["soft", "uniform"], default="soft",
                   help="random combinations weighted by 1/sqrt(eigenvalue), or equally")
    p.add_argument("--endpoint-fmax", action="store_true", help="record each endpoint's largest force (UMA-S-1.2)")
    t = p.add_argument_group("trajectory bias (saddleflow.flow.traj_bias; unset options take its defaults)")
    t.add_argument("--traj_bias", action="store_true", help="turn on the trajectory bias")
    t.add_argument("--traj_bias_on", choices=["prediction", "state"], default=None,
                   help="the point biased: the predicted endpoint (default) or the state")
    t.add_argument("--traj_bias_width", type=float, default=None, help="hill width (degrees; 20)")
    t.add_argument("--traj_bias_strength", type=float, default=None,
                   help="turn per biased step for a summed push of 1 (degrees; 10)")
    t.add_argument("--traj_bias_length", type=float, default=None,
                   help="the bias grows as 1 - exp(-r / length) away from the minimum (A; 1)")
    t.add_argument("--traj_bias_max_push", type=float, default=None,
                   help="largest move of the point, as a fraction of the model's own move (0.3)")
    t.add_argument("--traj_bias_tempering", type=float, default=None,
                   help="well-tempered hill heights exp(-V / tempering); 0 for full-height hills (1)")
    t.add_argument("--traj_bias_deposit", choices=["path", "endpoint"], default=None,
                   help="hills along each draw's biased points and endpoint (default), or the endpoint only")
    t.add_argument("--traj_bias_profile", choices=["cone", "gaussian"], default=None,
                   help="push strongest at a hill's centre (default), or the slope of a Gaussian hill")
    t.add_argument("--traj_bias_passes", type=int, nargs="+", default=None, help="flow passes biased (0-based; 0)")
    t.add_argument("--traj_bias_steps", type=int, nargs="+", default=None, help="Euler steps biased in them (all)")
    t.add_argument("--traj_bias_symmetric", action="store_true",
                   help="also drop copies of every hill under the symmetry operations about the adatom")
    t.add_argument("--traj_bias_points", default=None,
                   help="structures to avoid from the start (anything ase.io.read reads; e.g. known saddles)")
    t.add_argument("--traj_bias_hills", default=None, help="continue from a saved hills.npz (and its settings)")
    a = p.parse_args()
    if a.draws is not None:
        if a.mode != "ball":
            raise SystemExit("--draws is for --mode ball")
        start, stop = (int(v) for v in a.draws.split(":"))
        if not 0 <= start < stop <= a.n:
            raise SystemExit(f"--draws {a.draws} is not within 0:{a.n}")
        if a.traj_bias and start % a.batch_size:
            raise SystemExit("with --traj_bias, --draws must start at a multiple of --batch-size (as in the full run)")
    else:
        start, stop = 0, a.n

    frames = read(a.traj, ":")
    R, saddles = frames[0], frames[1::3]
    mobile = np.ones(len(R), bool); mobile[R.constraints[0].index] = False
    model = SaddleFlow.from_pretrained(a.model, revision=a.revision)
    soft_cfg = model.config.get("soft_condition")
    modes = None
    if soft_cfg and a.soft_condition == "random":
        from saddleflow.flow.soft_modes import SoftModeTable, random_condition
        modes = SoftModeTable.load(a.soft_modes or soft_cfg["modes"]).find(R.positions, R.numbers)
        if modes is None:
            raise SystemExit("the soft-mode file has no modes for this minimum")
        k = a.soft_condition_k or int(soft_cfg["k"])
        rad = a.soft_condition_radius or soft_cfg.get("radius")
        crng = np.random.default_rng([a.seed, 1])                # its own stream: the noise draws stay the same
    top = np.flatnonzero(mobile & (R.positions[:, 2] > R.positions[:, 2].max() - 2.5))

    def draw(centre):
        m = modes if rad is None else modes.local(int(centre), rad)
        return random_condition(m, min(k, len(m.eigenvalues)), crng, a.soft_condition_weighting)

    def condition(centres):                                  # one list of draw centres per structure; None: zero field
        if modes is None:
            return None
        return [np.stack([draw(c) for c in row]) for row in centres]
    if soft_cfg:
        print(f"soft-mode condition: {a.soft_condition}" + (
            f", k {k}, {'global' if rad is None else f'local r {rad} A'}, {a.soft_condition_weighting} weighting"
            if modes is not None else ""))

    bias = None
    if a.traj_bias:
        from saddleflow.flow.traj_bias import TrajBias
        ops = symmetries(a.traj) if a.traj_bias_symmetric else None
        names = ("on", "width", "strength", "length", "max_push", "tempering", "deposit", "profile", "passes", "steps")
        given = {k: getattr(a, f"traj_bias_{k}") for k in names}
        if a.traj_bias_hills:
            if any(v is not None for v in given.values()):
                raise SystemExit("--traj_bias_hills takes its settings from the file; drop the other --traj_bias_*")
            bias = TrajBias.load(a.traj_bias_hills, symmetries=ops, device=model.device)
        else:
            bias = TrajBias(**given, symmetries=ops, device=model.device)
        key = bias.register(R)
        if a.traj_bias_points:
            bias.deposit(key, read(a.traj_bias_points, ":"))
        print(f"traj_bias: {json.dumps(bias.config())}; {len(ops or [])} symmetry copies per hill; "
              f"{bias.hills(key)} hills at the start", flush=True)
    if a.mode == "movers":
        sets, most = [], []
        for S in saddles:
            d = np.linalg.norm(find_mic(S.positions - R.positions, R.cell, R.pbc)[0], axis=1) * mobile
            sets.append(sorted(set(np.flatnonzero(d > a.thresh).tolist()) | {int(d.argmax())}))
            most.append(int(d.argmax()))
        out = model.propose([R] * len(sets), n=a.n, seed=a.seed, task_name="oc20", batch_size=a.batch_size,
                            atoms_to_move=sets, condition=condition([[c] * a.n for c in most]), traj_bias=bias)
        ends = [(e, {"saddle": k, "draw": j}) for k, row in enumerate(out) for j, e in enumerate(row)]
    elif a.mode == "all":
        cond = condition([np.random.default_rng([a.seed, 2]).choice(top, a.n)])
        ends = [(e, {"draw": j}) for j, e in enumerate(model.propose(R, n=a.n, seed=a.seed, task_name="oc20",
                                                                       batch_size=a.batch_size,
                                                                       condition=cond[0] if cond else None,
                                                                       traj_bias=bias))]
    else:
        centres = np.random.default_rng(a.seed).choice(top, a.n)
        out = model.propose([R] * a.n, n=1, seed=a.seed, task_name="oc20", batch_size=a.batch_size,
                            atoms_to_move=[[int(c)] for c in centres], radius=a.radius,
                            condition=condition([[int(c)] for c in centres]), traj_bias=bias,
                            draws=range(start, stop))
        ends = [(out[j][0], {"centre": int(centres[j]), "draw": j}) for j in range(start, stop)]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for e, info in ends:
        e.info = {"mode": a.mode, **info, **{k: v for k, v in e.info.items() if k.startswith("traj_bias_")}}
    if a.endpoint_fmax:
        for (e, _), f in zip(ends, endpoint_fmax([e for e, _ in ends], mobile)):
            e.info["endpoint_fmax"] = f
        f = np.array([e.info["endpoint_fmax"] for e, _ in ends])
        print(f"endpoint largest force (eV/A): median {np.median(f):.3f}, p90 {np.percentile(f, 90):.3f}")
    write(Path(a.out) / "endpoints.traj", [e for e, _ in ends])
    print(f"{len(ends)} endpoints ({a.mode}) -> {a.out}/endpoints.traj")
    if bias is not None:
        bias.save(Path(a.out) / "hills.npz")
        (Path(a.out) / "traj_bias.json").write_text(json.dumps({**bias.config(), "symmetric": a.traj_bias_symmetric,
                                                                "points": a.traj_bias_points,
                                                                "continued_from": a.traj_bias_hills,
                                                                "draws": [start, stop]}, indent=1) + "\n")
        st = {k: np.array([e.info[k] for e, _ in ends], float) for k in
              ("traj_bias_steps", "traj_bias_turn", "traj_bias_max_ratio", "traj_bias_capped", "traj_bias_nearest_end")}
        pushed = st["traj_bias_steps"] > 0
        print(f"traj_bias: {pushed.sum()}/{len(ends)} draws pushed; per pushed draw: total turn median "
              f"{np.median(st['traj_bias_turn'][pushed]) if pushed.any() else 0:.1f} deg, largest push / model move "
              f"median {np.median(st['traj_bias_max_ratio'][pushed]) if pushed.any() else 0:.2f}, capped steps "
              f"{st['traj_bias_capped'].sum():.0f}; endpoint to the nearest earlier hill: median "
              f"{np.nanmedian(st['traj_bias_nearest_end']):.0f} deg; {bias.hills(key)} hills -> {a.out}/hills.npz")


if __name__ == "__main__":
    main()
