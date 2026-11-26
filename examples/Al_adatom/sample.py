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
"""

import argparse
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read, write

from saddleflow import SaddleFlow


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
    p.add_argument("--traj", default=str(here / "al_triplets.traj"))
    p.add_argument("--out", required=True)
    p.add_argument("--soft-condition", choices=["random", "off"], default="random",
                   help="a model with a soft-mode condition input: random soft-mode combinations, or the zero field")
    p.add_argument("--soft-modes", default=None, help="modes of the minimum (.npz); default: the model's training file")
    p.add_argument("--soft-condition-k", type=int, default=None, help="default: the model's training k")
    p.add_argument("--soft-condition-radius", type=float, default=None, help="default: the model's training radius")
    p.add_argument("--soft-condition-weighting", choices=["soft", "uniform"], default="soft",
                   help="random combinations weighted by 1/sqrt(eigenvalue), or equally")
    a = p.parse_args()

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

    if a.mode == "movers":
        sets, most = [], []
        for S in saddles:
            d = np.linalg.norm(find_mic(S.positions - R.positions, R.cell, R.pbc)[0], axis=1) * mobile
            sets.append(sorted(set(np.flatnonzero(d > a.thresh).tolist()) | {int(d.argmax())}))
            most.append(int(d.argmax()))
        out = model.propose([R] * len(sets), n=a.n, seed=a.seed, task_name="oc20", batch_size=a.batch_size,
                            atoms_to_move=sets, condition=condition([[c] * a.n for c in most]))
        ends = [(e, {"saddle": k, "draw": j}) for k, row in enumerate(out) for j, e in enumerate(row)]
    elif a.mode == "all":
        cond = condition([np.random.default_rng([a.seed, 2]).choice(top, a.n)])
        ends = [(e, {"draw": j}) for j, e in enumerate(model.propose(R, n=a.n, seed=a.seed, task_name="oc20",
                                                                       batch_size=a.batch_size,
                                                                       condition=cond[0] if cond else None))]
    else:
        centres = np.random.default_rng(a.seed).choice(top, a.n)
        out = model.propose([R] * a.n, n=1, seed=a.seed, task_name="oc20", batch_size=a.batch_size,
                            atoms_to_move=[[int(c)] for c in centres], radius=a.radius,
                            condition=condition([[int(c)] for c in centres]))
        ends = [(row[0], {"centre": int(c), "draw": j}) for j, (row, c) in enumerate(zip(out, centres))]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for e, info in ends:
        e.info = {"mode": a.mode, **info}
    write(Path(a.out) / "endpoints.traj", [e for e, _ in ends])
    print(f"{len(ends)} endpoints ({a.mode}) -> {a.out}/endpoints.traj")


if __name__ == "__main__":
    main()
