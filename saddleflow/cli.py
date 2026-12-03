"""Command line: `saddleflow propose` and `saddleflow search`.

    saddleflow propose reactant.traj -o proposals.traj --n 8 --seed 0
    saddleflow search  reactant.traj -o saddles.traj   --n 8 --seed 0 --task omat
    saddleflow propose reactant.traj -o proposals.traj --n 256 --seed 0 --traj_bias --save-hills hills.npz

`propose` writes the flow endpoints; `search` also converges them with Sella on UMA-S-1.2 (fairchem's
calculator, gated access to facebook/UMA) and keeps the distinct first-order saddles. `--traj_bias` turns later
draws away from the flow paths of earlier batches of draws (saddleflow.flow.traj_bias); the first batch of
`--batch-size` draws is never biased.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from ase.io import read, write

BIAS_SETTINGS = ("on", "width", "strength", "length", "max_push", "tempering", "deposit", "profile", "passes", "steps")


def _add_traj_bias_args(s):
    t = s.add_argument_group("trajectory bias (saddleflow.flow.traj_bias; unset options take its defaults)")
    t.add_argument("--traj_bias", action="store_true", help="turn on the trajectory bias")
    t.add_argument("--traj_bias_on", choices=["prediction", "state"], default=None,
                   help="the point biased: the predicted endpoint (default) or the state")
    t.add_argument("--traj_bias_width", type=float, default=None, help="hill width (degrees; 20)")
    t.add_argument("--traj_bias_strength", type=float, default=None,
                   help="turn per biased step for a summed push of 1 (degrees; 10)")
    t.add_argument("--traj_bias_length", type=float, default=None,
                   help="the bias grows as 1 - exp(-r / length) away from the input structure (A; 1)")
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
    t.add_argument("--traj_bias_points", default=None,
                   help="structures to avoid from the start (anything ase.io.read reads; e.g. known saddles); "
                        "deposited on every input structure with the same number of atoms")
    t.add_argument("--traj_bias_hills", default=None, help="continue from a saved hills.npz (and its settings)")
    t.add_argument("--save-hills", default=None, help="write the hills to this .npz after the run")


def _build_traj_bias(a, model, frames):
    """The TrajBias the arguments ask for (None without --traj_bias), with --traj_bias_points deposited."""
    if not a.traj_bias:
        given = [f"--traj_bias_{k}" for k in BIAS_SETTINGS + ("points", "hills") if getattr(a, f"traj_bias_{k}")
                 is not None] + (["--save-hills"] if a.save_hills else [])
        if given:
            raise SystemExit(f"{' '.join(given)} need --traj_bias")
        return None
    from .flow.traj_bias import TrajBias
    given = {k: getattr(a, f"traj_bias_{k}") for k in BIAS_SETTINGS}
    if a.traj_bias_hills:
        if any(v is not None for v in given.values()):
            raise SystemExit("--traj_bias_hills takes its settings from the file; drop the other --traj_bias_*")
        bias = TrajBias.load(a.traj_bias_hills, device=model.device)
    else:
        bias = TrajBias(**given, device=model.device)
    keys = [bias.register(f) for f in frames]
    if a.traj_bias_points:
        points = read(a.traj_bias_points, ":")
        for f, k in zip(frames, keys):
            if any(len(p) != len(f) for p in points):
                raise SystemExit(f"--traj_bias_points has structures whose atom count differs from an input "
                                 f"structure's ({len(f)} atoms)")
            bias.deposit(k, points)
    if a.n <= a.batch_size:
        print(f"warning: --n {a.n} <= --batch-size {a.batch_size}: every draw is in the first batch, which the "
              f"trajectory bias never pushes (pass --traj_bias_hills, or more draws than --batch-size)", flush=True)
    print(f"traj_bias: {json.dumps(bias.config())}; hills at the start: {[bias.hills(k) for k in keys]}", flush=True)
    return bias


def _report_traj_bias(props):
    st = {k: np.array([p.info[k] for p in props], float) for k in
          ("traj_bias_steps", "traj_bias_turn", "traj_bias_max_ratio", "traj_bias_capped")}
    pushed = st["traj_bias_steps"] > 0
    if not pushed.any():
        print(f"traj_bias: 0/{len(props)} draws pushed")
        return
    print(f"traj_bias: {pushed.sum()}/{len(props)} draws pushed; per pushed draw: total turn median "
          f"{np.median(st['traj_bias_turn'][pushed]):.1f} deg, largest push / model move median "
          f"{np.median(st['traj_bias_max_ratio'][pushed]):.2f}; capped steps {st['traj_bias_capped'].sum():.0f}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="saddleflow", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("propose", "search"):
        s = sub.add_parser(name)
        s.add_argument("input", help="ASE-readable structure file (every frame is used)")
        s.add_argument("-o", "--output", required=True)
        s.add_argument("--n", type=int, default=8, help="noise draws per structure")
        s.add_argument("--seed", type=int, default=None)
        s.add_argument("--sigma", type=float, default=None, help="start noise (A), at most the training 0.3")
        s.add_argument("--task", default=None, help="omat (bulk), oc20 or oc22 (surfaces); default omat")
        s.add_argument("--model", default="SciLM/SaddleFlow", help="Hub repository or local directory")
        s.add_argument("--revision", default=None, help="Hub revision (branch, tag or commit) of --model")
        s.add_argument("--device", default=None)
        s.add_argument("--batch-size", type=int, default=16, help="systems per network call; with --traj_bias, "
                       "draws of one batch do not see each other's hills")
        if name == "search":
            s.add_argument("--uma", default="uma-s-1p2", help="UMA model for the Sella refinement")
            s.add_argument("--fmax", type=float, default=0.01)
            s.add_argument("--steps", type=int, default=300)
        _add_traj_bias_args(s)
    a = p.parse_args(argv)

    from .pretrained import SaddleFlow
    model = SaddleFlow.from_pretrained(a.model, revision=a.revision, device=a.device)
    frames = read(a.input, index=":")
    bias = _build_traj_bias(a, model, frames)
    out = []
    if a.cmd == "propose":
        for props in model.propose(frames, n=a.n, seed=a.seed, sigma=a.sigma, task_name=a.task,
                                   batch_size=a.batch_size, traj_bias=bias):
            out.extend(props)
        if bias is not None:
            _report_traj_bias(out)
    else:
        from fairchem.core import FAIRChemCalculator
        from fairchem.core.calculate.pretrained_mlip import get_predict_unit

        from .search import find_saddles
        unit = get_predict_unit(a.uma, device=model.device.type)          # fairchem takes "cuda" or "cpu"
        for frame in frames:
            task = a.task or frame.info.get("task_name") or "omat"
            calc = FAIRChemCalculator(unit, task_name=task)
            out.extend(find_saddles(frame, calc, n=a.n, model=model, seed=a.seed, fmax=a.fmax, steps=a.steps,
                                    sigma=a.sigma, task_name=task, batch_size=a.batch_size, traj_bias=bias))
    write(a.output, out)
    print(f"wrote {len(out)} structures to {a.output}")
    if bias is not None and a.save_hills:
        bias.save(a.save_hills)
        print(f"hills -> {a.save_hills}")


if __name__ == "__main__":
    main()
