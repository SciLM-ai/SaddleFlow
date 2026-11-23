"""
Inputs for eval_connected_uncond.py from a sample.py run: the Al(100) + adatom minimum and the run's endpoints, so the
connected-saddle checks run on exactly the draws sample.py made (the same draws for every model; no rollout).

    python examples/Al_adatom/connected_inputs.py --samples <sample.py --out dir> --model <release dir> --n 1000 \\
        --out <eval_connected_uncond.py --out-dir>
    python examples/MaterialsSaddles/eval_connected_uncond.py --model <release dir> \\
        --dataset examples/Al_adatom/al_triplets.traj --n_evals 1000 --hessian lowest --max-barrier 2 --out-dir <dir>

Writes to --out:
    minima.traj      the minimum every Al draw starts from (frame 0 of al_triplets.traj), with its FixAtoms, task oc20
    endpoints.json   the first --n endpoints: minimum 0, eval = draw index, positions
    model_mode.txt   stock or conv_layer_separation (the release's config.json), with the sampling settings
The evaluator reuses these files when they exist, so every run needs its own directory; this script refuses one that
already has inputs or results.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ase.io import read, write

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", required=True, help="sample.py --out directory (endpoints.traj)")
    p.add_argument("--model", required=True, help="the release directory sample.py ran (config.json)")
    p.add_argument("--n", type=int, default=0, help="first n endpoints (0 = all)")
    p.add_argument("--traj", default=str(HERE / "al_triplets.traj"))
    p.add_argument("--out", required=True)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("minima.traj", "endpoints.json", "results.jsonl"):
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists: use a new --out")

    minimum = read(a.traj, 0)
    minimum.info = dict(task_name=minimum.info.get("task_name", "oc20"), charge=0, spin=0)
    ends = read(Path(a.samples) / "endpoints.traj", ":")
    ends = ends[: a.n] if a.n else ends
    if any(len(e) != len(minimum) or not np.array_equal(e.numbers, minimum.numbers) for e in ends):
        raise SystemExit("endpoints and minimum differ in atoms")

    config = json.loads((Path(a.model) / "config.json").read_text())
    mode = "conv_layer_separation" if config.get("conv_layer_separation") else "stock"
    soft = config.get("soft_condition")
    modes = {e.info.get("mode") for e in ends}
    note = (f"{mode}  (sample.py {', '.join(sorted(map(str, modes)))} endpoints 0-{len(ends) - 1} from {a.samples}; "
            f"soft-mode condition: {'trained, k %s, r %s A' % (soft.get('k'), soft.get('radius')) if soft else 'none'})")

    write(out / "minima.traj", [minimum])
    (out / "endpoints.json").write_text(json.dumps(
        [dict(minimum=0, eval=j, positions=e.positions.tolist(), draw=e.info.get("draw", j), centre=e.info.get("centre"))
         for j, e in enumerate(ends)]))
    (out / "model_mode.txt").write_text(note + "\n")
    print(f"{len(ends)} endpoints, 1 minimum -> {out}\n  {note}")


if __name__ == "__main__":
    main()
