"""Does an unconditional SaddleFlow model reach connected first-order saddles from a dataset's minima?

    python examples/MaterialsSaddles/eval_connected_uncond.py --model fm1 --dataset <test dir> --n_minima 30 --n_evals 5

--model is fm1, fm2 or a release directory (config.json, model.safetensors). --dataset is a directory of .aselmdb shards
or a .traj of [R, S, P] triplets. Minima are the dataset's unique endpoints, picked at random with the seed.

Each minimum gets --n_evals noised starts, rolled out with the model's defaults (5 passes x 4 steps, 0.3 A noise). FM2's
flag marks every mobile atom. Then, for each SaddleFlow endpoint, on UMA-S-1.2:

    1. Hessian at the endpoint: its index k is the number of eigenvalues below -0.01 eV/A^2.
    2. Sella refines the endpoint at order k (order 1 for k = 0) to the refined point. --eta is the finite-difference
       step of Sella's Hessian-vector products: 5e-3 A, not Sella's 1e-4, which amplifies the noise of GPU forces.
    3. Hessian at the refined point: its index, the distance from the endpoint, and the barrier from the minimum.
    4. If the refined point has index 1 and a barrier of at most --max-barrier (1 eV): nudge it both ways along the
       negative mode and relax with FIRE. It is connected if at least one side comes within 0.2 A of the dataset minimum.

--hessian picks how steps 1 and 3 get the curvature:
    dense   (default) the full central-difference Hessian over the free coordinates: 2 force calls per coordinate, all
            eigenvalues. Exact index; fine for oc22-sized cells, slow for large slabs (771 free coordinates: ~1,500
            calls per Hessian).
    lowest  the --n-modes (3) lowest eigenpairs by LOBPCG on central-difference Hessian-vector products
            (saddleflow.classical_saddle_search.verify.lowest_modes_block, as in examples/Al_adatom/sella_check.py),
            translations projected out when no atom is fixed: ~150-250 calls. The index is exact up to n_modes - 1;
            when all n_modes eigenvalues are negative it is recorded as n_modes ("at least"), and Sella runs at that
            order. Success and near success only need indices 0 and 1, so the verdicts are unaffected.

Success: index 1 at the endpoint, connected first-order saddle within 0.2 A, barrier at most --max-barrier. Near
success: the same from index 0. Stayed at the minimum: the endpoint is within 0.2 A of the minimum. Anything else is a failure. Distance is
the largest per-atom move, rigid shift removed for cells with no fixed atoms.

Writes to <out-dir>:
    report.txt      the summary
    results.csv     one row per endpoint: the scalars (pandas.read_csv)
    results.json    the same rows with positions, forces, eigenvalues and each relaxation (one endpoint per line)
    minima.traj, endpoints.json, results.jsonl      what a rerun reuses
    model_mode.txt  the mode the model ran in: stock, or conv_layer_separation (config.json, checked at load)

minima.traj and endpoints.json may also be written beforehand (examples/Al_adatom/connected_inputs.py does, for the
Al(100) + adatom minimum and sample.py's endpoints): the checks then run on those endpoints with no rollout.

A model trained with the soft-mode condition (its config has soft_condition; saddleflow.flow.soft_modes) gets, with
--soft-condition random (its default), one condition per draw: the Hessian of each minimum on UMA-S-1.2 (3 x mobile
atoms + 1 force calls, before the rollout), then for every draw a centre atom (--soft-centre: a random atom of the
dataset's working ion, e.g. the Li of mp20bat, else a random mobile atom) and a random soft-weighted combination of the
k softest modes around it (local modes within the model's radius, or global ones). No saddle is used. --soft-condition
off runs the same model with the zero field. soft_condition.json records the settings and every draw's centre.
"""
import argparse
import csv
import glob
import json
import multiprocessing
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.geometry import find_mic
from ase.io import read, write
from ase.optimize import FIRE

from saddleflow.classical_saddle_search import MinimumModeEstimator, PESBackend, run_sella
from saddleflow.classical_saddle_search.pes_backend import make_merged_uma_evaluator, make_uma_calculator
from saddleflow.classical_saddle_search.verify import lowest_modes_block
from saddleflow.data import MaterialsSaddlesDataset, TrajTripletDataset
from saddleflow.flow.soft_modes import random_condition, soft_modes_batched

REVISIONS = {"fm1": "main", "fm2": "fm2"}
UMA = "uma-s-1p2"

DUPLICATE = 0.05        # A: two minima closer than this are the same minimum
NEGATIVE = -0.01        # eV/A^2: eigenvalues below this count toward the index
SELLA_FMAX = 0.01       # eV/A
SELLA_STEPS = 300
NEAR = 0.2              # A: a saddle this close to the endpoint counts as reached
RETURNED = 0.2          # A: a relaxation this close to the minimum has returned to it
RELAX_FMAX = 0.005      # eV/A
RELAX_STEPS = 1000
MAX_BARRIER = 1.0       # eV: saddles above this do not count (--max-barrier)
STAYED = 0.2            # A: an endpoint this close to the minimum never left it

CALCULATORS = {}        # one UMA calculator per task, per worker

CSV_COLUMNS = ["minimum", "eval", "formula", "n_atoms", "task",
               "endpoint_index", "endpoint_fmax", "endpoint_to_minimum",
               "status", "sella_calls", "refined_index", "refined_fmax", "distance", "barrier", "connected",
               "outcome", "verdict", "error", "hessian", "endpoint_mode_calls", "refined_mode_calls"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="fm1, fm2 or a release directory")
    p.add_argument("--dataset", required=True, help="directory of .aselmdb shards, or a .traj of triplets")
    p.add_argument("--n_minima", type=int, default=0, help="minima to evaluate, picked with the seed (0 = all)")
    p.add_argument("--n_evals", type=int, default=1, help="SaddleFlow rollouts per minimum")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eta", type=float, default=5e-3, help="finite-difference step (A) inside Sella")
    p.add_argument("--workers", type=int, default=8, help="processes running Hessians, Sella and relaxations")
    p.add_argument("--hessian", choices=["dense", "lowest"], default="dense",
                   help="curvature at the endpoint and the refined point: the full Hessian, or the lowest --n-modes")
    p.add_argument("--n-modes", type=int, default=3, help="--hessian lowest: eigenpairs computed")
    p.add_argument("--max-barrier", type=float, default=MAX_BARRIER, help="eV: saddles above this do not count")
    p.add_argument("--soft-condition", choices=["random", "off"], default=None,
                   help="a model with a soft-mode condition input: random soft-mode combinations (the default for such "
                        "a model), or the zero field")
    p.add_argument("--soft-centre", choices=["working_ion", "random"], default="working_ion",
                   help="centre of each draw's local modes: a random atom of the working ion (when the dataset names "
                        "one), or a random mobile atom")
    p.add_argument("--soft-condition-k", type=int, default=None, help="default: the model's training k")
    p.add_argument("--soft-condition-radius", type=float, default=None, help="default: the model's training radius")
    p.add_argument("--soft-condition-weighting", choices=["soft", "uniform"], default="soft")
    p.add_argument("--out-dir", help="default eval_connected/<model>_<dataset>_<n_minima>x<n_evals>_seed<seed>_eta<eta>"
                                     "[_lowest<n>][_barrier<eV>]")
    return p.parse_args()


# ---------------------------------------------------------------- minima
def read_dataset(path):
    if Path(path).is_dir():
        return MaterialsSaddlesDataset(sorted(glob.glob(f"{path}/*.aselmdb")))
    return TrajTripletDataset([path])


def record_to_atoms(record):
    atoms = Atoms(numbers=record["Z"].numpy(), positions=record["start_pos"].double().numpy(),
                  cell=record["cell"].double().numpy(), pbc=True)
    fixed = record["fixed"].numpy().astype(bool)
    if fixed.any():
        atoms.set_constraint(FixAtoms(mask=fixed))
    atoms.info.update(task_name=record["task_name"], charge=int(record["charge"]), spin=int(record["spin"]))
    meta = record.get("metadata") or {}
    ion = ((meta.get("reactant_info") or {}).get("orig_info") or {}).get("working_ion")
    if ion:                                   # mp20bat: the ion whose hops the dataset holds (--soft-centre)
        atoms.info["working_ion"] = str(ion)
    return atoms


def same_structure(a, b):
    if not np.array_equal(a.numbers, b.numbers):
        return False
    return find_mic(a.positions - b.positions, a.cell, a.pbc)[1].max() < DUPLICATE


def pick_minima(dataset, n_minima, seed):
    """Unique minima in a seeded random order, reading only as many records as it takes."""
    seen = defaultdict(list)
    minima = []
    for i in np.random.default_rng(seed).permutation(len(dataset)):
        atoms = record_to_atoms(dataset[int(i)])
        key = (atoms.get_chemical_formula(), tuple(np.round(atoms.cell.cellpar(), 3)))
        if any(same_structure(atoms, other) for other in seen[key]):
            continue
        seen[key].append(atoms)
        minima.append(atoms)
        if len(minima) == n_minima:
            break
    return minima


# ---------------------------------------------------------------- SaddleFlow
def load_model(name):
    """fm1, fm2 or a release directory, in the mode its config asks for (stock or conv_layer_separation)."""
    from saddleflow import SaddleFlow

    if name in REVISIONS:
        model = SaddleFlow.from_pretrained(revision=REVISIONS[name])
    else:
        model = SaddleFlow.from_pretrained(name)
    print(f"[model] {name}: mode {model.mode}", flush=True)
    return model


def roll_out(args, minima):
    """({"minimum", "eval", "positions"} for every rollout, the model's mode)."""
    import torch

    model = load_model(args.model)
    mode = model.mode
    condition = soft_conditions(args, model, minima)
    proposals = model.propose(minima, n=args.n_evals, seed=args.seed, condition=condition)
    del model
    torch.cuda.empty_cache()

    return [dict(minimum=i, eval=j, positions=atoms.positions.tolist())
            for i, draws in enumerate(proposals) for j, atoms in enumerate(draws)], mode


def soft_conditions(args, model, minima):
    """One soft-mode condition per draw, (n_evals, N, 3) per minimum, or None (no condition input, or it is off)."""
    cfg = model.config.get("soft_condition")
    choice = args.soft_condition or ("random" if cfg else None)
    if choice is not None and not cfg:
        raise SystemExit(f"--soft-condition {choice}: {args.model} has no soft-mode condition input")
    if choice is None:
        return None
    out = Path(args.out_dir_resolved)
    k = int(args.soft_condition_k or cfg["k"])
    radius = args.soft_condition_radius if args.soft_condition_radius is not None else cfg.get("radius")
    record = dict(choice=choice, k=k, radius=radius, centre=args.soft_centre, weighting=args.soft_condition_weighting,
                  draws=[])
    if choice == "off":
        (out / "soft_condition.json").write_text(json.dumps(record, indent=1))
        return None
    evaluate = {}
    conditions = []
    for i, atoms in enumerate(minima):
        task = atoms.info.get("task_name", "omat")
        if task not in evaluate:
            evaluate[task] = make_merged_uma_evaluator(UMA, "cuda", task)
        modes = soft_modes_batched(atoms, evaluate[task], batch_size=8)
        rng = np.random.default_rng([args.seed, i])
        ion = atoms.info.get("working_ion")
        pool = np.flatnonzero(modes.mobile)
        if args.soft_centre == "working_ion" and ion:
            ions = pool[np.array(atoms.get_chemical_symbols())[pool] == ion]
            pool = ions if len(ions) else pool
        fields = []
        for j in range(args.n_evals):
            centre = int(rng.choice(pool))
            m = modes if radius is None else modes.local(centre, float(radius))
            fields.append(random_condition(m, min(k, len(m.eigenvalues)), rng, weighting=args.soft_condition_weighting))
            record["draws"].append(dict(minimum=i, eval=j, centre=centre))
        conditions.append(np.stack(fields))
    del evaluate
    (out / "soft_condition.json").write_text(json.dumps(record, indent=1))
    print(f"[soft] {choice} conditions: k {k}, {'global' if radius is None else f'local r {radius} A'}, centre "
          f"{args.soft_centre}, {len(minima)} minima x {args.n_evals} draws", flush=True)
    return conditions


# ---------------------------------------------------------------- checks on one endpoint
def use_one_gpu():
    """Spread the workers over the visible GPUs (before CUDA starts in this process)."""
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    worker = multiprocessing.current_process()._identity[0]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[worker % len(gpus)]


def calculator(task):
    if task not in CALCULATORS:
        CALCULATORS[task] = make_uma_calculator(UMA, "cuda", task)[0]
    return CALCULATORS[task]


def distance(a, b):
    """Largest per-atom distance between two structures, rigid shift removed when no atom is fixed."""
    d = find_mic(a.positions - b.positions, a.cell, a.pbc)[0]
    if not a.constraints:
        d = d - d.mean(0)
    return float(np.linalg.norm(d, axis=1).max())


def hessian_index(pes, x, hessian="dense", n_modes=3):
    """(index, eigenvalues, eigenvectors, force calls) over the free coordinates, lowest eigenvalue first.

    dense: the full Hessian, every eigenpair. lowest: the n_modes lowest by LOBPCG; an index of n_modes means at
    least n_modes."""
    before = pes.force_calls
    if hessian == "dense":
        estimator = MinimumModeEstimator(backend="dense")
        values, vectors, _ = estimator.lowest_modes(pes, x, n_modes=pes.dofs.dimension)
    elif hessian == "lowest":
        values, vectors, _ = lowest_modes_block(pes, x, k=min(n_modes, pes.dofs.dimension - 1))
    else:
        raise ValueError(f"unknown hessian {hessian!r}")
    return int(np.sum(values < NEGATIVE)), values, vectors, pes.force_calls - before


def all_forces(pes, x):
    """Forces (N, 3), zero on fixed atoms."""
    forces = np.zeros((len(pes.atoms), 3))
    forces[pes.dofs.free] = pes.forces(x).reshape(-1, 3)
    return forces


def rounded(array):
    return np.round(array, 5).tolist()


def relax_side(start, minimum, calc):
    """Relax `start` until it comes within RETURNED of the minimum or converges.

    FIRE, not LBFGS: from next to a saddle, LBFGS often steps back onto the saddle instead of going downhill.
    """
    atoms = start.copy()
    atoms.calc = calc
    optimizer = FIRE(atoms, logfile=None)
    returned = False
    for _ in optimizer.irun(fmax=RELAX_FMAX, steps=RELAX_STEPS):
        if distance(minimum, atoms) < RETURNED:
            returned = True
            break
    return dict(returned=returned, steps=optimizer.nsteps, end_to_minimum=round(distance(minimum, atoms), 5))


def relax_sides(pes, x, eigenvalue, mode, minimum, calc):
    """Nudge the saddle each way along its negative mode and relax, stopping at the first side that returns."""
    size = float(np.clip(0.1 / abs(eigenvalue), 0.1, 0.3))       # force of about 0.1 eV/A, on the most-moving atom
    nudge = mode.reshape(-1, 3)
    nudge = (size * nudge / np.linalg.norm(nudge, axis=1).max()).ravel()

    sides = []
    for sign in (1, -1):
        start = pes.dofs.atoms_at(x + sign * nudge)
        sides.append(dict(relax_side(start, minimum, calc), sign=sign))
        if sides[-1]["returned"]:
            break
    return sides


def evaluate(job):
    """Run the checks on one SaddleFlow endpoint; returns one row of results."""
    minimum, positions = job["atoms"], np.array(job["positions"])
    row = dict(minimum=job["minimum"], eval=job["eval"], formula=minimum.get_chemical_formula(), n_atoms=len(minimum),
               task=minimum.info["task_name"], endpoint_positions=rounded(positions),
               hessian=job["hessian"], max_barrier=job["max_barrier"])
    try:
        calc = calculator(minimum.info["task_name"])
        endpoint = minimum.copy()
        endpoint.set_positions(positions, apply_constraint=False)
        pes = PESBackend(endpoint, calc)
        x = pes.dofs.pack(positions)

        # 1. the SaddleFlow endpoint
        energy_of_minimum = pes.energy(pes.dofs.pack(minimum.positions))
        row["endpoint_to_minimum"] = distance(minimum, endpoint)
        row["endpoint_fmax"] = pes.dofs.force_metrics(pes.forces(x))[1]
        row["endpoint_forces"] = rounded(all_forces(pes, x))
        row["endpoint_index"], values, _, row["endpoint_mode_calls"] = hessian_index(pes, x, job["hessian"], job["n_modes"])
        row["endpoint_eigenvalues"] = rounded(values)

        # 2. refine at that order
        order = max(1, row["endpoint_index"])
        before = pes.force_calls
        result = run_sella(pes, x, fmax_tol=SELLA_FMAX, max_steps=SELLA_STEPS, max_force_calls=1_000_000,
                           delta0=0.1, order=order, eta=job["eta"])
        pes.max_force_calls = None
        row["status"] = result["status"]
        row["sella_calls"] = result["force_calls"] - before
        refined = result["final"]
        row["refined_positions"] = rounded(pes.dofs.expand(refined))
        row["refined_forces"] = rounded(all_forces(pes, refined))
        row["refined_fmax"] = pes.dofs.force_metrics(pes.forces(refined))[1]
        row["distance"] = distance(endpoint, pes.dofs.atoms_at(refined))
        if result["status"] != "converged" or row["refined_fmax"] > SELLA_FMAX:
            return row

        # 3. the refined point
        index, values, vectors, row["refined_mode_calls"] = hessian_index(pes, refined, job["hessian"], job["n_modes"])
        row["refined_index"] = index
        row["refined_eigenvalues"] = rounded(values)
        row["barrier"] = pes.energy(refined) - energy_of_minimum

        # 4. connected to the minimum
        if index == 1 and row["barrier"] <= job["max_barrier"]:
            row["relaxations"] = relax_sides(pes, refined, values[0], vectors[:, 0], minimum, calc)
            row["connected"] = any(side["returned"] for side in row["relaxations"])
    except Exception as exc:                # one bad structure must not lose the run
        row["error"] = str(exc)[:200]
    return row


# ---------------------------------------------------------------- report
def outcome(row):
    """What refinement found, in words."""
    start, end = row["endpoint_index"], row.get("refined_index")
    if row["endpoint_to_minimum"] < STAYED:
        return "stayed at the minimum"
    if end is None:
        return "Sella did not converge"
    near = row["distance"] <= NEAR

    if start >= 2:
        if end != start:
            return "refined to a different index"
        return f"same-order saddle within {NEAR} A" if near else f"same-order saddle more than {NEAR} A away"

    if end == 0:
        return "refined to a minimum"
    if end >= 2:
        return "refined to a higher-order saddle"
    cap = row.get("max_barrier", MAX_BARRIER)
    if row["barrier"] > cap:
        return f"first-order saddle above {cap:g} eV"
    if not near:
        return f"first-order saddle more than {NEAR} A away"
    return f"first-order saddle within {NEAR} A, " + ("connected" if row["connected"] else "not connected")


def verdict(row):
    if row["endpoint_to_minimum"] < STAYED:
        return "stayed at the minimum"
    reached = row.get("refined_index") == 1 and row["distance"] <= NEAR and row.get("connected")
    if reached and row["endpoint_index"] == 1:
        return "success"
    if reached and row["endpoint_index"] == 0:
        return "near success"
    return "failure"


def report(args, minima, rows, mode):
    n = len(rows)
    errors = [r for r in rows if "endpoint_index" not in r or "error" in r]
    rows = [r for r in rows if r not in errors]
    groups = {"0 (positive curvature)": [r for r in rows if r["endpoint_index"] == 0],
              "1": [r for r in rows if r["endpoint_index"] == 1],
              "2": [r for r in rows if r["endpoint_index"] == 2],
              ">= 3": [r for r in rows if r["endpoint_index"] >= 3]}

    curvature = ("full Hessian" if args.hessian == "dense" else
                 f"lowest {args.n_modes} eigenpairs (LOBPCG; an index of {args.n_modes} means at least {args.n_modes})")
    lines = [f"Connected-saddle evaluation: {args.model} on {args.dataset}", f"Model mode: {mode}",
             f"Curvature: {curvature}; barrier limit {args.max_barrier:g} eV", "=" * 100, "",
             f"{len(minima)} minima x {args.n_evals} rollouts = {n} SaddleFlow endpoints; {len(errors)} errors", "",
             "HESSIAN INDEX AT THE SADDLEFLOW ENDPOINT",
             "  index                       count   share   fmax p50 (eV/A)"]
    for name, group in groups.items():
        if group:
            fmax = np.median([r["endpoint_fmax"] for r in group])
            lines.append(f"  {name:26s} {len(group):6d}  {100 * len(group) / n:5.1f}%  {fmax:8.3f}")

    lines += ["", "WHAT REFINEMENT FOUND", "  outcome                                                count   share   distance p50 / p90 (A)"]
    for title, group in (("index 1 at the endpoint (Sella order 1)", groups["1"]),
                         ("index 0 at the endpoint (Sella order 1)", groups["0 (positive curvature)"]),
                         ("index >= 2 at the endpoint (Sella at that order)", groups["2"] + groups[">= 3"])):
        if not group:
            continue
        lines.append(f"  {title}")
        for name in sorted({outcome(r) for r in group}):
            mine = [r for r in group if outcome(r) == name]
            d = [r["distance"] for r in mine if "distance" in r]
            where = f"{np.median(d):.3f} / {np.percentile(d, 90):.3f}" if d else "-"
            lines.append(f"    {name:50s} {len(mine):6d}  {100 * len(mine) / len(group):5.1f}%   {where}")

    lines += ["", "VERDICT"]
    for name in ("success", "near success", "stayed at the minimum", "failure"):
        count = sum(verdict(r) == name for r in rows)
        lines.append(f"  {name:22s} {count:6d}  {100 * count / n:5.1f}%")
    lines.append(f"  {'error':22s} {len(errors):6d}  {100 * len(errors) / n:5.1f}%")
    return "\n".join(lines) + "\n"


def save_results(out, rows):
    """results.json (everything, one endpoint per line) and results.csv (the scalars)."""
    rows = sorted(rows, key=lambda r: (r["minimum"], r["eval"]))
    for row in rows:
        failed = "endpoint_index" not in row or "error" in row
        row["outcome"] = "error" if failed else outcome(row)
        row["verdict"] = "error" if failed else verdict(row)

    (out / "results.json").write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")

    with (out / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    dataset = Path(args.dataset).resolve()
    name = f"{Path(args.model).name}_{dataset.parent.name}_{dataset.stem}_{args.n_minima}x{args.n_evals}_seed{args.seed}_eta{args.eta:g}"
    if args.hessian == "lowest":
        name += f"_lowest{args.n_modes}"
    if args.max_barrier != MAX_BARRIER:
        name += f"_barrier{args.max_barrier:g}"
    out = Path(args.out_dir or f"eval_connected/{name}")
    out.mkdir(parents=True, exist_ok=True)
    args.out_dir_resolved = str(out)

    # the minima
    minima_path = out / "minima.traj"
    if not minima_path.exists():
        write(minima_path, pick_minima(read_dataset(args.dataset), args.n_minima, args.seed))
    minima = read(minima_path, index=":")
    print(f"{len(minima)} minima", flush=True)

    # the SaddleFlow endpoints
    endpoints_path, mode_path = out / "endpoints.json", out / "model_mode.txt"
    if not endpoints_path.exists():
        endpoints, mode = roll_out(args, minima)
        mode_path.write_text(mode + "\n")
        endpoints_path.write_text(json.dumps(endpoints))
    endpoints = json.loads(endpoints_path.read_text())
    mode = mode_path.read_text().strip() if mode_path.exists() else "not recorded (endpoints from an earlier version)"
    print(f"model mode: {mode}", flush=True)
    print(f"{len(endpoints)} SaddleFlow endpoints", flush=True)

    # the checks, skipping endpoints already done
    results_path = out / "results.jsonl"
    rows = [json.loads(line) for line in results_path.read_text().splitlines()] if results_path.exists() else []
    done = {(r["minimum"], r["eval"]) for r in rows}
    for row in rows:               # a rerun must not mix settings (rows from before these options were dense, 1 eV)
        if (row.get("hessian", "dense"), row.get("max_barrier", MAX_BARRIER)) != (args.hessian, args.max_barrier):
            raise SystemExit(f"{results_path} was written with --hessian {row.get('hessian', 'dense')} --max-barrier "
                             f"{row.get('max_barrier', MAX_BARRIER):g}; use another --out-dir")
    jobs = [dict(e, atoms=minima[e["minimum"]], eta=args.eta, hessian=args.hessian, n_modes=args.n_modes,
                 max_barrier=args.max_barrier) for e in endpoints if (e["minimum"], e["eval"]) not in done]

    with multiprocessing.get_context("spawn").Pool(args.workers, initializer=use_one_gpu) as pool, results_path.open("a") as f:
        for row in pool.imap_unordered(evaluate, jobs):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"  {len(rows)}/{len(endpoints)}", flush=True)

        save_results(out, rows)
        text = report(args, minima, rows, mode)
        (out / "report.txt").write_text(text)
        print(text, flush=True)

        # Everything is on disk. A worker can survive the pool's SIGTERM, and the pool then waits for it forever, so
        # kill the workers and leave without the pool's shutdown.
        for worker in multiprocessing.active_children():
            worker.kill()
        os._exit(0)


if __name__ == "__main__":
    main()
