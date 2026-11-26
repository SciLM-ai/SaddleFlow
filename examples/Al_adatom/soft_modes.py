"""
Vibration modes of the Al(100) + adatom minimum, for the soft-mode condition (saddleflow.flow.soft_modes): the
forward-difference Hessian of UMA-S-1.2 (oc20, the potential the dataset was built with) over the 257 mobile atoms,
772 force calls on one GPU. Only the reactant, the minimum every triplet starts from; product records train with the
zero condition.

Also reports, for choosing k, how much of each saddle's displacement from the minimum the k softest modes hold, and
how spread the training conditions are over those modes.

    python examples/Al_adatom/soft_modes.py --out examples/Al_adatom/runs/soft_modes/reactant.npz
"""

import argparse
from pathlib import Path

import numpy as np
from ase.geometry import find_mic
from ase.io import read

from saddleflow.classical_saddle_search import make_uma_calculator
from saddleflow.flow.soft_modes import SoftModes, captured_share, project_condition, soft_modes


def report(modes, R, saddles, ks):
    mobile = modes.mobile
    deltas = []
    for S in saddles:
        d = find_mic(S.positions - R.positions, R.cell, R.pbc)[0]
        d[~mobile] = 0.0
        deltas.append(d)
    v = modes.eigenvalues
    print(f"eigenvalues (eV/A^2): lowest {np.round(v[:6], 4).tolist()}, below 0: {(v < 0).sum()}, "
          f"below 0.05: {(v < 0.05).sum()}, median {np.median(v):.3f}, largest {v.max():.2f}")
    print("  k    share of |S - R|^2 in the k softest modes (p10 / median / p90)    training conditions: "
          "largest |cos| to another saddle's (median), distinct within cos > 0.95")
    for k in ks:
        if k > len(v):
            continue
        basis = modes.basis(k)
        share = np.array([captured_share(d, basis) for d in deltas])
        c = np.stack([np.tensordot(basis, d, axes=([1, 2], [0, 1])) for d in deltas])
        c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
        cos = c @ c.T
        np.fill_diagonal(cos, 0.0)
        near = np.abs(cos).max(1)
        reps = []
        for i in range(len(c)):
            if all(abs(c[i] @ c[j]) <= 0.95 for j in reps):
                reps.append(i)
        print(f"{k:4d}    {np.percentile(share, 10):.3f} / {np.median(share):.3f} / {np.percentile(share, 90):.3f}"
              f"                                         {np.median(near):.3f}          {len(reps)} of {len(c)}")
    _ = project_condition(deltas[0], modes.basis(min(ks)))          # the training path runs on this file


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traj", default=str(here / "al_triplets.traj"))
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="uma-s-1p2")
    p.add_argument("--task", default="oc20")
    p.add_argument("--eps", type=float, default=0.01, help="finite-difference step (A)")
    p.add_argument("--k", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128, 256])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    frames = read(a.traj, ":")
    R, saddles = frames[0], frames[1::3]
    out = Path(a.out)
    if out.exists():
        modes = SoftModes.load(out)
        print(f"{out} exists: {len(modes.eigenvalues)} modes")
    else:
        calc, _ = make_uma_calculator(a.model, device=a.device, task_name=a.task)
        R.info["task_name"] = a.task
        modes = soft_modes(R, calc, eps=a.eps)
        out.parent.mkdir(parents=True, exist_ok=True)
        modes.save(out)
        print(f"{len(modes.eigenvalues)} modes over {modes.mobile.sum()} mobile atoms -> {out}")
    report(modes, R, saddles, a.k)


if __name__ == "__main__":
    main()
