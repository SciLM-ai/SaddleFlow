"""Checks of the symmetrised uma_o3 start on the real FM2 (forward passes only, strict fp32; runs on CPU).

1. One pass of FM2 loaded with pseudo_start="symmetrised" (C_p = C = 128, H_p = H = 128, shared experts, every parity
   switch on, head_pseudo) must give the mirror-averaged FM2 velocity, (v_FM2(x) - v_FM2(I x)) / 2, and the
   mirror-averaged embeddings, to a relative error under 1e-4. I is the inversion: positions go to -r, wrapped back
   into the cell; fixed atoms and the per-atom flag stay as they are.
2. FM2's odd fraction: FM2 runs on x and I x once; at each block's output, e, o = (h(x) +- D(I) h(I x)) / 2 with
   D(I) = (-1)^l, and ||o|| / ||e|| is recorded. That is how much of FM2's internal content a zero start (pseudo
   channels at zero) throws away. The per-block o tensors are saved (--save-odd) for a later PCA.

    python examples/Al_adatom/check_symmetrised.py --out /bigtemp/$USER/saddleflow/experiments/symmetrised_check

Structures: --n-al Al records (al_triplets.traj, task oc20) and --n-other records of a MaterialsSaddles test shard
(--other-glob, mp20bat by default, task omat); each starts at its endpoint plus the inference noise (sigma 0.3 A on
the mobile atoms) at flow time --t, with the flag on the atoms that move most toward the saddle.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from fairchem.core.datasets.collaters.simple_collater import data_list_collater
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from saddleflow.data import TrajTripletDataset
from saddleflow.data.materials_saddles_dataset import MaterialsSaddlesDataset
from saddleflow.data.transforms import wrap_positions
from saddleflow.flow.matching import build_atomic_data
from saddleflow.models.uma_o3.from_stock import load_stock_state
from saddleflow.pretrained import SaddleFlow

SYMMETRISED = {"pseudo_gate": "parity", "pseudo_scalar_act": "pair", "pseudo_norm": "pair"}


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", default="SciLM/SaddleFlow", help="FM2 (Hub repo or local directory)")
    p.add_argument("--revision", default="fm2")
    p.add_argument("--al-traj", default=str(here / "al_triplets.traj"))
    p.add_argument("--other-glob", default="/bigtemp/gqs7zr/saddleflow/MaterialsSaddles/mp20bat/test/*.aselmdb")
    p.add_argument("--other-task", default="omat")
    p.add_argument("--n-al", type=int, default=10)
    p.add_argument("--n-other", type=int, default=10)
    p.add_argument("--t", type=float, default=0.3, help="flow time of the comparison")
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default)")
    p.add_argument("--save-odd", action="store_true", help="save the per-block odd parts o (float16) for a PCA")
    p.add_argument("--out", required=True)
    return p.parse_args()


def structures(args):
    """(name, record, x, flag) for every structure: the endpoint plus noise on the mobile atoms, wrapped."""
    g = torch.Generator().manual_seed(args.seed)
    al = TrajTripletDataset(args.al_traj, default_task_name="oc20", compute_stats=False)
    other = MaterialsSaddlesDataset(args.other_glob, default_task_name=args.other_task)
    picks = [("al", al, i) for i in range(0, 2 * args.n_al, 2)]                 # one direction per triplet
    picks += [("other", other, i) for i in range(0, 2 * args.n_other, 2)]
    out = []
    for kind, ds, i in picks:
        r = ds[i]
        start, cell, fixed = r["start_pos"].double(), r["cell"].double(), r["fixed"].bool()
        x = start + args.sigma * torch.randn(start.shape, generator=g, dtype=torch.float64) * (~fixed)[:, None]
        disp = (r["saddle_un_pos"].double() - start).norm(dim=1)
        flag = (disp >= 0.5 * disp.max()) & ~fixed
        out.append((f"{kind}{i}", r, wrap_positions(x, cell).float(), flag))
    return out


def batch_of(model, r, x):
    _, task = model._task(None, r["task_name"])       # oc22 is routed through oc20, as in propose
    data = build_atomic_data(x, r["Z"], r["cell"].float(), task, r["charge"], r["spin"], r["fixed"])
    return data_list_collater([data], otf_graph=True)


def run(model, r, x, flag, t):
    """(node embeddings, pseudo embeddings or None, velocity) of one structure."""
    b = batch_of(model, r, x)
    tt = torch.full((1,), t)
    emb = model.backbone(b, tt, b.batch, flag=flag.float() if model.backbone.inject_flag else None)
    v = model.velocity_head(emb["node_embedding"], tt, b.batch, x_pseudo=emb.get("node_embedding_pseudo"))
    return emb["node_embedding"], emb.get("node_embedding_pseudo"), v


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    init = Path(args.init) if Path(args.init).is_dir() else Path(snapshot_download(
        args.init, revision=args.revision, allow_patterns=["config.json", "model.safetensors"]))
    t0 = time.time()
    stock = SaddleFlow.from_pretrained(str(init), device="cpu")
    lmax = stock.backbone.backbone.lmax
    sign = torch.cat([torch.full((2 * l + 1,), (-1.0) ** l) for l in range(lmax + 1)])[None, :, None]
    blocks = stock.backbone.backbone.blocks
    captured = []
    hooks = [blk.register_forward_hook(lambda m, i, o: captured.append(o.detach())) for blk in blocks]
    items = structures(args)
    print(f"[check] FM2 from {init} ({time.time() - t0:.0f} s); {len(items)} structures, t = {args.t}", flush=True)

    refs, odd_fraction = {}, {}
    with torch.no_grad():
        for name, r, x, flag in items:
            captured.clear()
            h, _, v = run(stock, r, x, flag, args.t)
            x_i = wrap_positions(-x.double(), r["cell"].double()).float()
            h_i, _, v_i = run(stock, r, x_i, flag, args.t)
            per_block = []
            n = len(blocks)
            odd = {}
            for k, (a, b) in enumerate(zip(captured[:n], captured[n:])):
                e_b, o_b = 0.5 * (a + sign * b), 0.5 * (a - sign * b)
                per_block.append((o_b.norm() / e_b.norm()).item())
                odd[f"block{k}"] = o_b.half()
            if args.save_odd:
                torch.save(odd, out / f"odd_{name}.pt")
            odd_fraction[name] = per_block
            refs[name] = (0.5 * (h + sign * h_i), 0.5 * (h - sign * h_i), 0.5 * (v - v_i), v)
            print(f"[check] {name}: {len(x)} atoms, odd fraction by block "
                  + " ".join(f"{f:.3f}" for f in per_block), flush=True)
    for hk in hooks:
        hk.remove()
    config = dict(stock.config)
    state = load_file(str(init / "model.safetensors"))
    del stock, captured

    c = config["backbone"]["sphere_channels"]
    config["backbone"] = {**config["backbone"], "pseudo_channels": c,
                          "pseudo_hidden_channels": config["backbone"]["hidden_channels"], **SYMMETRISED}
    config.update(pseudo_film_l0="none", head_pseudo=True)
    model = SaddleFlow(config)
    report = load_stock_state(model, state, pseudo_start="symmetrised")
    model.eval()
    del state
    print(f"[check] symmetrised uma_o3 built ({sum(p.numel() for p in model.parameters()) / 1e9:.2f} B parameters, "
          f"{len(report['tied'])} modules tied); {time.time() - t0:.0f} s", flush=True)

    rows = []
    with torch.no_grad():
        for name, r, x, flag in items:
            e, o, v = run(model, r, x, flag, args.t)
            e_ref, o_ref, v_sym, v_stock = refs[name]
            row = {"name": name, "atoms": len(x), "rel_v": rel(v, v_sym), "rel_e": rel(e, e_ref),
                   "rel_o": rel(o, o_ref), "odd_final": (o_ref.norm() / e_ref.norm()).item(),
                   "stock_vs_sym_v": rel(v_stock, v_sym), "odd_fraction_by_block": odd_fraction[name]}
            rows.append(row)
            print(f"[check] {name}: rel v {row['rel_v']:.1e}, e {row['rel_e']:.1e}, o {row['rel_o']:.1e}; "
                  f"FM2 vs its mirror average {row['stock_vs_sym_v']:.1e}", flush=True)
    worst = max(r["rel_v"] for r in rows)
    summary = {"passed": bool(worst < 1e-4), "worst_rel_v": worst, "worst_rel_e": max(r["rel_e"] for r in rows),
               "worst_rel_o": max(r["rel_o"] for r in rows),
               "median_odd_fraction_by_block": np.median([r["odd_fraction_by_block"] for r in rows], axis=0).tolist(),
               "t": args.t, "sigma": args.sigma, "seed": args.seed, "init": str(init), "rows": rows}
    (out / "symmetrised_check.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[check] {'PASS' if summary['passed'] else 'FAIL'}: worst rel v {worst:.1e} (needs < 1e-4), worst e "
          f"{summary['worst_rel_e']:.1e}, o {summary['worst_rel_o']:.1e}; median odd fraction by block "
          + " ".join(f"{f:.3f}" for f in summary["median_odd_fraction_by_block"])
          + f"; {time.time() - t0:.0f} s; wrote {out / 'symmetrised_check.json'}")


if __name__ == "__main__":
    main()
