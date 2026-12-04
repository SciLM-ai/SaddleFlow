"""Checks of the symmetrised uma_o3 start on the real FM2 (forward passes only, fp32 or --float64; runs on CPU).

1. One pass of FM2 loaded with pseudo_start="symmetrised" (C_p = C = 128, H_p = H = 128, shared experts, every parity
   switch on, head_pseudo) must give the mirror-averaged FM2 velocity, (v_FM2(x) - v_FM2(I x)) / 2, and the
   mirror-averaged embeddings, to a relative error under 1e-4. I is the inversion: positions go to -r, wrapped back
   into the cell; fixed atoms and the per-atom flag stay as they are.
2. FM2's odd fraction: FM2 runs on x and I x once; at each block's output, e, o = (h(x) +- D(I) h(I x)) / 2 with
   D(I) = (-1)^l, and ||o|| / ||e|| is recorded. That is how much of FM2's internal content a zero start (pseudo
   channels at zero) throws away. The per-block o tensors are saved (--save-odd) for a later PCA.
3. --step0 START:CP ...: instead of 1, how far each start is from FM2 and from FM2's mirror average at step 0, with
   CP pseudo channels, 128 pseudo hidden channels and every switch on (zero, or symmetrised: exact at 128, truncated
   below; or conv_layer_separation: FM2 with conv-layer separation). With --compare-release, also each given release
   (e.g. an Al fine-tune of FM2) against its own mirror average, FM2 and FM2's mirror average. Written to step0.json.
4. FM2's own float32 floor: the rotation-equivariance error of the stock velocity, |v(R x) - R v(x)| / |v(x)|, for one
   random rotation R. The containment can be no tighter than this; --float64 removes it (up to the float32 that
   stays inside fairchem, ~1e-8).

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
    p.add_argument("--float64", action="store_true", help="run every model in float64 (twice the memory)")
    p.add_argument("--per-block", action="store_true",
                   help="also compare the symmetrised model with the mirror average at every block's output")
    p.add_argument("--step0", nargs="+", default=None, metavar="START:CP",
                   help="compare these starts at step 0 (e.g. symmetrised:64 zero:64) instead of the exactness check")
    p.add_argument("--compare-release", nargs="+", default=[], metavar="DIR",
                   help="with --step0: released models to compare with their own mirror average and with FM2")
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
        out.append((f"{kind}{i}", r, wrap_positions(x, cell).to(torch.get_default_dtype()), flag))
    return out


def batch_of(model, r, x, cell):
    _, task = model._task(None, r["task_name"])       # oc22 is routed through oc20, as in propose
    data = build_atomic_data(x, r["Z"], cell, task, r["charge"], r["spin"], r["fixed"])
    for k in ("pos", "cell", "cell_offsets"):          # build_atomic_data goes through float32 numpy
        setattr(data, k, getattr(data, k).to(torch.get_default_dtype()))
    if x.dtype == torch.float64:
        data.pos = x.clone()
        data.cell = cell.to(torch.float64).reshape(data.cell.shape)
    return data_list_collater([data], otf_graph=True)


def run(model, r, x, flag, t, cell=None):
    """(node embeddings, pseudo embeddings or None, velocity) of one structure (cell: r["cell"] by default)."""
    b = batch_of(model, r, x, (r["cell"] if cell is None else cell).to(x.dtype))
    tt = torch.full((1,), t)
    emb = model.backbone(b, tt, b.batch, flag=flag.to(x.dtype) if model.backbone.inject_flag else None)
    v = model.velocity_head(emb["node_embedding"], tt, b.batch, x_pseudo=emb.get("node_embedding_pseudo"))
    return emb["node_embedding"], emb.get("node_embedding_pseudo"), v


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.float64:
        torch.set_default_dtype(torch.float64)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    init = Path(args.init) if Path(args.init).is_dir() else Path(snapshot_download(
        args.init, revision=args.revision, allow_patterns=["config.json", "model.safetensors"]))
    t0 = time.time()
    stock = SaddleFlow.from_pretrained(str(init), device="cpu").to(torch.get_default_dtype())
    lmax = stock.backbone.backbone.lmax
    sign = torch.cat([torch.full((2 * l + 1,), (-1.0) ** l) for l in range(lmax + 1)])[None, :, None]
    blocks = stock.backbone.backbone.blocks
    captured = []
    hooks = [blk.register_forward_hook(lambda m, i, o: captured.append(o.detach())) for blk in blocks]
    items = structures(args)
    print(f"[check] FM2 from {init} ({time.time() - t0:.0f} s); {len(items)} structures, t = {args.t}", flush=True)

    rot = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(args.seed + 1),
                                      dtype=torch.float64))[0].to(torch.get_default_dtype())
    refs, odd_fraction, rot_floor, block_refs = {}, {}, {}, {}
    with torch.no_grad():
        for name, r, x, flag in items:
            captured.clear()
            h, _, v = run(stock, r, x, flag, args.t)
            x_i = wrap_positions(-x.double(), r["cell"].double()).to(x.dtype)
            h_i, _, v_i = run(stock, r, x_i, flag, args.t)
            per_block = []
            n = len(blocks)
            odd = {}
            for k, (a, b) in enumerate(zip(captured[:n], captured[n:])):
                e_b, o_b = 0.5 * (a + sign * b), 0.5 * (a - sign * b)
                per_block.append((o_b.norm() / e_b.norm()).item())
                odd[f"block{k}"] = o_b.half()
                if args.per_block:
                    block_refs.setdefault(name, []).append((e_b, o_b))
            if args.save_odd:
                torch.save(odd, out / f"odd_{name}.pt")
            odd_fraction[name] = per_block
            _, _, v_r = run(stock, r, x @ rot.T, flag, args.t, cell=r["cell"].to(x.dtype) @ rot.T)
            rot_floor[name] = rel(v_r, v @ rot.T)
            refs[name] = (0.5 * (h + sign * h_i), 0.5 * (h - sign * h_i), 0.5 * (v - v_i), v)
            print(f"[check] {name}: {len(x)} atoms, odd fraction by block "
                  + " ".join(f"{f:.3f}" for f in per_block) + f"; FM2 rotation floor {rot_floor[name]:.1e}", flush=True)
    for hk in hooks:
        hk.remove()
    config = dict(stock.config)
    state = load_file(str(init / "model.safetensors"))
    del stock, captured

    if args.step0:
        return step0(args, config, state, items, refs, out, t0)
    c = config["backbone"]["sphere_channels"]
    config["backbone"] = {**config["backbone"], "pseudo_channels": c,
                          "pseudo_hidden_channels": config["backbone"]["hidden_channels"], **SYMMETRISED}
    config.update(pseudo_film_l0="none", head_pseudo=True)
    model = SaddleFlow(config).to(torch.get_default_dtype())
    report = load_stock_state(model, state, pseudo_start="symmetrised")
    model.eval()
    del state
    print(f"[check] symmetrised uma_o3 built ({sum(p.numel() for p in model.parameters()) / 1e9:.2f} B parameters, "
          f"{len(report['tied'])} modules tied); {time.time() - t0:.0f} s", flush=True)

    rows = []
    sym_blocks = []
    if args.per_block:
        hooks = [blk.register_forward_hook(lambda m, i, o: sym_blocks.append(o.detach()))
                 for blk in model.backbone.backbone.blocks]
    with torch.no_grad():
        for name, r, x, flag in items:
            sym_blocks.clear()
            e, o, v = run(model, r, x, flag, args.t)
            if args.per_block:
                print(f"[check] {name} by block: " + " ".join(
                    f"{k}: e {rel(h[..., :c], e_b):.1e} o {rel(h[..., c:], o_b):.1e}"
                    for k, (h, (e_b, o_b)) in enumerate(zip(sym_blocks, block_refs[name]))), flush=True)
            e_ref, o_ref, v_sym, v_stock = refs[name]
            row = {"name": name, "atoms": len(x), "rel_v": rel(v, v_sym), "rel_e": rel(e, e_ref),
                   "rel_o": rel(o, o_ref), "odd_final": (o_ref.norm() / e_ref.norm()).item(),
                   "stock_vs_sym_v": rel(v_stock, v_sym), "rotation_floor_v": rot_floor[name],
                   "odd_fraction_by_block": odd_fraction[name]}
            rows.append(row)
            print(f"[check] {name}: rel v {row['rel_v']:.1e} (FM2 rotation floor {row['rotation_floor_v']:.1e}), "
                  f"e {row['rel_e']:.1e}, o {row['rel_o']:.1e}; "
                  f"FM2 vs its mirror average {row['stock_vs_sym_v']:.1e}", flush=True)
    worst = max(r["rel_v"] for r in rows)
    summary = {"passed": bool(worst < 1e-4), "worst_rel_v": worst, "worst_rel_e": max(r["rel_e"] for r in rows),
               "worst_rel_o": max(r["rel_o"] for r in rows), "worst_rotation_floor_v": max(rot_floor.values()),
               "dtype": str(torch.get_default_dtype()),
               "median_odd_fraction_by_block": np.median([r["odd_fraction_by_block"] for r in rows], axis=0).tolist(),
               "t": args.t, "sigma": args.sigma, "seed": args.seed, "init": str(init), "rows": rows}
    (out / f"symmetrised_check{'_f64' if args.float64 else ''}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[check] {'PASS' if summary['passed'] else 'FAIL'}: worst rel v {worst:.1e} (needs < 1e-4), worst e "
          f"{summary['worst_rel_e']:.1e}, o {summary['worst_rel_o']:.1e}; median odd fraction by block "
          + " ".join(f"{f:.3f}" for f in summary["median_odd_fraction_by_block"])
          + f"; worst FM2 rotation floor {summary['worst_rotation_floor_v']:.1e}; {time.time() - t0:.0f} s; wrote {out}")


def step0(args, config, state, items, refs, out, t0):
    """Each start's step-0 velocity against FM2's and against FM2's mirror average (--step0)."""
    summary = {"t": args.t, "sigma": args.sigma, "seed": args.seed, "dtype": str(torch.get_default_dtype()), "arms": {},
               "releases": {}}

    def medians(rows):
        al = [row for row in rows if row["name"].startswith("al")]
        keys = [k for k in rows[0] if k != "name"]
        return ({k: float(np.median([row[k] for row in rows])) for k in keys},
                {k: float(np.median([row[k] for row in al])) for k in keys} if al else {})

    # FM2 itself, and each --compare-release model, against mirror averages
    fm2_rows = [{"name": name, "vs_own_mirror_average": rel(refs[name][3], refs[name][2])} for name, *_ in items]
    med, med_al = medians(fm2_rows)
    summary["releases"]["FM2"] = {"median": med, "median_al": med_al, "rows": fm2_rows}
    print(f"[step0] {'FM2':40s} vs its own mirror average {med['vs_own_mirror_average']:.3f} "
          f"(Al {med_al['vs_own_mirror_average']:.3f})", flush=True)
    for path in args.compare_release:
        ft = SaddleFlow.from_pretrained(path, device="cpu").to(torch.get_default_dtype())
        rows = []
        with torch.no_grad():
            for name, r, x, flag in items:
                _, _, v = run(ft, r, x, flag, args.t)
                _, _, v_i = run(ft, r, wrap_positions(-x.double(), r["cell"].double()).to(x.dtype), flag, args.t)
                _, _, v_sym, v_stock = refs[name]
                rows.append({"name": name, "vs_own_mirror_average": rel(v, 0.5 * (v - v_i)), "vs_fm2": rel(v, v_stock),
                             "vs_fm2_mirror_average": rel(v, v_sym)})
        med, med_al = medians(rows)
        summary["releases"][path] = {"median": med, "median_al": med_al, "rows": rows,
                                     "training_run": ft.config.get("training_run")}
        print(f"[step0] {path[-40:]:40s} vs its own mirror average {med['vs_own_mirror_average']:.3f} "
              f"(Al {med_al['vs_own_mirror_average']:.3f}); vs FM2 {med['vs_fm2']:.3f} (Al {med_al['vs_fm2']:.3f}); "
              f"vs FM2's mirror average {med['vs_fm2_mirror_average']:.3f} (Al {med_al['vs_fm2_mirror_average']:.3f})",
              flush=True)
        del ft
    for arm in args.step0:
        start, cp = arm.split(":")
        cfg = {**config, "backbone": {**config["backbone"], "pseudo_channels": int(cp),
                                      "pseudo_hidden_channels": config["backbone"]["hidden_channels"], **SYMMETRISED},
               "pseudo_film_l0": "none", "head_pseudo": True}
        torch.manual_seed(0)                                     # the zero start keeps random readers
        model = SaddleFlow(cfg).to(torch.get_default_dtype())
        load_stock_state(model, state, pseudo_start=start)
        model.eval()
        rows = []
        with torch.no_grad():
            for name, r, x, flag in items:
                _, o, v = run(model, r, x, flag, args.t)
                _, _, v_sym, v_stock = refs[name]
                rows.append({"name": name, "vs_mirror_average": rel(v, v_sym), "vs_fm2": rel(v, v_stock),
                             "fm2_vs_mirror_average": rel(v_stock, v_sym)})
        med, med_al = medians(rows)
        summary["arms"][arm] = {"median": med, "median_al": med_al, "rows": rows,
                                "parameters": sum(p.numel() for p in model.parameters())}
        print(f"[step0] {arm:16s} {summary['arms'][arm]['parameters'] / 1e9:.2f} B; median rel v vs mirror average "
              f"{med['vs_mirror_average']:.3f} (Al {med_al.get('vs_mirror_average', float('nan')):.3f}), vs FM2 "
              f"{med['vs_fm2']:.3f} (Al {med_al.get('vs_fm2', float('nan')):.3f}); FM2 vs mirror average "
              f"{med['fm2_vs_mirror_average']:.3f}; {time.time() - t0:.0f} s", flush=True)
        del model
    (out / "step0.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[step0] wrote {out / 'step0.json'}")


if __name__ == "__main__":
    main()
