"""Step-0 checks of the uma_o3 starts on a real stock model (forward passes only; CPU; fp32, or --float64).

--stock is a release (FM2, `SciLM/SaddleFlow@fm2`, or a local directory with config.json and model.safetensors) or a
pretrained UMA backbone (`uma-m-1p1`: a run from base UMA-M, as FM1 started, where the FiLM and head start fresh, so
only the backbone is compared). Each START:CP arm is built as train.py builds it:

    w2_routed:CP    linear-only uma_o3 (no nonlinearity switches), the w2_routed start
    zero:CP         full uma_o3 (parity gate, paired activation and norm, stock-form FiLM, parity head), W2 dropped
    symmetrised:CP  full uma_o3 at the mirror-averaged stock model, truncated to CP pseudo channels (exact at 128)

With h the stock backbone, I the inversion and D(I) = (-1)^l, the mirror average is e = (h(x) + D(I) h(I x)) / 2 with
odd part o = (h(x) - D(I) h(I x)) / 2, and for a release v_avg = (v(x) - v(I x)) / 2. Per arm and structure:
    vs_e         |h_arm - e| / |e|              vs_cls      |h_arm - h_cls| / |h_cls| (h_cls: stock with conv-layer
    pseudo_vs_o  |p_arm - o[:CP]| / |o[:CP]|                separation, fairchem's classes; the w2_routed arm must be 0)
    captured     1 - vs_e^2 / vs_e(cls)^2: the part of e the arm keeps (w2_routed 0, symmetrised:128 1)
    release only: vs_v_avg, captured_v (the same for the velocity) and vs_stock_v.

    python examples/MaterialsSaddles/check_starts.py --stock uma-m-1p1 --out <dir> \\
        --arms w2_routed:32 symmetrised:32 symmetrised:48 symmetrised:128

Structures: --n-al Al(100) + adatom records (task oc20) and --n-other records of a MaterialsSaddles test shard
(mp20bat, task omat), each its endpoint plus 0.3 A noise on the mobile atoms at flow time --t, flagged on the atoms
that move most. Writes starts.json.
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
from saddleflow.models.uma_o3.from_stock import PSEUDO_STARTS, load_stock_state
from saddleflow.pretrained import SaddleFlow
from saddleflow.utils.backbone import load_uma_backbone, uma_backbone_config

REPO = Path(__file__).resolve().parents[2]
SWITCHES = {"pseudo_gate": "parity", "pseudo_scalar_act": "pair", "pseudo_norm": "pair"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stock", default="SciLM/SaddleFlow@fm2",
                   help="a release (Hub repo@revision or directory) or a UMA backbone name (uma-m-1p1)")
    p.add_argument("--arms", nargs="+", default=["w2_routed:32", "symmetrised:32", "symmetrised:48", "symmetrised:128"],
                   metavar="START:CP")
    p.add_argument("--al-traj", default=str(REPO / "examples/Al_adatom/al_triplets.traj"))
    p.add_argument("--other-glob", default="/bigtemp2/gqs7zr/saddleflow/MaterialsSaddles/mp20bat/test/*.aselmdb")
    p.add_argument("--n-al", type=int, default=10)
    p.add_argument("--n-other", type=int, default=10)
    p.add_argument("--t", type=float, default=0.3, help="flow time of the comparison")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default)")
    p.add_argument("--float64", action="store_true", help="every model in float64 (twice the memory)")
    p.add_argument("--out", required=True)
    return p.parse_args()


def structures(args, sigma=0.3):
    """(name, record, x, flag): the endpoint plus noise on the mobile atoms, wrapped; one direction per triplet."""
    g = torch.Generator().manual_seed(args.seed)
    al = TrajTripletDataset(args.al_traj, default_task_name="oc20", compute_stats=False)
    other = MaterialsSaddlesDataset(args.other_glob, default_task_name="omat")
    out = []
    for kind, ds, n in (("al", al, args.n_al), ("other", other, args.n_other)):
        for i in range(0, 2 * n, 2):
            r = ds[i]
            start, cell, fixed = r["start_pos"].double(), r["cell"].double(), r["fixed"].bool()
            x = start + sigma * torch.randn(start.shape, generator=g, dtype=torch.float64) * (~fixed)[:, None]
            disp = (r["saddle_un_pos"].double() - start).norm(dim=1)
            flag = (disp >= 0.5 * disp.max()) & ~fixed
            out.append((f"{kind}{i}", r, wrap_positions(x, cell).to(torch.get_default_dtype()), flag))
    return out


def run(model, r, x, flag, t):
    """(ordinary features, pseudo features or None, velocity) of one structure."""
    _, task = model._task(None, r["task_name"])            # oc22 is routed through oc20, as in propose
    data = build_atomic_data(x, r["Z"], r["cell"], task, r["charge"], r["spin"], r["fixed"])
    data.pos, data.cell = x.clone(), r["cell"].to(x.dtype).reshape(data.cell.shape)   # no float32 round trip
    data.cell_offsets = data.cell_offsets.to(x.dtype)
    b = data_list_collater([data], otf_graph=True)
    tt = torch.full((1,), t)
    emb = model.backbone(b, tt, b.batch, flag=flag.to(x.dtype) if model.backbone.inject_flag else None)
    p = emb.get("node_embedding_pseudo")
    return emb["node_embedding"], p, model.velocity_head(emb["node_embedding"], tt, b.batch, x_pseudo=p)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def load_stock(name):
    """(stock model, its state dict for load_stock_state, whether it is a bare backbone)."""
    dt = torch.get_default_dtype()
    if name.startswith("uma-"):           # FM1's layout on the pretrained backbone: FiLM at every block, depth-3 head
        config = {"model_type": "saddleflow-unconditional", "backbone_name": name,
                  "backbone": uma_backbone_config(name), "film_blocks": list(range(10)), "head_depth": 3,
                  "tasks": {"default": "omat", "map": {"omat": "omat", "oc20": "oc20", "oc22": "oc20"}}}
        state = {f"backbone.backbone.{k}": v.to(dt) for k, v in
                 load_uma_backbone(name, device="cpu", freeze=True, eval_mode=True).state_dict().items()}
        torch.manual_seed(0)
        stock = SaddleFlow(config).to(dt)
        stock.load_state_dict(state, strict=False)
        return stock.eval(), state, True
    repo, _, revision = name.partition("@")
    path = Path(repo) if Path(repo).is_dir() else Path(snapshot_download(
        repo, revision=revision or None, allow_patterns=["config.json", "model.safetensors"]))
    stock = SaddleFlow.from_pretrained(str(path), device="cpu").to(dt)
    return stock.eval(), {k: v.to(dt) for k, v in load_file(str(path / "model.safetensors")).items()}, False


def arm_config(config, start, cp):
    o3 = {**config["backbone"], "pseudo_channels": cp, "pseudo_hidden_channels": config["backbone"]["hidden_channels"]}
    if start == "w2_routed":
        return {**config, "backbone": o3}
    return {**config, "backbone": {**o3, **SWITCHES}, "pseudo_film_l0": "none", "head_pseudo": True}


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.float64:
        torch.set_default_dtype(torch.float64)
    dt = torch.get_default_dtype()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stock, state, bare = load_stock(args.stock)
    cls_ref = SaddleFlow({**stock.config, "conv_layer_separation": True}).to(dt).eval()
    cls_ref.load_state_dict(stock.state_dict(), strict=True)
    sign = torch.cat([torch.full((2 * l + 1,), (-1.0) ** l) for l in range(stock.backbone.backbone.lmax + 1)])
    sign = sign[None, :, None].to(dt)
    items, refs = structures(args), {}
    with torch.no_grad():
        for name, r, x, flag in items:
            h, _, v = run(stock, r, x, flag, args.t)
            h_i, _, v_i = run(stock, r, wrap_positions(-x.double(), r["cell"].double()).to(dt), flag, args.t)
            h_cls, _, v_cls = run(cls_ref, r, x, flag, args.t)
            refs[name] = {"e": 0.5 * (h + sign * h_i), "o": 0.5 * (h - sign * h_i), "v": v, "v_avg": 0.5 * (v - v_i),
                          "h_cls": h_cls, "v_cls": v_cls}
    del cls_ref
    odd = np.median([(f["o"].norm() / f["e"].norm()).item() for f in refs.values()])
    print(f"[starts] {args.stock} ({'bare backbone' if bare else 'release'}), {len(items)} structures, t = {args.t}, "
          f"{dt}; median |o| / |e| {odd:.3f} ({time.time() - t0:.0f} s)", flush=True)

    summary = {"stock": args.stock, "bare_backbone": bare, "t": args.t, "seed": args.seed, "dtype": str(dt),
               "median_odd_fraction": float(odd), "arms": {}}
    for arm in args.arms:
        start, cp = arm.split(":")[0], int(arm.split(":")[1])
        if start not in PSEUDO_STARTS:
            raise SystemExit(f"{arm}: the start must be one of {PSEUDO_STARTS}")
        torch.manual_seed(1)                                   # the zero start keeps random readers
        model = SaddleFlow(arm_config(stock.config, start, cp)).to(dt)
        load_stock_state(model, state, pseudo_start=start, backbone_only=bare)
        model.eval()
        rows = []
        with torch.no_grad():
            for name, r, x, flag in items:
                h, p, v = run(model, r, x, flag, args.t)
                f = refs[name]
                row = {"name": name, "vs_e": rel(h, f["e"]), "vs_cls": rel(h, f["h_cls"])}
                row["captured"] = 1 - (row["vs_e"] / rel(f["h_cls"], f["e"])) ** 2
                if start != "w2_routed":
                    row["pseudo_vs_o"] = rel(p, f["o"][..., :cp])
                if not bare:
                    row["vs_v_avg"], row["vs_stock_v"] = rel(v, f["v_avg"]), rel(v, f["v"])
                    row["captured_v"] = 1 - (row["vs_v_avg"] / rel(f["v_cls"], f["v_avg"])) ** 2
                rows.append(row)
        med = {k: float(np.median([row[k] for row in rows])) for k in rows[0] if k != "name"}
        n = sum(q.numel() for q in model.parameters())
        summary["arms"][arm] = {"parameters": n, "median": med, "rows": rows}
        print(f"[starts] {arm:16s} {n / 1e9:.2f} B; " + ", ".join(f"{k} {v:.3g}" for k, v in med.items())
              + f" ({time.time() - t0:.0f} s)", flush=True)
        del model
    (out / "starts.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[starts] wrote {out / 'starts.json'}")


if __name__ == "__main__":
    main()
