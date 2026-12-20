"""
Vibration modes of the endpoint minima of a MaterialsSaddles split, for the soft-mode condition
(saddleflow.flow.soft_modes; train.py --soft-modes). For every triplet, the reactant and the product: the
forward-difference Hessian of UMA-S-1.2 over the mobile atoms (3 x mobile atoms + 1 force calls, in batches), with the
subset's own task (omat for mp20bat), stored by the endpoint's ms_id. The full Hessian is kept, so train.py can take
local modes of any radius from it with no further force calls.

    python examples/MaterialsSaddles/soft_modes.py --subset mp20bat --split train --out <dir> --shard 0 --num-shards 8

--shard i of --num-shards n takes the triplets t with t % n == i, so n jobs share a split. Each job writes chunks
<dir>/<subset>_<split>_s<i>_c<k>.npz of --chunk minima and, run again, skips the minima already in its chunks.
Read them with saddleflow.flow.soft_modes.SoftModeStore(<dir>).
"""

import argparse
import os
import glob
import time
from pathlib import Path

import numpy as np
import torch

from saddleflow.classical_saddle_search import make_merged_uma_evaluator
from saddleflow.data.materials_saddles_dataset import MaterialsSaddlesDataset
from saddleflow.flow.soft_modes import SoftModeStore, soft_modes_batched

TASKS = {"lemat": "omat", "mp20bat": "omat", "oc20": "oc20", "oc22": "oc22"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", required=True, choices=sorted(TASKS))
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--root", default=None, help="MaterialsSaddles root (default $MATERIALSSADDLES_ROOT)")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--chunk", type=int, default=500, help="minima per .npz file")
    p.add_argument("--batch", type=int, default=8, help="displaced structures per UMA call")
    p.add_argument("--eps", type=float, default=0.01, help="finite-difference step (A)")
    p.add_argument("--limit", type=int, default=0, help="stop after this many new minima (0 = all); for timing")
    p.add_argument("--model", default="uma-s-1p2")
    a = p.parse_args()

    root = Path(a.root or os.environ["MATERIALSSADDLES_ROOT"])
    files = sorted(glob.glob(str(root / a.subset / a.split / "*.aselmdb")))
    if not files:
        raise SystemExit(f"no .aselmdb files in {root / a.subset / a.split}")
    task = TASKS[a.subset]
    ds = MaterialsSaddlesDataset(files, default_task_name=task)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.subset}_{a.split}_s{a.shard:03d}"

    mine = sorted(out.glob(f"{stem}_c*.npz"))
    done = set(SoftModeStore(mine).index) if mine else set()
    k = len(mine)
    print(f"{a.subset}/{a.split}: {ds.num_triplets} triplets, shard {a.shard} of {a.num_shards}; "
          f"{len(done)} minima already done in {k} chunks", flush=True)

    evaluate = make_merged_uma_evaluator(a.model, "cuda", task)
    pending, n_new, calls, t0 = {}, 0, 0, time.time()
    for tid in range(a.shard, ds.num_triplets, a.num_shards):
        R, _, P = ds._load_triplet(tid)
        for atoms in (R, P):
            key = int(atoms.info["ms_id"])
            if key in done or key in pending:
                continue
            if atoms.info.get("task_name", task) != task:
                raise SystemExit(f"ms_id {key}: task {atoms.info.get('task_name')}, expected {task}")
            atoms.info.setdefault("charge", 0)
            atoms.info.setdefault("spin", 0)
            batch = a.batch
            while True:                                   # a large cell can overflow the card: halve the batch
                try:
                    pending[key] = soft_modes_batched(atoms, evaluate, eps=a.eps, batch_size=batch)
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if batch == 1:
                        raise
                    batch //= 2
                    print(f"  ms_id {key} ({len(atoms)} atoms): out of memory, batch {batch}", flush=True)
            calls += 3 * int(pending[key].mobile.sum()) + 1
            n_new += 1
            if len(pending) == a.chunk:
                SoftModeStore.save_chunk(out / f"{stem}_c{k:04d}.npz", pending)
                done |= set(pending); pending = {}; k += 1
            if n_new % 50 == 0:
                dt = time.time() - t0
                print(f"  {n_new} minima, {calls} force calls, {dt / n_new:.2f} s per minimum", flush=True)
            if a.limit and n_new >= a.limit:
                break
        if a.limit and n_new >= a.limit:
            break
    if pending:
        SoftModeStore.save_chunk(out / f"{stem}_c{k:04d}.npz", pending)
    dt = time.time() - t0
    print(f"done: {n_new} new minima, {calls} force calls, {dt:.0f} s"
          f"{f' ({dt / max(n_new, 1):.2f} s per minimum)' if n_new else ''}", flush=True)


if __name__ == "__main__":
    main()
