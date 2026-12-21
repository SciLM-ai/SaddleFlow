"""
Train SaddleFlow v6 (Mode 1, product-conditional flow matching) on the
MaterialsSaddles `mp20bat/` subset (NEB-CI saddles from Materials Project
battery structures, ~34,742 transition states).

Architecture (v6 production default; see CLAUDE.md "Mode 1 architecture sweep"):
  - UMA-S-1.2 backbone, blocks[-1] AND blocks[-2] unfrozen at low LR
  - Two-point equivariant time-FiLM injected before blocks[-2] AND blocks[-1]
  - Two-point equivariant ForceFiLM at the same injection points
  - VelocityHead depth=3 with Δ_partner (32ch) + force-injection (32ch)
  - GlobalAttn off (Mode 1 has the partner direction; UMA's 4-hop MP already
    reaches the whole cell on these systems)

Data is MaterialsSaddles v2 (Hugging Face SciLM/MaterialsSaddles), staged under
$MATERIALSSADDLES_ROOT (default $SCRATCH/MaterialsSaddles_v2) as
<subset>/{train,val,test}/*.aselmdb; the split is the directory a file is in (see
data_prep.py). On a fresh machine the first launch downloads the missing files;
subsequent launches reuse the local copy.

Launch (single node, single GPU):
    python train.py --output-dir runs/v6

Multi-node (under SLURM, via accelerate):
    accelerate launch --multi_gpu --num_machines=$SLURM_NNODES \\
        --machine_rank=$SLURM_NODEID --main_process_ip=$MASTER_ADDR \\
        --main_process_port=$MASTER_PORT --num_processes=24 \\
        train.py --output-dir ...
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# Make the local data_prep helper importable regardless of how train.py is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_prep import (  # noqa: E402
    ALL_SUBSETS, ensure_subset, ensure_subsets, load_local_triplet_splits,
    load_official_splits, materials_saddles_root, subset_shards,
)

from saddleflow.data import MaterialsSaddlesDataset
from saddleflow.data.transforms import mic_displacement as _mic_disp


class _StartOverrideDataset(torch.utils.data.Dataset):
    """x0 := a stage-1 prediction. Both endpoints are set to it, so the midpoint
    (r_start + partner)/2 IS that geometry; the saddle is re-unwrapped to it."""

    def __init__(self, base, table):
        self.base, self.table = base, table
        self.delta_norm_mean = getattr(base, "delta_norm_mean", 2.0)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        r = self.base[i]
        new = self.table.get(int(r["triplet_id"]))
        if new is not None:
            p = torch.as_tensor(new, dtype=r["start_pos"].dtype)
            sad = r["saddle_un_pos"]
            r["saddle_un_pos"] = p + _mic_disp(sad, p, r["cell"])
            r["start_pos"] = p
            r["partner_un_pos"] = p.clone()
        return r


def _parse_task_map(spec):
    """'oc22=oc20,oc25=oc20' -> {'oc22': 'oc20', 'oc25': 'oc20'}.  Needed because uma-m-1p1 carries only
    {omat, oc20, omol, odac, omc} and raises KeyError('oc22'), while uma-s-1p2 also has oc22/oc25."""
    if not spec: return {}
    out = {}
    for part in str(spec).split(","):
        part = part.strip()
        if not part: continue
        k, _, v = part.partition("=")
        if not k or not v: raise ValueError(f"bad --task-name-map entry {part!r}, expected SRC=DST")
        out[k.strip()] = v.strip()
    return out


class _SaddleOverrideDataset(torch.utils.data.Dataset):
    """Swap each record's saddle for an externally reconverged one."""

    def __init__(self, base, table):
        self.base, self.table = base, table
        self.delta_norm_mean = getattr(base, "delta_norm_mean", 2.0)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        r = self.base[i]
        new = self.table.get(int(r["triplet_id"]))
        if new is not None:
            start = r["start_pos"]
            newt = torch.as_tensor(new, dtype=start.dtype)
            r["saddle_un_pos"] = start + _mic_disp(newt, start, r["cell"])
        return r

class _PairOverrideDataset(torch.utils.data.Dataset):
    """Round-2 retargeting (LiC recipe on MP20Bat): each triplet carries SEVERAL
    (x0, target) pairs — x0 = an endpoint the model reached from a (perturbed) start,
    target = the saddle Sella converged to FROM that endpoint. Both endpoints are set
    to x0, so the midpoint IS x0; the target is MIC-unwrapped to it.

    Two index spaces. Indices < len(base) behave as before: the base record with one
    pair drawn at random from the triplet's (weighted) pool — which means a repeated
    entry only changes the draw probability WITHIN its triplet, never how often the
    triplet is visited. Indices >= len(base) address `entries` = one slot per weighted
    pair (base record index, tid, pair index), so a pair repeated 5 times is trained on
    5 times per epoch, exactly as the duplicated triplets of the LiC round-2 recipe.
    `train.py` builds the train split from those entry slots when they are given."""

    def __init__(self, base, table, entries=None, mix=False):
        self.base, self.table = base, table
        # mix=True: base indices are left ALONE (normal path-start sampling over the whole training set) and
        # only the `entries` slots serve relabelled pairs, so one model sees both objectives (DAgger-style
        # aggregation) instead of the pair table REPLACING the dataset.
        self.mix = mix
        self.entries = list(entries) if entries else []
        self.delta_norm_mean = getattr(base, "delta_norm_mean", 2.0)

    def __len__(self):
        return len(self.base) + len(self.entries)

    def __getitem__(self, i):
        if i >= len(self.base):
            rec_idx, tid, k = self.entries[i - len(self.base)]
            r = self.base[rec_idx]; x0, tgt = self.table[int(tid)][k]
        else:
            r = self.base[i]
            if self.mix: return r
            pairs = self.table.get(int(r["triplet_id"]))
            if pairs is None: return r
            x0, tgt = pairs[int(torch.randint(len(pairs), (1,)))]
        p = torch.as_tensor(x0, dtype=r["start_pos"].dtype)
        t = torch.as_tensor(tgt, dtype=r["start_pos"].dtype)
        r["saddle_un_pos"] = p + _mic_disp(t, p, r["cell"])
        r["start_pos"] = p
        r["partner_un_pos"] = p.clone()
        return r


from saddleflow.flow import FlowMatchingConfig, FlowMatchingLoss
from saddleflow.models import EigenmodeHead, GlobalAttn, VelocityHead
from saddleflow.models.time_filmed_backbone import TimeFiLMBackbone
from saddleflow.utils import TrainingConfig, load_uma_backbone, train
from saddleflow.models.uma_o3 import options as uma_o3_options


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # Data. `--subsets` accepts a comma-separated list of subset names, e.g.
    # `--subsets mp20bat,oc22`. Use the convenience flag `--all-subsets` to
    # train on every subset listed in EXPECTED_SHARDS (the full
    # MaterialsSaddles dataset, ~30M triplets, ~640 GiB on disk).
    p.add_argument("--subsets", default="mp20bat",
                   help="Comma-separated MaterialsSaddles subsets to train on "
                        "(any of: lemat, oc20, oc22, mp20bat). Each is auto-"
                        "staged under $SCRATCH/MaterialsSaddles/<subset>/.")
    p.add_argument("--all-subsets", action="store_true",
                   help="Train on the full MaterialsSaddles dataset (all four "
                        "subsets, ~30M triplets total). Overrides --subsets.")
    p.add_argument("--shards-dir", default=None,
                   help="Only valid with a single subset. Override the auto-"
                        "resolved shards directory. When set, HuggingFace "
                        "staging is skipped and the shards are read directly "
                        "from this local directory (use with --split-manifest "
                        "for local non-HF triplet datasets).")
    p.add_argument("--split-manifest", default=None,
                   help="Path to a CSV manifest (columns triplet_index, "
                        "ms_id_R, ..., split) giving the train/val/test split "
                        "for a LOCAL triplet dataset (e.g. the lemat-bulk "
                        "dataset1_split_manifest.csv). Bypasses the HF parquet "
                        "splits. Requires --shards-dir.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--default-task-name", default="omat",
                   help="Used only as fallback when atoms.info['task_name'] is missing.")

    # Optimization.
    p.add_argument("--num-epochs", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=0,
                   help="stop after N optimizer steps (0 = full run); for smoke tests/benchmarks")
    p.add_argument("--bench-output", default=None,
                   help="benchmark run: write throughput and peak GPU memory (rank 0) to this JSON after --max-steps, "
                        "and skip the final checkpoint and test pass")
    p.add_argument("--bench-warmup-steps", type=int, default=0,
                   help="benchmark run: steps before the timing and peak-memory window opens")
    p.add_argument("--batch-size", type=int, default=4,
                   help="Per-process batch size (i.e. per GPU).")
    p.add_argument("--learning-rate", type=float, default=1e-3,
                   help="Head/attn LR. With --unfreeze-uma-last, UMA params get --uma-lr.")
    p.add_argument("--uma-lr", type=float, default=1e-5,
                   help="Discriminative LR for unfrozen UMA blocks.")
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.9999,
                   help="Pick so the EMA half-life ≈ 5–20%% of total optimizer "
                        "steps (Karras-style rule). half_life ≈ ln 2 / (1−decay): "
                        "0.9999 → 6.9k steps, 0.999 → 693, 0.99 → 69. Saturation "
                        "is 1 − decay^N (e.g. 0.9999 at N=44k ≈ 98.8%%) — short "
                        "runs are fine, the earlier 'needs ≥500k steps' note was "
                        "overstated.")
    p.add_argument("--mixed-precision", default="bf16")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every-epochs", type=int, default=1,
                   help="Per-epoch checkpoints land at <output-dir>/checkpoint_epoch_NNNNN. "
                        "On a SLURM time-limit kill or any crash, point --resume-from at "
                        "the latest of these to continue training.")
    p.add_argument("--save-every-steps", type=int, default=0,
                   help="Also save every N optimizer steps to "
                        "<output-dir>/checkpoint_step_NNNNNNNN. Essential for "
                        "multi-day full-dataset runs where a single epoch "
                        "exceeds the SLURM time-limit (otherwise an interrupt "
                        "loses the whole epoch). 0 = disabled.")
    p.add_argument("--val-every-steps", type=int, default=0,
                   help="Also run validation every N optimizer steps (in "
                        "addition to per-epoch val controlled by "
                        "--val-every-epochs). Useful on big-data runs where "
                        "one epoch is many thousand steps — turns the sparse "
                        "3-points-per-3-epochs val curve into a finer-grained "
                        "trajectory. Each call is a full val sweep (≈5 min on "
                        "production hardware), so set it large enough that "
                        "the val cost stays a small fraction of training time. "
                        "0 = disabled.")
    p.add_argument("--resume-from", default=None,
                   help="Path to a checkpoint directory written by a previous run "
                        "(e.g. <prev-output-dir>/checkpoint_epoch_00012). Restores "
                        "model+optimizer+EMA+RNG state and continues from the next "
                        "epoch.")

    # Mode (only mode=1 is implemented; reserved for future training modes).
    p.add_argument("--mode", type=int, default=1)
    p.add_argument("--ts-denoise-sigma", type=float, default=0.0,
                   help="Single-ended TS-denoise objective: x0 = saddle + N(0, sigma^2) "
                        "on mobile atoms, x1 = saddle, no R/P conditioning. 0 = off "
                        "(use the standard midpoint->saddle mode-1 recipe).")
    p.add_argument("--start-override", default=None,
                   help="npz (tids/offsets/pos) of stage-1 PREDICTIONS. Sets both endpoints "
                        "to that geometry so x0 = the prediction: trains a REFINER on the "
                        "actual residual-error distribution of the previous stage.")
    p.add_argument("--saddle-override", default=None,
                   help="npz with tids/offsets/pos: replace each triplet's saddle with a "
                        "reconverged one (MIC-unwrapped to start_pos); splits are filtered "
                        "to triplets present in the file.")
    p.add_argument("--pair-override", default=None,
                   help="npz (tids/offsets/x0/target[/weight]) of (endpoint, Sella-saddle) "
                        "pairs, several per triplet: round-2 retargeting on the model's own "
                        "output distribution. x0 := endpoint, saddle := its Sella target; "
                        "splits are filtered to triplets present in the file.")
    p.add_argument("--pair-override-mix", action="store_true",
                   help="train on the WHOLE training set (fresh path starts) AND the relabelled pair slots, "
                        "instead of letting the pair table replace the dataset -- one model, one stage.")
    p.add_argument("--init-weights", default=None,
                   help="Checkpoint dir to load MODEL WEIGHTS ONLY from (fresh optimizer "
                        "and LR schedule). For pre-train -> fine-tune on a new start dist.")
    p.add_argument("--self-cond-prob", type=float, default=0.0,
                   help="Probability of replacing x0 with the model's own one-shot "
                        "prediction, so it learns to correct its own residual error.")
    p.add_argument("--path-start-prob", type=float, default=0.0,
                   help="Probability that a sample starts from a uniform point on the start->saddle line plus "
                        "N(0, --path-noise-sigma^2) noise (x_1 = saddle); covers the climb from the minimum.")
    p.add_argument("--max-val-records", type=int, default=0,
                   help="Subsample the validation split to at most this many records (0 = use all). The "
                        "validation loop has no batch cap, so a big subset makes it dominate the run: oc20's "
                        "129k val triplets are 2,152 batches, ~12 h over a run's ten validations against ~9 h "
                        "of training. Seeded, so every arm sees the same held-out cases.")
    p.add_argument("--restrict-train-tids", default=None,
                   help="Keep only the listed triplet ids in the TRAINING split. Either one npz/npy path "
                        "(applies to every subset) or per-subset 'oc20=a.npz,oc22=b.npz' -- a subset not named "
                        "keeps its whole split. The file holds a 'tids' array, or is a bare array. Validation "
                        "and test are left untouched so the loss curve stays comparable across arms. Used to "
                        "train on a chosen sub-population, or to mix subsets at a chosen ratio.")
    p.add_argument("--subset-repeat", default=None,
                   help="Oversample small subsets inside ONE epoch, e.g. 'oc22=8,mp20bat=8,oc20=2'. "
                        "Each named subset's TRAIN indices are repeated that many times (unnamed = 1x), "
                        "so a single epoch gives each subset a chosen number of exposures without the "
                        "huge subset (lemat, 92%% of the data) dictating everyone else's. Validation and "
                        "test are never repeated, so loss curves stay comparable across arms.")
    p.add_argument("--task-name-map", default=None,
                   help="Remap UMA task names, e.g. 'oc22=oc20'. uma-m-1p1 has no oc22/oc25 expert and will "
                        "raise KeyError without this; uma-s-1p2 does not need it.")
    p.add_argument("--path-noise-sigma", type=float, default=0.3)
    p.add_argument("--path-noise-sigma-endpoint", type=float, default=None,
                   help="Noise width at the ENDPOINT end of the path (u=0, the reactant/product the Dimer-like "
                        "use case starts from). Defaults to --path-noise-sigma.")
    p.add_argument("--path-noise-sigma-saddle", type=float, default=None,
                   help="Noise width at the SADDLE end of the path (u=1). Defaults to --path-noise-sigma. "
                        "sigma(u) interpolates linearly between the two: equal values reproduce the constant "
                        "tube; endpoint 0 gives a cone with its apex on the minimum, so the perturbation "
                        "direction predicts which saddle is the target instead of being averaged away.")
    p.add_argument("--path-u-power", type=float, default=1.0,
                   help="u = U(0,1)**power along the start->saddle line; >1 biases starts toward the endpoint.")
    p.add_argument("--mixed-start-prob", type=float, default=0.0,
                   help="Probability a TS-denoise sample instead starts from the "
                        "(R+P)/2 midpoint (mixes training and inference distributions).")
    p.add_argument("--loss-type", default="mse", choices=["mse", "huber"])
    p.add_argument("--huber-delta", type=float, default=0.05)
    p.add_argument("--maxd-weight", type=float, default=0.0)
    p.add_argument("--ts-denoise-sigma-rel-lo", type=float, default=0.0,
                   help="adaptive sigma: sigma_i = u*d_i/sqrt(3) with u~U(lo,hi), "
                        "d_i = this sample's midpoint->saddle RMS distance")
    p.add_argument("--ts-denoise-sigma-rel-hi", type=float, default=0.0)
    p.add_argument("--ts-denoise-sigma-max", type=float, default=0.0,
                   help="If > --ts-denoise-sigma, draw sigma per sample from "
                        "U(sigma, sigma_max) to cover the midpoint-distance range.")
    p.add_argument("--delta-endpoint-channels", type=int, default=32)
    p.add_argument("--force-field-channels", type=int, default=32)
    # v7-2a1a: eigenmode auxiliary head (sign-invariant cos² loss against the
    # ground-truth saddle eigenmode). Default 0.1; set to 0 to disable.
    p.add_argument("--eigenmode-aux-weight", type=float, default=0.1,
                   help="Weight on the eigenmode aux loss term. 0 disables the head.")
    # v7-2b: feed UMA-encoded R and P features into the velocity head.
    p.add_argument("--endpoint-features", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="v7-2b: pass UMA(R) and UMA(P) features to the head as "
                        "fixed conditioning. Adds 2 backbone forwards per train "
                        "step (no autograd back into UMA from this path).")
    # v7-3 legacy: feed F_dimer as a per-atom FEATURE input to the head.
    # Default is now 0 (disabled) — v7-4-redesign uses the output-side nudge
    # instead (see --dimer-residual below).
    p.add_argument("--dimer-force-channels", type=int, default=0,
                   help="v7-3 legacy F_dimer feature input. 0 disables. "
                        "Requires --eigenmode-aux-weight > 0.")
    # v7-4-redesign: output-side Dimer nudge: v_actual = v_pred + α · F_dimer.
    p.add_argument("--dimer-residual", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="v7-4-redesign: add a learned-α Dimer-style residual "
                        "F_dimer to the velocity output. Requires "
                        "--eigenmode-aux-weight > 0 AND --inject-force.")
    p.add_argument("--dimer-residual-alpha-init", type=float, default=0.0,
                   help="Initial value of α in v_actual = v_pred + α · F_dimer.")
    # v7-4-redesign: SECOND, frozen-forever UMA copy used solely for force
    # computation. Decouples force quality from drift in the trainable UMA.
    p.add_argument("--frozen-force-backbone", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="v7-4-redesign: instantiate a separate frozen UMA copy "
                        "and compute forces from it (instead of from the "
                        "trainable backbone whose features have drifted).")

    # Architecture knobs (v6 defaults).
    p.add_argument("--backbone", default="uma-s-1p2")
    p.add_argument("--attn-layers", type=int, default=0)
    p.add_argument("--attn-heads", type=int, default=8)
    p.add_argument("--head-depth", type=int, default=3)
    p.add_argument("--unfreeze-uma-last", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--unfreeze-uma-last2", action=argparse.BooleanOptionalAction, default=True)
    # v7-5: full unfreeze of all 4 UMA backbone blocks (overrides --unfreeze-uma-last/last2).
    p.add_argument("--truncate-blocks", type=int, default=0,
                   help="Keep only the FIRST N message-passing blocks of the pretrained backbone "
                        "(0 = keep all). Tests whether a large receptive field is needed at all, "
                        "while PRESERVING pretraining -- unlike --backbone-shape, which must "
                        "re-initialise. Cost is ~linear in blocks, so N=2 of 10 is ~5x cheaper.")
    p.add_argument("--grad-accum-steps", type=int, default=1,
                   help="Micro-batches per optimizer step. Lets a small node count hold the same "
                        "GLOBAL batch (e.g. 8 nodes x 8/GPU x accum 2 = 128, matching 16 nodes x 8). "
                        "NOTE the LR scheduler ticks once per MICRO-step per rank, so warmup and "
                        "total steps scale by world_size * accum -- set --warmup-steps accordingly.")
    p.add_argument("--backbone-shape", default=None,
                   help="Train a RANDOMLY-INITIALISED backbone with this shape instead of loading "
                        "pretrained UMA, e.g. 'layers=2,lmax=6,mmax=4,channels=256,experts=8'. "
                        "Omitted keys keep the uma-m-1p1 value (10/4/2/128/32). Discards pretraining.")
    p.add_argument("--random-init", action="store_true",
                   help="Keep the pretrained backbone's exact shape but re-initialise its weights. "
                        "The control that makes --backbone-shape interpretable: it separates "
                        "'depth/width changed' from 'pretraining was thrown away'.")
    p.add_argument("--unfreeze-uma-all", action=argparse.BooleanOptionalAction, default=False,
                   help="v7-5: unfreeze ALL backbone blocks (not just last 2). "
                        "Overrides --unfreeze-uma-last/last2; all blocks land in "
                        "the uma_unfrozen LR group at --uma-lr.")
    p.add_argument("--early-time-film", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--early-time-film-blocks", default="-2,-1",
                   help="Block indices (negative or positive) where time-FiLM is "
                        "injected. v7-5 uses '0,1,2,3' for time-FiLM at every block.")
    # v7-5: multi-layer feature stacks for X_T (trainable backbone) and R/P
    # endpoints (frozen UMA copy). Comma-separated block indices, or empty
    # string to disable. v7-5 default: --multi-layer-xt 0,1,2,3 and
    # --multi-layer-endpoint 0,1,2 (skip block 3 because UMA's energy head
    # only supervises l=0 of block 3).
    p.add_argument("--multi-layer-xt", default="",
                   help="Trainable-backbone block indices to stack as multi-layer "
                        "X_T features fed to the heads + DimerAlphaMLP. Empty "
                        "string = single-layer (v7-4 behaviour).")
    p.add_argument("--multi-layer-endpoint", default="",
                   help="Frozen-UMA block indices to stack per side for R/P "
                        "endpoint features. Empty string = single-layer.")
    # v7-5: CoM-symmetric MSE — also strip per-system CoM from v_target.
    p.add_argument("--com-symmetric-loss", action=argparse.BooleanOptionalAction, default=False,
                   help="v7-5: also subtract per-system CoM (over mobile atoms, "
                        "skipping systems with frozen atoms) from v_target before "
                        "MSE. Symmetrizes the v7-4 audit-flagged inconsistency.")
    # v7-6: PBC-correct convergent v_target with hybrid schedule.
    p.add_argument("--xt-target-correction", action=argparse.BooleanOptionalAction, default=False,
                   help="v7-6: replace the straight-line constant velocity target "
                        "with v_target = (saddle − x_t)/(1 − t), unwrapped, for t ≤ 1 − t_floor "
                        "(off-line-corrected, convergent vector field), AND keep the "
                        "v7-5 constant target with no perturbation for t > 1 − t_floor "
                        "(near-saddle on-line regime). Pair with --xt-perturb-sigma > 0 "
                        "so the model actually trains on off-line points.")
    p.add_argument("--xt-target-correction-t-floor", type=float, default=0.1,
                   help="v7-6: schedule split / denominator floor for the corrected "
                        "v_target. (1−t) is guaranteed ≥ t_floor where the corrected "
                        "target applies, bounding its magnitude. Default 0.1 → "
                        "max ‖v_target‖ ≈ σ·√3 / 0.1 ≈ 3× line-velocity scale for σ=0.05 Å.")
    p.add_argument("--inject-force", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force-residual", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--xt-perturb-sigma", type=float, default=0.0)
    # v7-4: backbone-level force-FiLM is now OFF by default. Forces are still
    # used: (a) injected at the velocity / eigenmode heads via force_field_channels,
    # (b) used to compute F_dimer for the output-side Dimer residual. We just
    # don't perturb the unfrozen UMA blocks' inputs with force-FiLM, since
    # those blocks weren't pretrained to receive that signal and the head-level
    # injection already gives the model access to F.
    p.add_argument("--force-film", action=argparse.BooleanOptionalAction, default=False)
    # Mover starts (FlowMatchingConfig.mover_*): noise on a set of mobile atoms, optionally flagged to the network.
    p.add_argument("--mover-start-prob", type=float, default=0.0)
    p.add_argument("--mover-sigma", type=float, default=0.3)
    p.add_argument("--mover-thresh", type=float, default=0.5,
                   help="mover starts: atoms moving more than this (A) from start to saddle, plus the most-moving one")
    p.add_argument("--mover-thresh-max", type=float, default=0.0,
                   help="mover starts: draw the threshold per example from U(0, this) (A); 0 = the fixed --mover-thresh")
    p.add_argument("--mover-all-prob", type=float, default=0.0,
                   help="mover starts: share whose set is every mobile atom")
    p.add_argument("--mover-ball-prob", type=float, default=0.0,
                   help="mover starts: share whose set is the mobile atoms within a random radius of the most-moving atom")
    p.add_argument("--mover-ball-rmin", type=float, default=3.0, help="ball sets: smallest radius (A)")
    p.add_argument("--mover-ball-rmax", type=float, default=5.0, help="ball sets: largest radius (A)")
    p.add_argument("--mover-u0-prob", type=float, default=1.0,
                   help="mover starts: share at the start (u = 0); the rest on the start -> saddle line, u ~ U(0, 1)")
    p.add_argument("--inject-flag", action="store_true",
                   help="flag the mover set through TimeFiLMBackbone's per-atom flag input (needs --early-time-film)")
    p.add_argument("--parity-even", action="store_true",
                   help="W2 = 0 in every m > 0 SO(2) layer of the backbone, kept at zero in training: mirror-equivariant "
                        "by construction (saddleflow.utils.parity)")
    p.add_argument("--conv-layer-separation", action="store_true",
                   help="keep every backbone weight but combine each block's two SO(2) convolutions so that every "
                        "edge message keeps only its mirror-commuting part: mirror-equivariant by construction, no new "
                        "parameters (saddleflow.models.conv_layer_separation; built by TimeFiLMBackbone, needs "
                        "--early-time-film). Excludes --parity-even")
    # Soft-mode condition (saddleflow.flow.soft_modes), as in examples/Al_adatom/train.py: a per-atom field through a
    # zero-initialised HintFiLM before every time-FiLM block. A record whose start has modes in --soft-modes
    # (examples/MaterialsSaddles/soft_modes.py writes them, keyed by the endpoint's ms_id) trains with its start ->
    # saddle displacement projected onto the k softest modes; the rest, and a --soft-condition-drop-prob share, with
    # the zero field. The new layers train with the head (--learning-rate).
    p.add_argument("--soft-modes", nargs="+", default=None,
                   help="soft-mode condition: .npz chunks or directories of them (soft_modes.py); off when not given")
    p.add_argument("--soft-condition-k", type=int, default=4, help="softest modes the condition is projected onto")
    p.add_argument("--soft-condition-radius", type=float, default=None,
                   help="local soft modes within this radius (A) of the most-moving atom; default: global modes")
    p.add_argument("--soft-condition-tilt", type=float, default=0.0, help="cone of the training condition (degrees)")
    p.add_argument("--soft-condition-drop-prob", type=float, default=0.2,
                   help="share of records with modes trained with the zero field anyway")
    p.add_argument("--soft-condition-fraction", type=float, default=1.0,
                   help="keep the modes of only this share of the minima (a fixed, seeded subset by ms_id); the rest "
                        "train with the zero field on every visit, as when modes are affordable for only part of a "
                        "large dataset. Not the same as --soft-condition-drop-prob, which is redrawn on every visit")
    p.add_argument("--soft-condition-subset-seed", type=int, default=0, help="seed of the --soft-condition-fraction subset")
    # uma_o3 (saddleflow.models.uma_o3.options). Excludes --conv-layer-separation and --parity-even. Starts from the
    # release given with --init-weights, or without it from the pretrained --backbone (base UMA-M, as FM1 started:
    # the start applies to the backbone, the time-FiLM and head start fresh)
    uma_o3_options.add_arguments(p)
    p.add_argument("--align-com", action="store_true",
                   help="systems without fixed atoms: remove the saddle's and partner's rigid drift from the start")

    # Train/val/test split — uses the official parquet splits shipped with the
    # HuggingFace dataset. No client-side random splitting.
    p.add_argument("--val-every-epochs", type=int, default=1)

    # Quick test: restrict to first N triplets (debug / benchmark only).
    p.add_argument("--limit-triplets", type=int, default=0,
                   help="If > 0, restrict the dataset to the first N triplets (debug only).")

    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve subset list (CLI accepts a comma-list or --all-subsets).
    if args.all_subsets:
        subsets = list(ALL_SUBSETS)
    else:
        subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
        if not subsets:
            raise SystemExit("--subsets is empty; pass --all-subsets or e.g. --subsets mp20bat")
    print(f"[train] subsets: {subsets}")
    if args.shards_dir is not None and len(subsets) > 1:
        raise SystemExit("--shards-dir is only valid with a single subset.")

    # Stage every requested subset under $SCRATCH/MaterialsSaddles/<subset>/.
    # Only the global main process touches the network/filesystem; others wait.
    from accelerate import PartialState
    state = PartialState()
    if args.split_manifest is not None and args.shards_dir is None:
        raise SystemExit("--split-manifest requires --shards-dir (local dataset).")
    if args.shards_dir is not None:
        # Local dataset: shards are already on disk, no HuggingFace staging.
        staged = {subsets[0]: Path(args.shards_dir)}
        print(f"[train] local shards: {subsets[0]} → {args.shards_dir} "
              f"(HF staging skipped)")
    else:
        staged = ensure_subsets(subsets, accelerator_state=state)

    # Build one MaterialsSaddlesDataset per subset, then concat. Each subset has
    # its own splits (parquet) and its own dataset-wide triplet_id ordering, so
    # we accumulate record indices with the per-subset record offset baked in.
    from torch.utils.data import ConcatDataset, Subset
    _START_TABLE = {}
    if args.start_override is not None:
        import numpy as _np2
        _z2 = _np2.load(args.start_override)
        _t2, _o2, _p2 = _z2["tids"], _z2["offsets"], _z2["pos"]
        for _k2, _tid2 in enumerate(_t2.tolist()):
            _START_TABLE[int(_tid2)] = _p2[_o2[_k2]:_o2[_k2 + 1]]
        print(f"[train] start-override: {len(_START_TABLE)} stage-1 predictions loaded")
    _PAIR_TABLE = {}; _PAIR_ENTRIES = []
    if args.pair_override is not None:
        import numpy as _np3
        _z3 = _np3.load(args.pair_override)
        _t3, _o3, _x3, _s3 = _z3["tids"], _z3["offsets"], _z3["x0"], _z3["target"]
        _w3 = _z3["weight"] if "weight" in _z3.files else _np3.ones(len(_t3), int)
        for _k3, _tid3 in enumerate(_t3.tolist()):
            _pair = (_x3[_o3[_k3]:_o3[_k3 + 1]], _s3[_o3[_k3]:_o3[_k3 + 1]])
            _PAIR_TABLE.setdefault(int(_tid3), []).extend([_pair] * int(max(1, _w3[_k3])))
        print(f"[train] pair-override: {len(_t3)} (endpoint, Sella-target) pairs over "
              f"{len(_PAIR_TABLE)} triplets ({sum(len(v) for v in _PAIR_TABLE.values())} weighted entries)")
    _RESTRICT_TIDS = {}          # subset -> set of tids; the key None applies to every subset
    if args.restrict_train_tids is not None:
        import numpy as _np4
        def _load_tids(_path):
            _z4 = _np4.load(_path)
            _arr4 = _z4["tids"] if hasattr(_z4, "files") else _z4
            return set(int(_t4) for _t4 in _np4.asarray(_arr4).ravel().tolist())
        _spec = str(args.restrict_train_tids)
        if "=" in _spec:
            for _part in _spec.split(","):
                _k4, _, _v4 = _part.strip().partition("=")
                if not _k4 or not _v4:
                    raise ValueError(f"bad --restrict-train-tids entry {_part!r}, expected SUBSET=PATH")
                _RESTRICT_TIDS[_k4.strip()] = _load_tids(_v4.strip())
        else:
            _RESTRICT_TIDS[None] = _load_tids(_spec)
        for _k4, _v4 in _RESTRICT_TIDS.items():
            print(f"[train] restrict-train-tids[{_k4 or 'all subsets'}]: {len(_v4)} triplet ids kept for training")
    _OVERRIDE_TABLE, _OVERRIDE_TIDS = {}, set()
    if args.saddle_override is not None:
        import numpy as _np
        _z = _np.load(args.saddle_override)
        _t, _o, _p = _z["tids"], _z["offsets"], _z["pos"]
        for _k, _tid in enumerate(_t.tolist()):
            _OVERRIDE_TABLE[int(_tid)] = _p[_o[_k]:_o[_k + 1]]
        _OVERRIDE_TIDS = set(_OVERRIDE_TABLE)
        print(f"[train] saddle-override: {len(_OVERRIDE_TABLE)} reconverged saddles loaded")

    per_subset_datasets: list[MaterialsSaddlesDataset] = []
    per_subset_offsets: list[int] = []
    train_idxs: list[int] = []
    val_idxs: list[int] = []
    test_idxs: list[int] = []
    delta_norm_means: list[tuple[float, int]] = []  # (mean, weight=#triplets)

    # Per-subset mean‖Δ‖ is loaded from $SCRATCH/MaterialsSaddles/
    # dataset_stats_<subset>.json — a canonical scratch location precomputed
    # once via `python -m saddleflow.data.precompute_stats` (or similar). All
    # ranks read the file directly from Lustre — no compute, no broadcast, no
    # barrier dance. delta_norm_mean is purely informational (not used by the
    # loss); using stale-by-days values is fine.
    from pathlib import Path as _Path
    canonical_stats_root = _Path(os.environ.get(
        "SADDLEFLOW_MATERIALS_SADDLES_ROOT", str(materials_saddles_root()),
    ))

    offset = 0
    for s in subsets:
        sdir = args.shards_dir if args.shards_dir is not None else str(staged[s])
        # Prefer the canonical scratch stats; fall back to the per-run OUT_DIR
        # only for backward compat with older flows.
        canonical_stats_path = canonical_stats_root / f"dataset_stats_{s}.json"
        if canonical_stats_path.is_file():
            stats_path_for_ds = str(canonical_stats_path)
        else:
            stats_path_for_ds = str(out_dir / f"dataset_stats_{s}.json")
        ds = MaterialsSaddlesDataset(
            sdir,
            default_task_name=args.default_task_name,
            stats_cache=stats_path_for_ds,
            task_name_map=_parse_task_map(args.task_name_map),
            align_com=bool(args.align_com),
        )
        if args.shards_dir is None and list(ds.shards) != subset_shards(s):
            raise SystemExit(f"[train] {s}: dataset file order differs from data_prep.subset_shards; "
                             f"the split tids would point at the wrong triplets")
        print(f"[train] {s}: {len(ds)} records ({ds.num_triplets} triplets × 2 sides), "
              f"across {len(ds.shards)} shards  ⟨‖Δ‖⟩={ds.delta_norm_mean:.3f} Å"
              if ds.delta_norm_mean is not None else
              f"[train] {s}: {len(ds)} records ({ds.num_triplets} triplets × 2 sides), "
              f"across {len(ds.shards)} shards  ⟨‖Δ‖⟩=N/A")
        # Sanity: if no canonical stats yet, fall back to a constant (purely
        # informational; not in any loss path). Run
        #   python -c "from saddleflow.data import MaterialsSaddlesDataset; \
        #              for s in ('lemat','oc20','oc22','mp20bat'): \
        #                  MaterialsSaddlesDataset(f'$SCRATCH/MaterialsSaddles/{s}').compute_stats(\
        #                      stats_cache=f'$SCRATCH/MaterialsSaddles/dataset_stats_{s}.json', sample=512)"
        # outside the multi-rank launch to populate them properly.
        if ds.delta_norm_mean is None:
            ds.delta_norm_mean = 2.0  # rough cross-subset mean; not used by loss
        delta_norm_means.append((float(ds.delta_norm_mean), ds.num_triplets))

        if args.split_manifest is not None:
            train_tids, val_tids, test_tids = load_local_triplet_splits(
                sdir, args.split_manifest, accelerator_state=state,
            )
        else:
            train_tids, val_tids, test_tids = load_official_splits(
                s, accelerator_state=state,
            )
        if args.limit_triplets > 0:
            n = args.limit_triplets
            train_tids = train_tids[:n]
            val_tids   = val_tids[:max(1, n // 20)]
            test_tids  = test_tids[:max(1, n // 20)]
            print(f"[train] {s}: --limit-triplets {n} → "
                  f"train={len(train_tids)} val={len(val_tids)} test={len(test_tids)}")

        _keep4 = _RESTRICT_TIDS.get(s, _RESTRICT_TIDS.get(None))
        if _keep4 is not None:
            _n0 = len(train_tids)
            train_tids = [t for t in train_tids if int(t) in _keep4]
            print(f"[train] {s}: --restrict-train-tids -> train={len(train_tids)} of {_n0}")

        if args.saddle_override is not None or args.pair_override is not None:
            _keep = _OVERRIDE_TIDS if args.saddle_override is not None else (
                None if args.pair_override_mix else set(_PAIR_TABLE))
            if _keep is not None:
                train_tids = [t for t in train_tids if int(t) in _keep]
                val_tids   = [t for t in val_tids   if int(t) in _keep]
                test_tids  = [t for t in test_tids  if int(t) in _keep]
            print(f"[train] {s}: saddle-override -> train={len(train_tids)} "
                  f"val={len(val_tids)} test={len(test_tids)}")
        _rep = 1
        if args.subset_repeat:
            for _tok in args.subset_repeat.split(","):
                if "=" in _tok and _tok.split("=", 1)[0].strip() == s:
                    _rep = max(1, int(_tok.split("=", 1)[1]))
        _base_idxs = sorted([offset + 2*t for t in train_tids]
                            + [offset + 2*t + 1 for t in train_tids])
        train_idxs += _base_idxs * _rep
        if _rep > 1:
            print(f"[train] {s}: --subset-repeat {_rep}x -> {len(_base_idxs)} -> "
                  f"{len(_base_idxs) * _rep} train slots")
        if args.pair_override is not None:   # one training slot per weighted pair (see _PairOverrideDataset)
            # A tid can be in the split without being in the pair table when --saddle-override is also given
            # (the split filter then keeps the override's tids, which are a much larger set): skip those.
            for t in train_tids:
                _pl = _PAIR_TABLE.get(int(t))
                if not _pl: continue
                for k in range(len(_pl)):
                    _PAIR_ENTRIES.append((offset + 2 * int(t) + (k % 2), int(t), k))
        val_idxs   += sorted([offset + 2*t for t in val_tids]
                             + [offset + 2*t + 1 for t in val_tids])
        test_idxs  += sorted([offset + 2*t for t in test_tids]
                             + [offset + 2*t + 1 for t in test_tids])
        per_subset_datasets.append(ds)
        per_subset_offsets.append(offset)
        offset += len(ds)

    dataset_full = (per_subset_datasets[0] if len(per_subset_datasets) == 1
                    else ConcatDataset(per_subset_datasets))
    # Weighted mean‖Δ‖ across subsets — used downstream as a global scaling cue.
    total_weight = sum(w for _, w in delta_norm_means)
    weighted_delta_norm = sum(m * w for m, w in delta_norm_means) / max(1, total_weight)
    setattr(dataset_full, "delta_norm_mean", weighted_delta_norm)
    if args.saddle_override is not None:
        dataset_full = _SaddleOverrideDataset(dataset_full, _OVERRIDE_TABLE)
    if args.start_override is not None:
        dataset_full = _StartOverrideDataset(dataset_full, _START_TABLE)
        setattr(dataset_full, "delta_norm_mean", weighted_delta_norm)
    if args.pair_override is not None:
        _n_base = len(dataset_full)
        dataset_full = _PairOverrideDataset(dataset_full, _PAIR_TABLE, _PAIR_ENTRIES,
                                            mix=args.pair_override_mix)
        setattr(dataset_full, "delta_norm_mean", weighted_delta_norm)
        _pair_idxs = [_n_base + j for j in range(len(_PAIR_ENTRIES))]
        if args.pair_override_mix:
            train_idxs = train_idxs + _pair_idxs
            print(f"[train] pair-override MIX: {len(train_idxs)} slots = {len(train_idxs)-len(_pair_idxs)} normal "
                  f"records (fresh path starts, whole training set) + {len(_pair_idxs)} relabelled pair slots")
        else:
            train_idxs = _pair_idxs
            print(f"[train] pair-override: train split expanded to {len(train_idxs)} slots = one per weighted pair "
                  f"(was {2 * len(_PAIR_TABLE)} record visits with a random within-triplet draw)")
    if state.is_main_process:
        (out_dir / "dataset_stats.json").write_text(json.dumps({
            "delta_norm_mean": weighted_delta_norm,
            "per_subset": [{"subset": s, "delta_norm_mean": m, "num_triplets": w}
                           for s, (m, w) in zip(subsets, delta_norm_means)],
            "total_records": offset,
        }, indent=2))
    print(f"[train] combined: {offset} records, weighted ⟨‖Δ‖⟩ = {weighted_delta_norm:.3f} Å")

    train_dataset = Subset(dataset_full, train_idxs)
    if args.max_val_records > 0 and len(val_idxs) > args.max_val_records:
        import numpy as _np5
        _n5 = len(val_idxs)
        val_idxs = sorted(int(i) for i in _np5.random.default_rng(12345).choice(
            _np5.asarray(val_idxs), args.max_val_records, replace=False))
        print(f"[train] --max-val-records: validation subsampled {_n5} -> {len(val_idxs)} records")
    if args.max_val_records > 0 and len(test_idxs) > args.max_val_records:
        # training.py runs one FULL pass over the test split after the final checkpoint (utils/training.py
        # ~line 459). It is a diagnostic loss we never use -- models are scored by the Sella protocol -- and
        # on a mixed oc20+oc22 run it is 275,442 records, ~1 h holding 16 nodes after the run is finished.
        import numpy as _np6
        _n6 = len(test_idxs)
        test_idxs = sorted(int(i) for i in _np6.random.default_rng(12345).choice(
            _np6.asarray(test_idxs), args.max_val_records, replace=False))
        print(f"[train] --max-val-records: test split subsampled {_n6} -> {len(test_idxs)} records")
    val_dataset   = Subset(dataset_full, val_idxs) if val_idxs else None
    test_dataset  = Subset(dataset_full, test_idxs) if test_idxs else None
    train_dataset.delta_norm_mean = weighted_delta_norm
    if val_dataset is not None:
        val_dataset.delta_norm_mean = weighted_delta_norm
    if test_dataset is not None:
        test_dataset.delta_norm_mean = weighted_delta_norm
    print(f"[train] split sizes: train={len(train_idxs):,} val={len(val_idxs):,} "
          f"test={len(test_idxs):,}")
    soft = args.soft_modes is not None
    if soft:
        # Every split gets the field (the loss reads it from every record when the backbone takes one); starts with
        # no stored modes (e.g. the test split) get the zero field.
        from saddleflow.flow.soft_modes import SoftConditionDataset, SoftModeStore
        store = SoftModeStore(args.soft_modes)
        if not 0.0 < args.soft_condition_fraction <= 1.0:
            raise SystemExit("--soft-condition-fraction must lie in (0, 1]")
        if args.soft_condition_fraction < 1.0:
            import numpy as np
            keys = sorted(store.index)
            n_keep = round(args.soft_condition_fraction * len(keys))
            order = np.random.default_rng(args.soft_condition_subset_seed).permutation(len(keys))[:n_keep]
            store.index = {keys[i]: store.index[keys[i]] for i in sorted(order)}
            print(f"[train] soft-mode condition on a fixed {args.soft_condition_fraction:.0%} of the minima: "
                  f"{len(store.index):,} of {len(keys):,} (seed {args.soft_condition_subset_seed})")
        wrap = lambda d: None if d is None else SoftConditionDataset(
            d, store, k=args.soft_condition_k, tilt_deg=args.soft_condition_tilt,
            drop_prob=args.soft_condition_drop_prob, radius=args.soft_condition_radius)
        train_dataset, val_dataset, test_dataset = wrap(train_dataset), wrap(val_dataset), wrap(test_dataset)
        print(f"[train] soft-mode condition: {len(store):,} minima with modes; k {args.soft_condition_k}, "
              f"{'global' if args.soft_condition_radius is None else f'local r {args.soft_condition_radius} A'}, "
              f"tilt {args.soft_condition_tilt} deg, drop {args.soft_condition_drop_prob}")
    # ------------------------------------------------------------------------

    print(f"[train] mode 1 — product-conditional (v6 default architecture)")
    print(f"[train] delta_endpoint_channels={args.delta_endpoint_channels}  "
          f"force_field_channels={args.force_field_channels}")

    pseudo = args.pseudo_channels > 0
    o3_cfg = None
    switches = uma_o3_options.switches(args)
    if pseudo:
        for _flag, _on in (("--conv-layer-separation", args.conv_layer_separation),
                           ("--parity-even", args.parity_even), ("--backbone-shape", bool(args.backbone_shape)),
                           ("--random-init", args.random_init), ("--truncate-blocks", bool(args.truncate_blocks)),
                           ("--inject-force", args.inject_force), ("--no-early-time-film", not args.early_time_film)):
            if _on:
                raise SystemExit(f"--pseudo-channels does not combine with {_flag}")
        if not args.unfreeze_uma_all:
            raise SystemExit("--pseudo-channels needs --unfreeze-uma-all: the pseudo weights of a frozen block never train")
        _init = Path(args.init_weights) if args.init_weights else None
        if _init is None:
            # the pretrained --backbone itself (base UMA-M): its checkpoint's settings, also when resuming
            from saddleflow.utils.backbone import uma_backbone_config
            _init_cfg = {"backbone_name": args.backbone, "backbone": uma_backbone_config(args.backbone)}
        else:
            if not (_init / "config.json").is_file() or not (_init / "model.safetensors").is_file():
                raise SystemExit("--pseudo-channels with --init-weights needs a release directory with config.json "
                                 "and model.safetensors (e.g. FM1 or FM2): its backbone settings build the uma_o3 "
                                 "backbone, also when resuming; leave --init-weights out to start from --backbone")
            _init_cfg = json.loads((_init / "config.json").read_text())
            if _init_cfg.get("backbone_name") != args.backbone:
                raise SystemExit(f"--init-weights is a {_init_cfg.get('backbone_name')} model, "
                                 f"--backbone {args.backbone}")
        from saddleflow.models.uma_o3.escn_moe import eSCNMDMoeBackbone as O3Backbone
        from saddleflow.models.uma_o3.from_stock import o3_backbone_config
        from saddleflow.pretrained import _INFERENCE_OVERRIDES
        o3_cfg = {**o3_backbone_config(_init_cfg["backbone"], args.pseudo_channels, args.pseudo_hidden_channels,
                                       args.pseudo_num_experts), **switches}
        # the settings the stock backbone gets from fairchem's inference path (load_uma_backbone), as in the Al
        # fine-tune and SaddleFlow.from_pretrained
        raw_backbone = O3Backbone(**{**o3_cfg, **_INFERENCE_OVERRIDES}).to(args.device)
        for _p in raw_backbone.parameters():
            _p.requires_grad_(False)
        raw_backbone.eval()
        if args.unfreeze_uma_last:
            for _p in raw_backbone.blocks[-1].parameters():
                _p.requires_grad_(True)
        print(f"[train] {uma_o3_options.describe(args)}; {args.backbone} settings from "
              f"{_init or 'its pretrained checkpoint'}")
    elif args.backbone_shape:
        from saddleflow.utils.backbone import build_uma_backbone_custom
        _dl = sorted({(args.task_name_map or {}).get(x, x) for x in (args.subsets or ["oc22"])}) \
            if isinstance(getattr(args, "task_name_map", None), dict) else None
        print(f"[train] CUSTOM backbone shape {args.backbone_shape!r} (random init, no pretraining)")
        raw_backbone = build_uma_backbone_custom(
            args.backbone_shape, dataset_list=_dl, device=args.device)
    else:
        print(f"[train] loading backbone {args.backbone!r} onto {args.device}")
        raw_backbone = load_uma_backbone(
            args.backbone, device=args.device, freeze=True, eval_mode=True,
            unfreeze_last_block=args.unfreeze_uma_last,
        )
        if args.truncate_blocks and args.truncate_blocks < len(raw_backbone.blocks):
            import torch.nn as _tnn
            _keep = int(args.truncate_blocks); _was = len(raw_backbone.blocks)
            raw_backbone.blocks = _tnn.ModuleList(list(raw_backbone.blocks)[:_keep])
            if hasattr(raw_backbone, "num_layers"):
                raw_backbone.num_layers = _keep
            print(f"[train] --truncate-blocks: kept first {_keep} of {_was} blocks "
                  f"(pretrained weights preserved); receptive field ~{_keep * 6} A")
        if args.random_init:
            import torch.nn as _nn
            _n = 0
            for _m in raw_backbone.modules():
                if hasattr(_m, "reset_parameters"):
                    _m.reset_parameters(); _n += 1
            for _p in raw_backbone.parameters():
                _p.requires_grad_(True)
            print(f"[train] --random-init: re-initialised {_n} submodules "
                  f"(pretrained weights discarded; shape unchanged)")
    if args.unfreeze_uma_last2 and len(raw_backbone.blocks) >= 2:
        for p in raw_backbone.blocks[-2].parameters():
            p.requires_grad_(True)
    elif args.unfreeze_uma_last2:
        # 1-block backbones (--backbone-shape layers=1) have no blocks[-2]; blocks[-1] already
        # covers the whole stack, so this is a no-op rather than an IndexError.
        print("[train] --unfreeze-uma-last2 skipped: backbone has only "
              f"{len(raw_backbone.blocks)} block(s)")
    # v7-5: full unfreeze (all 4 blocks). Overrides last/last2 — they're the
    # default-True trailing flags, so we just unfreeze the rest here.
    if args.unfreeze_uma_all:
        n_blocks = len(raw_backbone.blocks)
        for bi in range(n_blocks):
            for p in raw_backbone.blocks[bi].parameters():
                p.requires_grad_(True)
        print(f"[train] v7-5: --unfreeze-uma-all → all {n_blocks} backbone "
              f"blocks unfrozen (LR controlled by --uma-lr={args.uma_lr})")
    if pseudo:
        # the pseudo experts' own router (--pseudo-num-experts K > 0) is new and outside the blocks
        from saddleflow.models.uma_o3.from_stock import unfreeze_pseudo_router
        _router = unfreeze_pseudo_router(raw_backbone)
        if _router:
            print(f"[train] uma_o3: pseudo router trainable ({len(_router)} tensors)")
    sc, lmax = raw_backbone.sphere_channels, raw_backbone.lmax

    if args.conv_layer_separation and args.parity_even:
        raise SystemExit("--conv-layer-separation keeps W2 and --parity-even zeroes it: use one of them")
    if args.early_time_film:
        inject_idx = [int(x) for x in args.early_time_film_blocks.split(",")]
        backbone = TimeFiLMBackbone(
            raw_backbone, inject_block_indices=inject_idx,
            inject_force=args.force_film, inject_flag=args.inject_flag, inject_hint=soft,
            conv_layer_separation=args.conv_layer_separation, pseudo_film_l0=args.pseudo_film_l0,
        ).to(args.device)
        from saddleflow.models.conv_layer_separation import check_mode
        print(f"[train] backbone wrapped with TimeFiLMBackbone — time-FiLM "
              f"at blocks {inject_idx}  force_film={args.force_film}  "
              f"mode={check_mode(backbone, args.conv_layer_separation)}")
    else:
        if args.force_film or args.inject_flag or args.conv_layer_separation or soft:
            raise SystemExit("--force-film, --inject-flag, --conv-layer-separation and --soft-modes require "
                             "--early-time-film")
        backbone = raw_backbone

    if args.parity_even:
        from saddleflow.utils.parity import enforce_parity_even
        enforce_parity_even(raw_backbone)

    attn = GlobalAttn(sphere_channels=sc, lmax=lmax,
                       num_heads=args.attn_heads, num_layers=args.attn_layers).to(args.device)
    head_delta_C = args.delta_endpoint_channels if args.mode == 1 else 0
    head_force_C = args.force_field_channels if (args.mode == 1 and args.inject_force) else 0
    head_dimer_C = args.dimer_force_channels if (
        args.mode == 1 and args.inject_force and args.eigenmode_aux_weight > 0
    ) else 0
    if args.dimer_force_channels > 0 and args.eigenmode_aux_weight <= 0:
        raise SystemExit("--dimer-force-channels > 0 requires --eigenmode-aux-weight > 0")
    if args.dimer_force_channels > 0 and not args.inject_force:
        raise SystemExit("--dimer-force-channels > 0 requires --inject-force")
    # v7-5: parse multi-layer index lists. Empty string ⇒ disabled (= v7-4).
    multi_layer_xt = (
        [int(s) for s in args.multi_layer_xt.split(",")] if args.multi_layer_xt else None
    )
    multi_layer_endpoint = (
        [int(s) for s in args.multi_layer_endpoint.split(",")]
        if args.multi_layer_endpoint else None
    )
    x_input_factor = len(multi_layer_xt) if multi_layer_xt is not None else 1
    n_ep_layers = len(multi_layer_endpoint) if multi_layer_endpoint is not None else 1
    head = VelocityHead(
        sphere_channels=sc, input_lmax=lmax, depth=args.head_depth,
        delta_endpoint_channels=head_delta_C,
        force_field_channels=head_force_C,
        force_residual=args.force_residual,
        endpoint_features_enabled=(args.mode == 1 and args.endpoint_features),
        dimer_force_channels=head_dimer_C,
        x_input_channel_factor=x_input_factor,
        endpoint_n_layers_per_side=n_ep_layers,
        head_pseudo=args.head_pseudo, pseudo_channels=args.pseudo_channels,
        pseudo_scalar_act=args.pseudo_scalar_act,
    ).to(args.device)
    if args.force_residual and not args.inject_force:
        raise SystemExit("--force-residual requires --inject-force")

    force_head = None
    force_tasks = None
    if head_force_C > 0:
        from saddleflow.utils.forces import load_uma_force_head
        force_head, force_tasks = load_uma_force_head(args.backbone, device=args.device)
        print(f"[train] inject_force=True — loaded UMA force head (frozen, eval, stress off)")

    # v7-4-redesign: a SECOND, fully-frozen UMA backbone for force computation.
    # Forces fed to the velocity head + used for F_dimer come from THIS frozen
    # copy regardless of how the trainable backbone drifts during training.
    frozen_force_backbone = None
    if args.frozen_force_backbone and head_force_C > 0:
        frozen_force_backbone = load_uma_backbone(
            args.backbone, device=args.device, freeze=True, eval_mode=True,
            unfreeze_last_block=False,
        )
        # Explicit per-rank device placement: this module is intentionally
        # NOT a registered submodule of FlowMatchingLoss (kept in a list to
        # avoid duplicating it into checkpoints), so accelerate's
        # `prepare(loss_module)` will not move it. Each rank must place its
        # own frozen copy on its own GPU before the first forward.
        frozen_force_backbone = frozen_force_backbone.to(args.device)
        for p in frozen_force_backbone.parameters():
            p.requires_grad_(False)
        frozen_force_backbone.eval()
        n_fzn = sum(p.numel() for p in frozen_force_backbone.parameters())
        print(f"[train] v7-4-redesign: SECOND frozen UMA copy loaded for force "
              f"computation ({n_fzn:,} params, all frozen) on device={args.device}")

    # v7-2a1a / v7-3 / v7-4: build the eigenmode head when the aux loss weight > 0.
    # In v7-3 / v7-4 this head ALSO drives F_dimer computation in `FlowMatchingLoss`.
    # v7-4-redesign: EigenmodeHead is now a `VelocityHead` subclass — same
    # architecture, separate weights. It sees the SAME conditioning as the
    # velocity head (delta_R/delta_P, real UMA force from frozen copy,
    # UMA(R)/UMA(P) features, time-FiLM, depth-3 trunk) so the eigenmode
    # predictor isn't conditioning-starved relative to the velocity predictor.
    # `dimer_force_channels=0` always — F_dimer is downstream of ê, can't be a
    # head input (would be a chicken-and-egg cycle).
    eigenmode_head = None
    if args.eigenmode_aux_weight > 0:
        eigenmode_head = EigenmodeHead(
            sphere_channels=sc, input_lmax=lmax, depth=args.head_depth,
            delta_endpoint_channels=head_delta_C,
            force_field_channels=head_force_C,
            force_residual=False,            # not meaningful for eigenmode prediction
            endpoint_features_enabled=(args.mode == 1 and args.endpoint_features),
            dimer_force_channels=0,          # F_dimer is downstream of ê — cannot feed in
            x_input_channel_factor=x_input_factor,
            endpoint_n_layers_per_side=n_ep_layers,
        ).to(args.device)
        n_eigenmode = sum(p.numel() for p in eigenmode_head.parameters())
        print(f"[train] v7-4: EigenmodeHead enabled (full VelocityHead architecture, "
              f"{n_eigenmode:,} params)  aux_weight={args.eigenmode_aux_weight}  "
              f"dimer_force_channels={head_dimer_C}  endpoint_features={args.endpoint_features}  "
              f"dimer_residual={args.dimer_residual}  α_init={args.dimer_residual_alpha_init}")

    n_uma_unfrozen = sum(p.numel() for p in raw_backbone.parameters() if p.requires_grad)
    head_attn_params = list(attn.parameters()) + list(head.parameters())
    if eigenmode_head is not None:
        # Bundle eigenmode-head params with the head/attn group so they get the
        # same LR (and end up in the optimizer; unfrozen-UMA group is separate).
        head_attn_params += list(eigenmode_head.parameters())
    if args.early_time_film:
        for film in backbone.films:
            head_attn_params += list(film.parameters())
        if args.inject_flag:
            for lin in backbone.flag_films:
                head_attn_params += list(lin.parameters())
        if soft:
            head_attn_params += list(backbone.hint_films.parameters())
    n_head_attn = sum(p.numel() for p in head_attn_params if p.requires_grad)
    print(f"[train] backbone K{raw_backbone.num_layers}L{lmax} (sphere_channels={sc})")
    print(f"[train] trainable: head+attn(+early_film) = {n_head_attn:,}  "
          f"unfrozen UMA = {n_uma_unfrozen:,}")

    use_dimer_residual = bool(
        args.dimer_residual and head_force_C > 0 and args.eigenmode_aux_weight > 0
    )
    if args.dimer_residual and (head_force_C == 0 or args.eigenmode_aux_weight <= 0):
        raise SystemExit(
            "--dimer-residual requires --inject-force AND --eigenmode-aux-weight > 0"
        )
    loss_module = FlowMatchingLoss(
        FlowMatchingConfig(
            mode=args.mode,
            xt_perturb_sigma=args.xt_perturb_sigma,
            com_symmetric_loss=bool(args.com_symmetric_loss),
            xt_target_correction=bool(args.xt_target_correction),
            xt_target_correction_t_floor=float(args.xt_target_correction_t_floor),
            ts_denoise_sigma=float(args.ts_denoise_sigma),
            ts_denoise_sigma_max=float(args.ts_denoise_sigma_max),
            self_cond_prob=float(args.self_cond_prob),
            mixed_start_prob=float(args.mixed_start_prob),
            path_start_prob=float(args.path_start_prob),
            path_noise_sigma=float(args.path_noise_sigma),
            path_noise_sigma_endpoint=(None if args.path_noise_sigma_endpoint is None
                                       else float(args.path_noise_sigma_endpoint)),
            path_noise_sigma_saddle=(None if args.path_noise_sigma_saddle is None
                                     else float(args.path_noise_sigma_saddle)),
            path_u_power=float(args.path_u_power),
            loss_type=str(args.loss_type),
            huber_delta=float(args.huber_delta),
            maxd_weight=float(args.maxd_weight),
            ts_denoise_sigma_rel_lo=float(args.ts_denoise_sigma_rel_lo),
            ts_denoise_sigma_rel_hi=float(args.ts_denoise_sigma_rel_hi),
            mover_start_prob=float(args.mover_start_prob),
            mover_sigma=float(args.mover_sigma),
            mover_thresh=float(args.mover_thresh),
            mover_thresh_max=float(args.mover_thresh_max),
            mover_all_prob=float(args.mover_all_prob),
            mover_ball_prob=float(args.mover_ball_prob),
            mover_ball_rmin=float(args.mover_ball_rmin),
            mover_ball_rmax=float(args.mover_ball_rmax),
            mover_u0_prob=float(args.mover_u0_prob),
            mover_flag=bool(args.inject_flag),
        ),
        backbone, attn, head,
        force_head=force_head, force_tasks=force_tasks,
        eigenmode_head=eigenmode_head,
        eigenmode_loss_weight=args.eigenmode_aux_weight,
        frozen_force_backbone=frozen_force_backbone,
        use_dimer_residual=use_dimer_residual,
        dimer_residual_alpha_init=args.dimer_residual_alpha_init,
        multi_layer_xt_indices=multi_layer_xt,
        multi_layer_endpoint_indices=multi_layer_endpoint,
    )

    # v7-4: per-atom α MLP on FlowMatchingLoss is a registered submodule, so
    # its params are already in `loss_module.parameters()`, but our explicit
    # `head_attn_params` list (used to build LR groups) doesn't iterate over
    # loss_module — only over attn / head / eigenmode_head / films. Add the
    # MLP params here so they get the head LR (1e-3) AND end up in the EMA shadow.
    if use_dimer_residual and loss_module.dimer_residual_alpha_mlp is not None:
        head_attn_params += list(loss_module.dimer_residual_alpha_mlp.parameters())
        n_alpha_mlp = sum(p.numel() for p in loss_module.dimer_residual_alpha_mlp.parameters())
        print(f"[train] v7-4: DimerAlphaMLP added to head/attn LR group "
              f"({n_alpha_mlp:,} params)")

    param_groups = None
    if args.unfreeze_uma_last:
        param_groups = [
            {"name": "head_attn_film",
             "params": [p for p in head_attn_params if p.requires_grad],
             "lr": args.learning_rate},
            {"name": "uma_unfrozen",
             "params": [p for p in raw_backbone.parameters() if p.requires_grad],
             "lr": args.uma_lr},
        ]
        # Every trainable tensor must be in a group: one left out is still in the EMA but never stepped.
        _grouped = {id(p) for g in param_groups for p in g["params"]}
        _left = [n for n, p in loss_module.named_parameters() if p.requires_grad and id(p) not in _grouped]
        if any(n.startswith("backbone.backbone.") for n in _left):
            raise SystemExit(f"trainable backbone tensors in no optimizer group: {_left[:5]} ({len(_left)} in all)")
        if _left:
            print(f"[train] WARNING: {len(_left)} trainable tensors in no optimizer group (not stepped): {_left[:5]}")

    if pseudo and not args.resume_from:
        # The init release's weights into the ordinary channels (the stock W1; W2 dropped or routed through the
        # hidden pseudo channels by --pseudo-start); the pseudo writers start at zero, so the start is the stock model
        # (without W2, or with conv-layer separation) and the per-atom pseudo channels start exactly at zero. A resume
        # skips this: the checkpoint holds every weight.
        from saddleflow.models.uma_o3.from_stock import load_stock_state
        if args.init_weights:
            from safetensors.torch import load_file as _load_st
            _stock = _load_st(str(Path(args.init_weights) / "model.safetensors"))
        else:
            # base --backbone: its weights under the backbone's names; the FiLM and head keep their init
            _stock = {f"backbone.backbone.{k}": v for k, v in
                      load_uma_backbone(args.backbone, device="cpu", freeze=True, eval_mode=True).state_dict().items()}
        _report = load_stock_state(loss_module, _stock, pseudo_start=args.pseudo_start,
                                   norm_compensation=args.pseudo_norm_compensation,
                                   backbone_only=not args.init_weights)
        del _stock
        print(f"[train] uma_o3 start {args.pseudo_start} from {args.init_weights or args.backbone}: "
              + ", ".join(f"{len(v)} {k}" for k, v in _report.items()))
        _new_backbone = [k for k in _report["new"] if k.startswith("backbone.backbone.")]
        _params = dict(loss_module.named_parameters())
        _frozen_new = [k for k in _new_backbone if ".blocks." in k and k in _params and not _params[k].requires_grad]
        if _frozen_new:
            raise SystemExit(f"new pseudo tensors in the blocks are frozen: {_frozen_new[:5]}")
        print(f"[train] new tensors left at their init: {[k for k in _report['new'] if k not in _new_backbone]} "
              f"and {len(_new_backbone)} pseudo tensors of the backbone")

    train_cfg = TrainingConfig(
        output_dir=str(out_dir),
        num_epochs=args.num_epochs, batch_size=args.batch_size,
        max_steps=args.max_steps,
        bench_output=args.bench_output, bench_warmup_steps=args.bench_warmup_steps,
        num_workers=args.num_workers,
        learning_rate=args.learning_rate, warmup_steps=args.warmup_steps,
        grad_clip_norm=args.grad_clip_norm, ema_decay=args.ema_decay,
        grad_accum_steps=args.grad_accum_steps,
        mixed_precision=args.mixed_precision, seed=args.seed,
        log_every=args.log_every, save_every_epochs=args.save_every_epochs,
        save_every_steps=args.save_every_steps,
        val_every_steps=args.val_every_steps,
        # uma_o3: the weights were loaded above (load_stock_state); the stock loader cannot fill grown tensors
        init_weights=None if pseudo else args.init_weights,
        resume_from=args.resume_from,
        parity_even=args.parity_even,
        extras={
            "mode": args.mode,
            "delta_endpoint_channels": head_delta_C,
            "force_field_channels": head_force_C,
            "backbone": args.backbone,
            "attn_layers": args.attn_layers, "attn_heads": args.attn_heads,
            "head_depth": args.head_depth,
            "early_time_film": bool(args.early_time_film),
            "early_time_film_blocks": args.early_time_film_blocks,
            "unfreeze_uma_last": bool(args.unfreeze_uma_last),
            "unfreeze_uma_last2": bool(args.unfreeze_uma_last2),
            "inject_force": bool(args.inject_force),
            "force_residual": bool(args.force_residual),
            "xt_perturb_sigma": args.xt_perturb_sigma,
            "force_film": bool(args.force_film),
            "mover_start_prob": float(args.mover_start_prob), "mover_sigma": float(args.mover_sigma),
            "mover_thresh": float(args.mover_thresh), "mover_thresh_max": float(args.mover_thresh_max),
            "mover_all_prob": float(args.mover_all_prob), "mover_ball_prob": float(args.mover_ball_prob),
            "mover_ball_rmin": float(args.mover_ball_rmin), "mover_ball_rmax": float(args.mover_ball_rmax),
            "mover_u0_prob": float(args.mover_u0_prob), "inject_flag": bool(args.inject_flag),
            "align_com": bool(args.align_com),
            "endpoint_features": bool(args.endpoint_features),
            "eigenmode_aux_weight": float(args.eigenmode_aux_weight),
            "dimer_force_channels": int(head_dimer_C),
            "frozen_force_backbone": bool(frozen_force_backbone is not None),
            "use_dimer_residual": bool(use_dimer_residual),
            "dimer_residual_alpha_init": float(args.dimer_residual_alpha_init),
            # v7-5 — extra knobs the eval script reads to rebuild matching arch.
            "unfreeze_uma_all": bool(args.unfreeze_uma_all),
            "multi_layer_xt": args.multi_layer_xt,
            "multi_layer_endpoint": args.multi_layer_endpoint,
            "x_input_channel_factor": x_input_factor,
            "endpoint_n_layers_per_side": n_ep_layers,
            "com_symmetric_loss": bool(args.com_symmetric_loss),
            # v7-6 — extras for the PBC-correct convergent v_target schedule.
            "xt_target_correction": bool(args.xt_target_correction),
            "xt_target_correction_t_floor": float(args.xt_target_correction_t_floor),
            "uma_lr": args.uma_lr if args.unfreeze_uma_last else None,
            # 2026-08 sweep — objective/loss/curriculum knobs. Recorded so a
            # checkpoint on disk documents how it was trained; without these a
            # refiner is indistinguishable from a stage-1 model in its config.
            "loss_type": str(args.loss_type),
            "huber_delta": float(args.huber_delta),
            "maxd_weight": float(args.maxd_weight),
            "ts_denoise_sigma": float(args.ts_denoise_sigma),
            "ts_denoise_sigma_max": float(args.ts_denoise_sigma_max),
            "self_cond_prob": float(args.self_cond_prob),
            "mixed_start_prob": float(args.mixed_start_prob),
            "saddle_override": args.saddle_override,
            "start_override": args.start_override,
            "pair_override": args.pair_override,
            "task_name_map": args.task_name_map,
            "restrict_train_tids": args.restrict_train_tids,
            "path_noise_sigma_endpoint": args.path_noise_sigma_endpoint,
            "path_noise_sigma_saddle": args.path_noise_sigma_saddle,
            "path_start_prob": args.path_start_prob,
            "path_noise_sigma": args.path_noise_sigma,
            "path_u_power": args.path_u_power,
            "init_weights": args.init_weights,
            "parity_even": args.parity_even,
            "conv_layer_separation": bool(args.conv_layer_separation),
            # export_pretrained.py writes this as the release's soft_condition (from_pretrained builds the input)
            "soft_condition": ({"k": args.soft_condition_k, "radius": args.soft_condition_radius,
                                "tilt": args.soft_condition_tilt, "drop_prob": args.soft_condition_drop_prob,
                                "fraction": args.soft_condition_fraction,
                                "subset_seed": args.soft_condition_subset_seed,
                                "modes": args.soft_modes} if soft else None),
            # uma_o3: the backbone settings rebuild it (eval_full_testset_K10.load_model, export_pretrained.py)
            "pseudo_channels": int(args.pseudo_channels),
            "pseudo_hidden_channels": o3_cfg["pseudo_hidden_channels"] if pseudo else None,
            "pseudo_start": args.pseudo_start if pseudo else None,
            "pseudo_num_experts": args.pseudo_num_experts,
            "pseudo_norm_compensation": bool(args.pseudo_norm_compensation) if pseudo else None,
            **switches, "pseudo_film_l0": args.pseudo_film_l0, "head_pseudo": bool(args.head_pseudo),
            "o3_backbone": o3_cfg,
            "limit_triplets": args.limit_triplets,
            "dataset": f"MaterialsSaddles ({','.join(subsets)})",
            "shards_dirs": {s: str(staged[s]) for s in subsets},
            "split": {
                "source": (f"local manifest {args.split_manifest}"
                           if args.split_manifest is not None
                           else "official HuggingFace parquet (per-subset)"),
                "subsets": subsets,
                "n_train_records": len(train_idxs),
                "n_val_records":   len(val_idxs),
                "n_test_records":  len(test_idxs),
            },
        },
    )

    train(loss_module, train_dataset, train_cfg,
          val_dataset=val_dataset,
          val_every_epochs=args.val_every_epochs,
          test_dataset=test_dataset,
          param_groups=param_groups)


if __name__ == "__main__":
    main()
