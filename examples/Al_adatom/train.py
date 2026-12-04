"""
Fine-tune SaddleFlow FM2 on the Al(100) + adatom saddles with FM2's own recipe, then export the result in the format
`SaddleFlow.from_pretrained` reads (<output-dir>/release), so sample.py can run it exactly like the released model.

Recipe (as FM2): each training sample is the minimum (or the product) plus N(0, 0.3^2) noise on a set of mobile atoms,
on the line to its saddle with probability 0.5 (else at the endpoint), flagged to the network; x_1 = saddle. The set is
every mobile atom (20 %), the mobile atoms within U(3, 5) A of the most-moving atom (20 %), or the atoms moving more than
a threshold drawn from U(0, 1) A, plus the most-moving one (60 %). Huber loss (delta 0.05), x_t perturbation 0.05 A with
the convergent target, every UMA-M block trained (head 1e-3, backbone 3e-3), EMA decay 1 - 50 / steps.

Data: al_triplets.traj, [R, S, P] per triplet (R is the same minimum in all), both directions R -> S and P -> S. The
starting weights are the released FM2 (Hugging Face SciLM/SaddleFlow, revision fm2; gated: accept its terms and log in).

    python examples/Al_adatom/train.py --output-dir examples/Al_adatom/runs/fm2_ft
    python examples/Al_adatom/train.py --output-dir examples/Al_adatom/runs/fm2_ft_separated --conv-layer-separation
    python examples/Al_adatom/train.py --output-dir examples/Al_adatom/runs/fm2_ft_pseudo64 --pseudo-channels 64
    python examples/Al_adatom/train.py --output-dir examples/Al_adatom/runs/fm2_ft_pseudo16_from_separation \
        --pseudo-channels 16 --pseudo-hidden-channels 128 --pseudo-start conv_layer_separation

With --pseudo-channels the backbone is the mirror-equivariant UMA copy with pseudo (mirror-odd) channels
(saddleflow.models.uma_o3). FM2's W1 goes into its ordinary channels; FM2's ordinary-to-ordinary quarter-turn W2,
which that design forbids, is dropped (--pseudo-start zero: the start is FM2 without W2) or routed through the hidden
pseudo channels (--pseudo-start conv_layer_separation: the start is FM2 with conv-layer separation; needs
--pseudo-hidden-channels 128). The other pseudo weights start random, except the ones that write pseudo features into
the per-atom channels, which start at zero (saddleflow.models.uma_o3.from_stock). --pseudo-num-experts gives the
pseudo weights experts of their own (0: one shared weight; K: K experts with their own router), independent of FM2's
32 (saddleflow.models.uma_o3.nn.pseudo_experts); the default keeps them in FM2's experts.

The uma_o3 nonlinearity switches (all off by default, each with --pseudo-channels): --pseudo-gate parity (gates whose
logits include pseudoscalars, so pseudo x pseudo reaches the ordinary channels), --pseudo-scalar-act pair (the l = 0
SiLU run on each ordinary/pseudo pair), --pseudo-norm pair (each norm's statistic on e +- o), --pseudo-film-l0 none
(the time-FiLM leaves pseudo l = 0 alone) and --head-pseudo (the velocity head reads the pseudo channels too). With all
of them, the pseudo hidden width equal to FM2's (128) and shared experts, --pseudo-start symmetrised starts at the
mirror-averaged FM2, (v(x) - v(-x)) / 2: exactly with --pseudo-channels 128, truncated below (the odd parts of channels
--pseudo-channels.. dropped after every layer; saddleflow.models.uma_o3.from_stock):

    python examples/Al_adatom/train.py --output-dir examples/Al_adatom/runs/fm2_ft_symmetrised64 \
        --pseudo-channels 64 --pseudo-hidden-channels 128 --pseudo-start symmetrised --pseudo-gate parity \
        --pseudo-scalar-act pair --pseudo-norm pair --pseudo-film-l0 none --head-pseudo

Soft-mode condition (saddleflow.flow.soft_modes; off unless --soft-modes is given): the backbone also takes a per-atom
field through a zero-initialised HintFiLM before every time-FiLM block. A record starting at a minimum in --soft-modes
(soft_modes.py writes the reactant's) gets its start -> saddle displacement projected onto the --soft-condition-k
softest modes (with --soft-condition-radius r: the local modes of the mobile atoms within r of the saddle's most-moving
atom, a block of the stored Hessian), normalised and tilted within --soft-condition-tilt degrees; with probability
--soft-condition-drop-prob, and for every record whose start has no modes (the products), the field is zero. The new
layers train at --soft-condition-lr. Combines with --conv-layer-separation and --pseudo-channels.

    python examples/Al_adatom/train.py --output-dir examples/Al_adatom/runs/fm2_ft_soft_k4_r5 \
        --soft-modes examples/Al_adatom/runs/soft_modes/reactant.npz --soft-condition-k 4 --soft-condition-radius 5
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

from saddleflow.data import TrajTripletDataset
from saddleflow.flow import FlowMatchingConfig, FlowMatchingLoss
from saddleflow.flow.soft_modes import SoftConditionDataset, SoftModeTable
from saddleflow.models import GlobalAttn, VelocityHead
from saddleflow.models.conv_layer_separation import check_mode
from saddleflow.models.time_filmed_backbone import TimeFiLMBackbone
from saddleflow.pretrained import _INFERENCE_OVERRIDES
from saddleflow.utils import TrainingConfig, load_ema_weights, load_uma_backbone, train


def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-traj", default=str(here / "al_triplets.traj"))
    p.add_argument("--output-dir", default=str(here / "runs" / "fm2_ft"))
    p.add_argument("--init", default="SciLM/SaddleFlow", help="released model to start from (Hub repo or local directory)")
    p.add_argument("--revision", default="fm2")
    p.add_argument("--num-epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-3, help="head and FiLM layers")
    p.add_argument("--uma-lr", type=float, default=3e-3, help="UMA backbone blocks")
    p.add_argument("--warmup-steps", type=int, default=250)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--conv-layer-separation", action="store_true",
                   help="conv-layer separation (saddleflow.models.conv_layer_separation): every edge message keeps only "
                        "its mirror-commuting part, so the model is mirror-equivariant; same weights, no new parameters")
    p.add_argument("--pseudo-channels", type=int, default=0,
                   help="pseudo (mirror-odd) channels of the uma_o3 backbone (saddleflow.models.uma_o3); 0: FM2's own")
    p.add_argument("--pseudo-hidden-channels", type=int, default=None,
                   help="pseudo hidden channels (edge messages, feed-forward); default: --pseudo-channels")
    p.add_argument("--pseudo-start", choices=("zero", "conv_layer_separation", "symmetrised"), default="zero",
                   help="where FM2's W2 goes: dropped (zero) or into the hidden pseudo channels, so that the start is "
                        "FM2 with conv-layer separation (needs --pseudo-hidden-channels equal to FM2's 128); "
                        "symmetrised: the start is the mirror-averaged FM2, exact with --pseudo-channels 128 and "
                        "truncated below (needs --pseudo-hidden-channels 128 and every switch below on)")
    p.add_argument("--pseudo-gate", choices=("ordinary", "parity"), default="ordinary",
                   help="parity: gate logits also from pseudoscalars (odd logits, zero at the start)")
    p.add_argument("--pseudo-scalar-act", choices=("odd", "pair"), default="odd",
                   help="l = 0 activation of the pseudo channels: odd x sigmoid(|x|), or SiLU on each ordinary/pseudo pair")
    p.add_argument("--pseudo-norm", choices=("joint", "pair"), default="joint",
                   help="norm statistic: one RMS over both kinds (joint), or the stock RMS of e + o and e - o (pair; "
                        "no compensation needed)")
    p.add_argument("--pseudo-film-l0", choices=("scale", "none"), default="scale",
                   help="time-FiLM on pseudo l = 0: scaled like l >= 1 (scale) or left alone (none, the stock form)")
    p.add_argument("--head-pseudo", action="store_true",
                   help="the velocity head also reads the pseudo channels (parity head)")
    p.add_argument("--pseudo-num-experts", type=int, default=None,
                   help="experts of the weights that touch a pseudo channel: 0 one shared weight, K > 0 K experts with "
                        "their own router; default: the same experts as the ordinary weights (FM2's 32)")
    p.add_argument("--pseudo-norm-compensation", action=argparse.BooleanOptionalAction, default=True,
                   help="scale the ordinary norm weights by sqrt(C / (C + Cp)) so that the start is exactly FM2 "
                        "without W2 (the norms' RMS runs over both kinds of channels)")
    p.add_argument("--soft-modes", nargs="+", default=None,
                   help="soft-mode condition: .npz files of minima's modes (soft_modes.py); off when not given")
    p.add_argument("--soft-condition-k", type=int, default=16, help="softest modes the condition is projected onto")
    p.add_argument("--soft-condition-radius", type=float, default=None,
                   help="local soft modes within this radius (A) of the most-moving atom; default: global modes")
    p.add_argument("--soft-condition-tilt", type=float, default=0.0, help="cone of the training condition (degrees)")
    p.add_argument("--soft-condition-drop-prob", type=float, default=0.2,
                   help="share of records with modes trained with the zero condition")
    p.add_argument("--soft-condition-lr", type=float, default=1e-3, help="learning rate of the condition layers")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (0: the full run)")
    p.add_argument("--bench-output", default=None,
                   help="benchmark run: write step time and peak GPU memory to this JSON after --max-steps; "
                        "no checkpoint, no export")
    p.add_argument("--profile-output", default=None,
                   help="benchmark run with torch.profiler over the timed window: write the step breakdown (top ops "
                        "and kernels, kernel time by kind, UMA's annotated regions) to this JSON")
    p.add_argument("--bench-warmup-steps", type=int, default=0, help="benchmark run: steps before timing starts")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    init = Path(args.init) if Path(args.init).is_dir() else Path(snapshot_download(
        args.init, revision=args.revision, allow_patterns=["config.json", "model.safetensors"]))
    release_cfg = json.loads((init / "config.json").read_text())
    if not release_cfg.get("flag"):
        raise SystemExit(f"{args.init}@{args.revision} has no per-atom flag input; FM2's recipe needs one")

    dataset = TrajTripletDataset(args.train_traj, default_task_name="oc20", stats_cache=str(out / "dataset_stats.json"))
    soft = args.soft_modes is not None
    if soft:
        table = SoftModeTable.load(args.soft_modes)
        dataset = SoftConditionDataset(dataset, table, k=args.soft_condition_k, tilt_deg=args.soft_condition_tilt,
                                       drop_prob=args.soft_condition_drop_prob, radius=args.soft_condition_radius)
        with_modes = sum(dataset.modes_of(i, dataset.dataset[i]) is not None for i in range(len(dataset)))
        print(f"[train] soft-mode condition: k {args.soft_condition_k}, "
              f"{'global' if args.soft_condition_radius is None else f'local r {args.soft_condition_radius} A'}, "
              f"tilt {args.soft_condition_tilt} deg, drop {args.soft_condition_drop_prob}; "
              f"{with_modes} of {len(dataset)} records start at a minimum with modes")
    steps = args.num_epochs * -(-len(dataset) // args.batch_size)
    print(f"[train] {len(dataset)} records ({len(dataset) // 2} triplets x 2 directions), {steps} steps, init {init}")

    pseudo = args.pseudo_channels > 0
    if pseudo and args.conv_layer_separation:
        raise SystemExit("--pseudo-channels and --conv-layer-separation are two ways to the same symmetry; use one")
    if args.pseudo_num_experts is not None and not pseudo:
        raise SystemExit("--pseudo-num-experts needs --pseudo-channels")
    switches = {"pseudo_gate": args.pseudo_gate, "pseudo_scalar_act": args.pseudo_scalar_act,
                "pseudo_norm": args.pseudo_norm}
    if not pseudo and (args.pseudo_gate, args.pseudo_scalar_act, args.pseudo_norm, args.pseudo_film_l0,
                       args.head_pseudo) != ("ordinary", "odd", "joint", "scale", False):
        raise SystemExit("--pseudo-gate, --pseudo-scalar-act, --pseudo-norm, --pseudo-film-l0 and --head-pseudo need "
                         "--pseudo-channels")
    if pseudo:
        from saddleflow.models.uma_o3.escn_moe import eSCNMDMoeBackbone as O3Backbone

        release_cfg["backbone"] = {**release_cfg["backbone"], "pseudo_channels": args.pseudo_channels,
                                   "pseudo_hidden_channels": args.pseudo_hidden_channels or args.pseudo_channels}
        if args.pseudo_num_experts is not None:
            release_cfg["backbone"]["pseudo_num_experts"] = args.pseudo_num_experts
        release_cfg["backbone"].update(switches)
        # FM2's backbone settings as training saw them; the weights are loaded below (load_stock_state)
        raw = O3Backbone(**{**release_cfg["backbone"], **_INFERENCE_OVERRIDES}).to(args.device)
        for prm in raw.parameters():
            prm.requires_grad_(False)
        raw.eval()
    else:
        raw = load_uma_backbone(release_cfg["backbone_name"], device=args.device, freeze=True, eval_mode=True)
    for blk in raw.blocks:
        for prm in blk.parameters():
            prm.requires_grad_(True)
    if pseudo:      # the pseudo experts' own router (--pseudo-num-experts K > 0) is new and outside the blocks
        from saddleflow.models.uma_o3.from_stock import unfreeze_pseudo_router
        unfreeze_pseudo_router(raw)
    backbone = TimeFiLMBackbone(raw, inject_block_indices=release_cfg["film_blocks"], inject_flag=True,
                                inject_hint=soft, conv_layer_separation=args.conv_layer_separation,
                                pseudo_film_l0=args.pseudo_film_l0).to(args.device)
    print(f"[train] mode={check_mode(backbone, args.conv_layer_separation)}")
    attn = GlobalAttn(sphere_channels=raw.sphere_channels, lmax=raw.lmax, num_heads=8, num_layers=0).to(args.device)
    head = VelocityHead(sphere_channels=raw.sphere_channels, input_lmax=raw.lmax,
                        depth=release_cfg["head_depth"], head_pseudo=args.head_pseudo,
                        pseudo_channels=args.pseudo_channels if args.head_pseudo else 0,
                        pseudo_scalar_act=args.pseudo_scalar_act).to(args.device)
    head_params = list(attn.parameters()) + list(head.parameters())
    for m in list(backbone.films) + list(backbone.flag_films):
        head_params += list(m.parameters())
    param_groups = [{"name": "head_attn_film", "params": head_params, "lr": args.learning_rate},
                    {"name": "uma_unfrozen", "params": [p for p in raw.parameters() if p.requires_grad], "lr": args.uma_lr}]
    if soft:
        param_groups.append({"name": "soft_condition", "params": list(backbone.hint_films.parameters()),
                             "lr": args.soft_condition_lr})

    loss_module = FlowMatchingLoss(
        FlowMatchingConfig(mode=1, mover_start_prob=1.0, mover_sigma=release_cfg["inference"]["sigma"],
                           mover_thresh_max=1.0, mover_all_prob=0.2, mover_ball_prob=0.2, mover_ball_rmin=3.0,
                           mover_ball_rmax=5.0, mover_u0_prob=0.5, mover_flag=True, xt_perturb_sigma=0.05,
                           xt_target_correction=True, loss_type="huber", huber_delta=0.05, com_symmetric_loss=True),
        backbone, attn, head,
    )
    if pseudo:
        from safetensors.torch import load_file

        from saddleflow.models.uma_o3.from_stock import load_stock_state

        report = load_stock_state(loss_module, load_file(str(init / "model.safetensors")),
                                  pseudo_start=args.pseudo_start, norm_compensation=args.pseudo_norm_compensation)
        print(f"[train] uma_o3: pseudo {args.pseudo_channels}, pseudo hidden "
              f"{release_cfg['backbone']['pseudo_hidden_channels']}, pseudo experts "
              f"{'shared with the ordinary weights' if args.pseudo_num_experts is None else args.pseudo_num_experts}, "
              f"start {args.pseudo_start}; from {init}: "
              + ", ".join(f"{len(v)} {k}" for k, v in report.items()))
        print(f"[train] new tensors left at their init: {[k for k in report['new'] if 'backbone.backbone.' not in k]} "
              f"and {sum('backbone.backbone.' in k for k in report['new'])} pseudo tensors of the backbone")
    cfg = TrainingConfig(output_dir=str(out), num_epochs=args.num_epochs, batch_size=args.batch_size,
                         num_workers=args.num_workers, learning_rate=args.learning_rate, warmup_steps=args.warmup_steps,
                         ema_decay=1.0 - 50.0 / steps, seed=args.seed, log_every=args.log_every,
                         save_every_epochs=args.num_epochs + 1, init_weights=None if pseudo else str(init),
                         max_steps=args.max_steps,
                         bench_output=args.bench_output, bench_warmup_steps=args.bench_warmup_steps,
                         profile_output=args.profile_output,
                         extras={"init": f"{args.init}@{args.revision}", "train_traj": args.train_traj,
                                 "conv_layer_separation": args.conv_layer_separation,
                                 "pseudo_channels": args.pseudo_channels,
                                 "pseudo_hidden_channels": args.pseudo_hidden_channels,
                                 "pseudo_start": args.pseudo_start if pseudo else None,
                                 "pseudo_num_experts": args.pseudo_num_experts,
                                 "pseudo_norm_compensation": args.pseudo_norm_compensation,
                                 **switches, "pseudo_film_l0": args.pseudo_film_l0, "head_pseudo": args.head_pseudo,
                                 "soft_modes": args.soft_modes, "soft_condition_k": args.soft_condition_k,
                                 "soft_condition_tilt": args.soft_condition_tilt,
                                 "soft_condition_radius": args.soft_condition_radius,
                                 "soft_condition_drop_prob": args.soft_condition_drop_prob})
    train(loss_module, dataset, cfg, param_groups=param_groups)
    if args.bench_output or args.profile_output:
        return

    # Export the EMA weights like the release: backbone (with its FiLM and flag layers) and velocity head.
    load_ema_weights(str(out / "checkpoint_final"), [loss_module], args.device)
    state = {k: v.detach().cpu().contiguous() for k, v in loss_module.state_dict().items()
             if k.startswith(("backbone.", "velocity_head.")) and not k.startswith("backbone.film.")}
    rel = out / "release"; rel.mkdir(exist_ok=True)
    save_file(state, str(rel / "model.safetensors"), metadata={"format": "pt"})
    # The state dict is the stock one: only this key makes from_pretrained (and sample.py) run the separated model.
    release_cfg["conv_layer_separation"] = bool(args.conv_layer_separation)
    if pseudo:
        release_cfg["pseudo_start"] = args.pseudo_start     # how training started; loading does not need it
        release_cfg["pseudo_film_l0"] = args.pseudo_film_l0  # from_pretrained reads these two (and the backbone's
        release_cfg["head_pseudo"] = args.head_pseudo        # switches, in release_cfg["backbone"] above)
    if soft:     # from_pretrained builds the condition input from this key; sample.py reads k
        release_cfg["soft_condition"] = {"k": args.soft_condition_k, "radius": args.soft_condition_radius,
                                         "tilt": args.soft_condition_tilt,
                                         "drop_prob": args.soft_condition_drop_prob, "modes": args.soft_modes}
    release_cfg["training_run"] = (f"FM2 fine-tuned on {Path(args.train_traj).name} ({args.num_epochs} epochs"
                                   f"{', conv-layer separation' if args.conv_layer_separation else ''}"
                                   f"{f', uma_o3 pseudo channels {args.pseudo_channels}' if pseudo else ''}"
                                   f"{f', pseudo hidden {args.pseudo_hidden_channels}' if args.pseudo_hidden_channels and pseudo else ''}"
                                   f"{f', started from {args.pseudo_start}' if pseudo else ''}"
                                   f"{''.join(f', {k} {v}' for k, v in switches.items() if pseudo and v not in ('ordinary', 'odd', 'joint'))}"
                                   f"{', pseudo FiLM l0 none' if pseudo and args.pseudo_film_l0 == 'none' else ''}"
                                   f"{', parity head' if args.head_pseudo else ''}"
                                   f"{f', soft-mode condition k {args.soft_condition_k}' if soft else ''}"
                                   f"{f' local r {args.soft_condition_radius} A' if soft and args.soft_condition_radius else ''})")
    (rel / "config.json").write_text(json.dumps(release_cfg, indent=2) + "\n")
    print(f"[train] wrote {rel}: run it with  python examples/Al_adatom/sample.py --model {rel}")


if __name__ == "__main__":
    main()
