"""The uma_o3 command-line options, shared by the training scripts (examples/MaterialsSaddles/train.py,
examples/Al_adatom/train.py): the pseudo widths and experts, the start, and the nonlinearity switches."""

from __future__ import annotations

import argparse

DEFAULTS = {"pseudo_gate": "ordinary", "pseudo_scalar_act": "odd", "pseudo_norm": "joint", "pseudo_film_l0": "scale",
            "head_pseudo": False, "pseudo_start": "zero"}


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pseudo-channels", type=int, default=0,
                   help="uma_o3 backbone (saddleflow.models.uma_o3): this many pseudo (mirror-odd) channels next to the "
                        "ordinary ones, started from the stock model (saddleflow.models.uma_o3.from_stock); 0: the stock "
                        "backbone")
    p.add_argument("--pseudo-hidden-channels", type=int, default=None,
                   help="pseudo hidden channels (edge messages, feed-forward); default: --pseudo-channels")
    p.add_argument("--pseudo-start", choices=("zero", "conv_layer_separation", "symmetrised"), default="zero",
                   help="where the stock W2 goes: dropped (zero: the stock model without W2), into the hidden pseudo "
                        "channels (conv_layer_separation: the stock model with conv-layer separation), or symmetrised "
                        "(the mirror-averaged stock model, exact with --pseudo-channels equal to the stock width and "
                        "truncated below). The last two need --pseudo-hidden-channels equal to the stock hidden width "
                        "(128 for UMA-M); symmetrised also needs --pseudo-gate parity, --pseudo-scalar-act pair, "
                        "--pseudo-norm pair and, from a release, --pseudo-film-l0 none")
    p.add_argument("--pseudo-gate", choices=("ordinary", "parity"), default="ordinary",
                   help="parity: gate logits also from pseudoscalars (odd logits, zero at the start)")
    p.add_argument("--pseudo-scalar-act", choices=("odd", "pair"), default="odd",
                   help="l = 0 activation of the pseudo channels: odd x sigmoid(|x|), or SiLU on each ordinary/pseudo "
                        "pair (pair)")
    p.add_argument("--pseudo-norm", choices=("joint", "pair"), default="joint",
                   help="norm statistic: one RMS over both kinds (joint), or the stock RMS of e + o and e - o (pair)")
    p.add_argument("--pseudo-film-l0", choices=("scale", "none"), default="scale",
                   help="time-FiLM on pseudo l = 0: scaled like l >= 1 (scale) or left alone (none, the stock form)")
    p.add_argument("--head-pseudo", action="store_true",
                   help="the velocity head also reads the pseudo channels (parity head)")
    p.add_argument("--pseudo-num-experts", type=int, default=None,
                   help="experts of the weights that touch a pseudo channel: 0 one shared weight, K > 0 K experts with "
                        "their own router; default: the stock weights' experts")
    p.add_argument("--pseudo-norm-compensation", action=argparse.BooleanOptionalAction, default=True,
                   help="joint norms: scale the ordinary norm weights by sqrt(C / (C + Cp)) so that the start is "
                        "exactly the stock model")


def switches(args: argparse.Namespace) -> dict:
    """The backbone's nonlinearity switches. Refuses any uma_o3 option without --pseudo-channels."""
    if args.pseudo_channels <= 0:
        set_ = [k for k, v in DEFAULTS.items() if getattr(args, k) != v]
        if set_ or args.pseudo_num_experts is not None:
            raise SystemExit(f"--{', --'.join(k.replace('_', '-') for k in set_ or ['pseudo_num_experts'])} "
                             "need --pseudo-channels")
    return {"pseudo_gate": args.pseudo_gate, "pseudo_scalar_act": args.pseudo_scalar_act,
            "pseudo_norm": args.pseudo_norm}


def describe(args: argparse.Namespace) -> str:
    """One line for the training log."""
    experts = "shared with the ordinary weights" if args.pseudo_num_experts is None else args.pseudo_num_experts
    return (f"uma_o3: pseudo {args.pseudo_channels}, pseudo hidden {args.pseudo_hidden_channels or args.pseudo_channels}"
            f", pseudo experts {experts}, start {args.pseudo_start}, "
            + ", ".join(f"{k} {v}" for k, v in switches(args).items())
            + f", pseudo FiLM l0 {args.pseudo_film_l0}, parity head {args.head_pseudo}")
