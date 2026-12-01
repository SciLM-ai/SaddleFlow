"""Start a model whose backbone is uma_o3 with pseudo channels from a stock state dict (such as FM2's release).

The stock m > 0 convolutions are (W1 + i W2) on one set of channels. W1 keeps the kind and is copied into the
ordinary-to-ordinary block W1_oo of every merged `fc` (SO2_m_Conv). W2, the quarter-turn, must switch the kind under
the parity design, so the stock ordinary-to-ordinary W2 has no place as it is. Two starts:

pseudo_start="zero" (LoRA-style). Stock W2 is dropped: the ordinary stream starts as the stock model with W2 = 0. The
    new pseudo weights keep their random initialisation, except the writers (`zero_pseudo_writers`), which start at
    zero so that nothing pseudo reaches the ordinary stream or the per-atom pseudo channels until training moves them.

pseudo_start="conv_layer_separation". Stock W2 is routed through the hidden pseudo channels: conv1's W2 goes into
    W2_op (ordinary -> hidden pseudo, i W2 z) and conv2's W2 into W2_po (hidden pseudo -> ordinary), and the hidden
    pseudo channels get conv1's stock gates. Each edge message is then V1 g W1 z + i V2 g i W2 z = [V1 g W1 - V2 g W2] z,
    the message of conv-layer separation (saddleflow.models.conv_layer_separation), so the model starts as the stock
    model with conv-layer separation. Only the writers into the per-atom pseudo channels start at zero (conv2's
    W2_op and W1_pp). Needs the pseudo hidden width equal to the hidden width, which W2 fills.

Either way the per-atom pseudo channels start exactly at zero. Tensors are matched by name and by the module they
belong to, never by shape.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..time_film import TimeFiLM
from .escn_md_block import Edgewise, SpectralAtomwise, eSCNMD_Block
from .nn.layer_norm import EquivariantRMSNormArraySphericalHarmonicsV2
from .nn.pseudo_experts import ParityMOLE
from .nn.so2_layers import SO2_Convolution, SO2_m_Conv

PSEUDO_STARTS = ("zero", "conv_layer_separation")


def _weight(layer: nn.Module) -> torch.Tensor:
    """The weight of a Linear (out, in) or of a MOLE (experts, out, in)."""
    return layer.weights if hasattr(layer, "weights") else layer.weight


def _rows(t: torch.Tensor, start: int, length: int) -> torch.Tensor:
    """Output rows of a weight ((..., out, in)) or of a bias ((out,))."""
    return t.narrow(t.dim() - 2 if t.dim() >= 2 else 0, start, length)


def _fc_blocks(m_conv: SO2_m_Conv) -> dict[str, torch.Tensor]:
    """The four blocks of a merged m > 0 weight, whether one tensor (MOLE or Linear) or pseudo experts (ParityMOLE)."""
    if isinstance(m_conv.fc, ParityMOLE):
        return m_conv.fc.blocks()
    return m_conv.blocks(_weight(m_conv.fc))


def _gate_rows(lmax: int, c: int, cp: int) -> list[tuple[int, int, int]]:
    """(new start, stock start, length) of the ordinary gates: gates are laid out (lmax, C [+ Cp])."""
    return [(l * (c + cp), l * c, c) for l in range(lmax)]


def _stock_w1_w2(m_conv: SO2_m_Conv, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock `fc` weight ((..., 2 L H, L C), rows [W1 | W2]) as W1, W2, each (..., L, H, L, C)."""
    L, h, c = m_conv.num_coefficients, m_conv.m_output_channels, m_conv.sphere_channels
    w1, w2 = w.split((L * h, L * h), dim=-2)
    lead = w.shape[:-2]
    return w1.reshape(*lead, L, h, L, c), w2.reshape(*lead, L, h, L, c)


def o3_backbone_config(stock: dict, pseudo_channels: int, pseudo_hidden_channels: int | None = None,
                       pseudo_num_experts: int | None = None) -> dict:
    """The uma_o3 backbone settings: a stock backbone's (a release config.json's `backbone`) plus the pseudo ones."""
    if pseudo_channels <= 0:
        raise ValueError("a uma_o3 backbone needs pseudo_channels > 0")
    cfg = {**stock, "pseudo_channels": int(pseudo_channels),
           "pseudo_hidden_channels": int(pseudo_hidden_channels or pseudo_channels)}
    if pseudo_num_experts is not None:
        cfg["pseudo_num_experts"] = int(pseudo_num_experts)
    return cfg


def unfreeze_pseudo_router(backbone: nn.Module) -> list[str]:
    """Make the pseudo experts' own router trainable (it exists with pseudo_num_experts > 0).

    Training scripts unfreeze the backbone's blocks only, which leaves the stock router frozen as in stock training.
    The pseudo router is new and starts random, so it must train too, or the pseudo experts' mixing stays random.
    It is the only new tensor outside the blocks that the model's output depends on (the final norm's pseudo weights
    act on pseudo channels that no head reads). Returns the names made trainable; call it wherever the training
    model is rebuilt (training, evaluation, export), so the trainable set and the EMA order agree."""
    router = getattr(backbone, "routing_mlp_pseudo", None)
    if router is None:
        return []
    for p in router.parameters():
        p.requires_grad_(True)
    return [f"routing_mlp_pseudo.{n}" for n, _ in router.named_parameters()]


@torch.no_grad()
def zero_pseudo_writers(module: nn.Module, pseudo_start: str = "zero") -> list[str]:
    """Zero the "writers": the pseudo weights whose output goes into the per-atom pseudo channels, and with the zero
    start also into the ordinary stream from the hidden pseudo channels. Those are in each block's second SO(2)
    convolution: W2_op (ordinary hidden -> pseudo) and W1_pp (pseudo hidden -> pseudo), and with the zero start W2_po
    (pseudo hidden -> ordinary). With them at zero the per-atom pseudo channels stay zero, so the readers of those
    channels (both convolutions' `fc_m0_p`, conv1's W2_po and W1_pp, the feed-forward `weight_p`s) see a zero input,
    change nothing at the start and keep their random values. As with LoRA's B = 0, A random, the writers get a
    gradient on the first step and the readers once the writers have moved. Returns the zeroed blocks' names."""
    if pseudo_start not in PSEUDO_STARTS:
        raise ValueError(f"pseudo_start {pseudo_start!r}, expected one of {PSEUDO_STARTS}")
    kinds = ("W2_op", "neg_W1_pp") + (("W2_po",) if pseudo_start == "zero" else ())
    zeroed = []
    for name, block in module.named_modules():
        if not isinstance(block, eSCNMD_Block) or getattr(block, "pseudo_channels", 0) == 0:
            continue
        for i, m_conv in enumerate(block.edge_wise.so2_conv_2.so2_m_conv):
            b = _fc_blocks(m_conv)
            for kind in kinds:
                b[kind].zero_()
                zeroed.append(f"{name}.edge_wise.so2_conv_2.so2_m_conv.{i}.fc[{kind}]")
    if not zeroed:
        raise ValueError("no uma_o3 block with pseudo channels found")
    return zeroed


@torch.no_grad()
def load_stock_state(model: nn.Module, stock: dict[str, torch.Tensor], *, pseudo_start: str = "zero",
                     norm_compensation: bool = True, zero_writers: bool = True) -> dict[str, list[str]]:
    """Load the stock state dict `stock` (same key names as `model` with pseudo_channels = 0) into `model`.

    pseudo_start: "zero" or "conv_layer_separation" (module docstring).
    norm_compensation: the RMS statistic of every norm runs over ordinary and pseudo channels, so with zero pseudo
        channels it is smaller than the stock one by C / (C + Cp); scaling the ordinary norm weights by
        sqrt(C / (C + Cp)) makes the loaded model start exactly as described above.
    zero_writers: zero the pseudo writers (zero_pseudo_writers) after loading.

    Returns what was done, by kind: copied, ordinary rows of a grown tensor, W2 dropped, W2 moved into the pseudo
    blocks, new (left at their initialisation, at least in part), zeroed writers.
    """
    if pseudo_start not in PSEUDO_STARTS:
        raise ValueError(f"pseudo_start {pseudo_start!r}, expected one of {PSEUDO_STARTS}")
    separated = pseudo_start == "conv_layer_separation"
    target = model.state_dict(keep_vars=True)      # every name of every saved tensor (shared ones repeat)
    report = {"copied": [], "ordinary_rows": [], "w2_dropped": [], "w2_moved": [], "new": [], "zeroed_writers": []}
    done: set[int] = set()             # id() of target tensors already written (shared tensors have several names)
    consumed: set[str] = set()         # stock keys used under another name (W1 of a ParityMOLE)
    partial: set[int] = set()          # id() of target tensors only partly written (the rest keeps its init)

    def stock_tensor(key, like):
        if key not in stock:
            raise KeyError(f"{key} is not in the stock state dict")
        return stock[key].to(like.device, like.dtype)

    def copy_rows(key, pairs):
        dst, src = target[key], stock_tensor(key, target[key])
        for dst_start, src_start, length in pairs:
            _rows(dst, dst_start, length).copy_(_rows(src, src_start, length))
        done.add(id(dst))
        partial.add(id(dst))
        report["ordinary_rows"].append(key)

    conv_role = {}                     # id(SO2_Convolution) -> 1 or 2, its place in its Edgewise
    for mod in model.modules():
        if isinstance(mod, Edgewise) and getattr(mod.so2_conv_1, "pseudo_channels", 0) > 0:
            conv_role[id(mod.so2_conv_1)], conv_role[id(mod.so2_conv_2)] = 1, 2
            if separated and any(isinstance(m.fc, ParityMOLE) for c in (mod.so2_conv_1, mod.so2_conv_2)
                                 for m in c.so2_m_conv):
                raise ValueError("pseudo_start='conv_layer_separation' moves the stock W2 experts into the pseudo "
                                 "blocks, which needs them to share the stock experts (pseudo_num_experts None)")
            if separated and mod.so2_conv_1.m_output_pseudo_channels != mod.so2_conv_1.m_output_channels:
                raise ValueError(f"pseudo_start='conv_layer_separation' needs pseudo_hidden_channels = hidden_channels"
                                 f" ({mod.so2_conv_1.m_output_channels}), got "
                                 f"{mod.so2_conv_1.m_output_pseudo_channels}")

    for name, mod in model.named_modules():
        pre = f"{name}." if name else ""
        if isinstance(mod, SO2_Convolution) and mod.pseudo_channels > 0:
            role = conv_role.get(id(mod))
            if role is None:
                raise ValueError(f"{name}: a pseudo SO2_Convolution outside an Edgewise")
            h, hp = mod.m_output_channels, mod.m_output_pseudo_channels
            # m > 0: W1 -> W1_oo; W2 dropped, or moved into W2_op (conv1) / W2_po (conv2)
            for i, m_conv in enumerate(mod.so2_m_conv):
                if isinstance(m_conv.fc, ParityMOLE):       # pseudo experts: only W1_oo has the stock experts
                    key = f"{pre}so2_m_conv.{i}.fc.weights"
                    dst = m_conv.fc.W1_oo
                    w1, _ = _stock_w1_w2(m_conv, stock_tensor(key, dst))
                    dst.copy_(w1)
                    done.add(id(dst))
                    consumed.add(key)
                    report["w2_dropped"].append(key)
                    continue
                for suffix in ("weights", "weight"):
                    key = f"{pre}so2_m_conv.{i}.fc.{suffix}"
                    if key not in target:
                        continue
                    dst = target[key]
                    w1, w2 = _stock_w1_w2(m_conv, stock_tensor(key, dst))
                    b = m_conv.blocks(dst)
                    b["W1_oo"].copy_(w1)
                    if separated:
                        b["W2_op" if role == 1 else "W2_po"].copy_(w2)
                        report["w2_moved"].append(f"{key} -> {'W2_op' if role == 1 else 'W2_po'}")
                    else:
                        report["w2_dropped"].append(key)
                    done.add(id(dst))
                    partial.add(id(dst))
            # m = 0 and the gates: [gates (lmax, H + Hp) | m = 0 outputs]; with the separated start the pseudo
            # gates are the stock gates of the same channels
            extra_new = mod.extra_m0_output_channels or 0
            if extra_new:
                lmax = mod.lmax
                if extra_new != lmax * (h + hp):
                    raise ValueError(f"{name}: {extra_new} gates, expected lmax * (H + Hp) = {lmax * (h + hp)}")
                m0_out = mod.fc_m0.out_features - extra_new
                pairs = _gate_rows(lmax, h, hp) + [(extra_new, lmax * h, m0_out)]
                if separated:
                    pairs += [(l * (h + hp) + h, l * h, h) for l in range(lmax)]
                for suffix in ("weights", "weight", "bias"):
                    if f"{pre}fc_m0.{suffix}" in target:
                        copy_rows(f"{pre}fc_m0.{suffix}", pairs)
            # radial weights: new [m0 o, m0 p, m1, m2, ...] (m > 0 per coefficient [o | p]); stock [m0, m1, m2, ...]
            if mod.rad_func is not None:
                last = [n for n, m in mod.rad_func.named_modules() if isinstance(m, nn.Linear)][-1]
                c, cp = mod.sphere_channels, mod.pseudo_channels
                pairs = [(0, 0, mod.fc_m0.in_features)]
                new_start = mod.fc_m0.in_features + mod.fc_m0_p.in_features
                stock_start = mod.fc_m0.in_features
                for m_conv in mod.so2_m_conv:
                    L = m_conv.num_coefficients
                    pairs += [(new_start + l * (c + cp), stock_start + l * c, c) for l in range(L)]
                    new_start, stock_start = new_start + L * (c + cp), stock_start + L * c
                for suffix in ("weight", "bias"):
                    copy_rows(f"{pre}rad_func.{last}.{suffix}", pairs)
        elif isinstance(mod, SpectralAtomwise) and mod.pseudo_channels > 0:
            pairs = _gate_rows(mod.lmax, mod.hidden_channels, mod.pseudo_hidden_channels)
            for suffix in ("weight", "bias"):
                copy_rows(f"{pre}scalar_mlp.0.{suffix}", pairs)
        elif isinstance(mod, TimeFiLM) and mod.pseudo_channels > 0:
            last = len(mod.mlp) - 1                                       # rows [bias C | scale C | scale_p Cp]
            for suffix in ("weight", "bias"):
                copy_rows(f"{pre}mlp.{last}.{suffix}", [(0, 0, 2 * mod.channels)])
        elif isinstance(mod, EquivariantRMSNormArraySphericalHarmonicsV2) and mod.pseudo_channels > 0:
            if norm_compensation and mod.affine:
                key = f"{pre}affine_weight"
                factor = math.sqrt(mod.num_channels / (mod.num_channels + mod.pseudo_channels))
                target[key].copy_(stock_tensor(key, target[key]) * factor)
                done.add(id(target[key]))
                report["ordinary_rows"].append(f"{key} (x {factor:.4f})")

    for key, dst in target.items():
        if id(dst) in done:
            continue
        if key in stock:
            src = stock[key]
            if src.shape != dst.shape:
                raise ValueError(f"{key}: stock {tuple(src.shape)} vs new {tuple(dst.shape)} and no rule maps it")
            dst.copy_(src.to(dst))
            done.add(id(dst))
            report["copied"].append(key)
    for key, dst in target.items():
        if id(dst) not in done or id(dst) in partial:
            report["new"].append(key)
    unused = [k for k in stock if k not in consumed and (k not in target or id(target[k]) not in done)]
    if unused:
        raise KeyError(f"stock tensors with no place in the new model: {unused[:5]} ({len(unused)} in all)")
    if zero_writers:
        report["zeroed_writers"] = zero_pseudo_writers(model, pseudo_start)
    return report
