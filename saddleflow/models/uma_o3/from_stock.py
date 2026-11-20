"""Start a model whose backbone is uma_o3 with pseudo channels from a stock state dict (such as FM2's release).

The stock model's ordinary-to-ordinary quarter-turn W2 (the second half of every m > 0 `fc`) is the one term the
parity design forbids, so it is dropped: the ordinary stream starts as the stock model with W2 = 0. Every other
stock tensor is copied, into the ordinary rows of the tensors that grew pseudo rows. The new pseudo weights keep
their random initialisation, except the writers (LoRA-style, see `zero_pseudo_writers`), which start at zero so that
nothing pseudo reaches the ordinary stream or the per-atom pseudo channels until training moves them.

Tensors are matched by name and by the module they belong to, never by shape: with pseudo widths equal to the
ordinary ones, the stock `fc` has the same shape as the new one but a different meaning for its second half.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..time_film import TimeFiLM
from .escn_md_block import SpectralAtomwise, eSCNMD_Block
from .nn.layer_norm import EquivariantRMSNormArraySphericalHarmonicsV2
from .nn.so2_layers import SO2_Convolution, SO2_m_Conv


def _weight(layer: nn.Module) -> torch.Tensor:
    """The weight of a Linear (out, in) or of a MOLE (experts, out, in)."""
    return layer.weights if hasattr(layer, "weights") else layer.weight


def _rows(t: torch.Tensor, start: int, length: int) -> torch.Tensor:
    """Output rows of a weight ((..., out, in)) or of a bias ((out,))."""
    return t.narrow(t.dim() - 2 if t.dim() >= 2 else 0, start, length)


def _gate_rows(lmax: int, c: int, cp: int) -> list[tuple[int, int, int]]:
    """(new start, stock start, length) of the ordinary gates: gates are laid out (lmax, C [+ Cp])."""
    return [(l * (c + cp), l * c, c) for l in range(lmax)]


@torch.no_grad()
def zero_pseudo_writers(module: nn.Module) -> list[str]:
    """Zero the "writers": the pseudo weights that get a nonzero input at the start and send their output into the
    ordinary stream or into the per-atom pseudo channels. Those are, in each block's second SO(2) convolution,
    `fc`'s W2 rows (ordinary hidden -> pseudo) and `fc_p` (pseudo hidden -> pseudo (W1) and -> ordinary (W2)); their
    input, the pseudo part of the edge message, comes from the first convolution's random W2 rows (ordinary ->
    pseudo). With them at zero the per-atom pseudo channels stay zero, so every other pseudo weight sees a zero
    input and changes nothing at the start, and keeps its random value: the readers of the per-atom pseudo channels
    (both convolutions' `fc_m0_p`, the first one's `fc_p`, the feed-forward `weight_p`s). As with LoRA's B = 0, A
    random, the writers get a gradient on the first step and the readers once the writers have moved. Returns the
    zeroed parameter names."""
    zeroed = []
    for name, block in module.named_modules():
        if not isinstance(block, eSCNMD_Block) or getattr(block, "pseudo_channels", 0) == 0:
            continue
        for i, m_conv in enumerate(block.edge_wise.so2_conv_2.so2_m_conv):
            _rows(_weight(m_conv.fc), m_conv.out_channels_half, m_conv.out_pseudo_half).zero_()
            _weight(m_conv.fc_p).zero_()
            zeroed += [f"{name}.edge_wise.so2_conv_2.so2_m_conv.{i}.fc[W2 rows]",
                       f"{name}.edge_wise.so2_conv_2.so2_m_conv.{i}.fc_p"]
    if not zeroed:
        raise ValueError("no uma_o3 block with pseudo channels found")
    return zeroed


@torch.no_grad()
def load_stock_state(model: nn.Module, stock: dict[str, torch.Tensor], *, norm_compensation: bool = True,
                     zero_writers: bool = True) -> dict[str, list[str]]:
    """Load the stock state dict `stock` (same key names as `model` with pseudo_channels = 0) into `model`.

    norm_compensation: the RMS statistic of every norm runs over ordinary and pseudo channels, so with zero pseudo
        channels it is smaller than the stock one by C / (C + Cp); scaling the ordinary norm weights by
        sqrt(C / (C + Cp)) makes the loaded model start exactly as the stock model with W2 = 0.
    zero_writers: zero the pseudo writers (zero_pseudo_writers) after loading.

    Returns what was done, by kind: copied, ordinary rows of a grown tensor, W2 dropped, new (left at their
    initialisation), zeroed writers.
    """
    target = model.state_dict(keep_vars=True)      # every name of every saved tensor (shared ones repeat)
    report = {"copied": [], "ordinary_rows": [], "w2_dropped": [], "new": [], "zeroed_writers": []}
    done: set[int] = set()             # id() of target tensors already written (shared tensors have several names)

    def stock_tensor(key):
        if key not in stock:
            raise KeyError(f"{key} is not in the stock state dict")
        return stock[key]

    def copy_rows(key, pairs):
        dst, src = target[key], stock_tensor(key).to(target[key].device, target[key].dtype)
        for dst_start, src_start, length in pairs:
            _rows(dst, dst_start, length).copy_(_rows(src, src_start, length))
        done.add(id(dst))
        report["ordinary_rows"].append(key)

    for name, mod in model.named_modules():
        pre = f"{name}." if name else ""
        if isinstance(mod, SO2_m_Conv) and mod.pseudo_channels > 0:
            for suffix in ("weights", "weight"):
                key = f"{pre}fc.{suffix}"
                if key in target:
                    copy_rows(key, [(0, 0, mod.out_channels_half)])       # W1 -> ordinary; stock W2 dropped
                    report["ordinary_rows"].pop()
                    report["w2_dropped"].append(key)
        elif isinstance(mod, SO2_Convolution) and mod.pseudo_channels > 0:
            extra_new = mod.extra_m0_output_channels or 0
            if extra_new:
                lmax, c, cp = mod.lmax, mod.m_output_channels, mod.m_output_pseudo_channels
                if extra_new != lmax * (c + cp):
                    raise ValueError(f"{name}: {extra_new} gates, expected lmax * (C + Cp) = {lmax * (c + cp)}")
                m0_out = mod.fc_m0.out_features - extra_new
                pairs = _gate_rows(lmax, c, cp) + [(extra_new, lmax * c, m0_out)]   # [gates | m = 0 outputs]
                for suffix in ("weights", "weight", "bias"):
                    if f"{pre}fc_m0.{suffix}" in target:
                        copy_rows(f"{pre}fc_m0.{suffix}", pairs)
            if mod.rad_func is not None:
                last = [n for n, m in mod.rad_func.named_modules() if isinstance(m, nn.Linear)][-1]
                sizes = mod.edge_split_sizes                              # [m0_o, m0_p, m1_o, m1_p, ...]
                starts = [sum(sizes[:i]) for i in range(len(sizes))]
                stock_starts = [sum(sizes[0:i:2]) for i in range(0, len(sizes), 2)]
                pairs = [(starts[i], stock_starts[i // 2], sizes[i]) for i in range(0, len(sizes), 2)]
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
                target[key].copy_(stock_tensor(key).to(target[key]) * factor)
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
        if id(dst) not in done:
            report["new"].append(key)
    unused = [k for k in stock if k not in target or id(target[k]) not in done]
    if unused:
        raise KeyError(f"stock tensors with no place in the new model: {unused[:5]} ({len(unused)} in all)")
    if zero_writers:
        report["zeroed_writers"] = zero_pseudo_writers(model)
    return report
