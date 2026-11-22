"""Read state dicts saved with the split parity layout of the m > 0 SO(2) convolutions (before the merged layout).

The split layout had two layers per order m > 0: `fc` on the ordinary inputs, with output rows [W1_oo | W2_op], and
`fc_p` on the pseudo inputs, with output rows [W1_pp | W2_po]; each input and output kind had its own coefficient-major
layout (l * C + c), and the radial weights came in the order [m0 o, m0 p, m1 o, m1 p, ...]. The merged layout
(SO2_m_Conv) has one `fc` holding [[W1_oo, W2_po], [W2_op, -W1_pp]] with [ordinary | pseudo] channels per coefficient on
both sides, and radial weights [m0 o, m0 p, m1, m2, ...] with each m > 0 block in that same per-coefficient layout. The
two compute the same function; `from_split_layout` rearranges a state dict from the first to the second.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .nn.so2_layers import SO2_Convolution


def is_split_layout(state: dict[str, torch.Tensor]) -> bool:
    return any(".fc_p." in k for k in state)


def _last_linear(conv: SO2_Convolution) -> str:
    return [n for n, m in conv.rad_func.named_modules() if isinstance(m, nn.Linear)][-1]


@torch.no_grad()
def from_split_layout(model: nn.Module, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A copy of `state` (key names of `model`) with every pseudo SO(2) convolution of `model` rearranged from the
    split to the merged layout. Tensors of convolutions already in the merged layout are left alone."""
    state = dict(state)
    for name, conv in model.named_modules():
        if not isinstance(conv, SO2_Convolution) or conv.pseudo_channels == 0:
            continue
        pre = f"{name}." if name else ""
        c, cp = conv.sphere_channels, conv.pseudo_channels
        h, hp = conv.m_output_channels, conv.m_output_pseudo_channels
        converted = False
        for i, m_conv in enumerate(conv.so2_m_conv):
            L = m_conv.num_coefficients
            for suffix in ("weights", "weight"):
                k_fc, k_p = f"{pre}so2_m_conv.{i}.fc.{suffix}", f"{pre}so2_m_conv.{i}.fc_p.{suffix}"
                if k_p not in state:
                    continue
                fc, fc_p = state[k_fc], state.pop(k_p)
                lead = fc.shape[:-2]
                w1_oo, w2_op = fc.split((L * h, L * hp), dim=-2)
                w1_pp, w2_po = fc_p.split((L * hp, L * h), dim=-2)
                merged = fc.new_empty(*lead, L * (h + hp), L * (c + cp))
                b = m_conv.blocks(merged)
                b["W1_oo"].copy_(w1_oo.reshape(*lead, L, h, L, c))
                b["W2_po"].copy_(w2_po.reshape(*lead, L, h, L, cp))
                b["W2_op"].copy_(w2_op.reshape(*lead, L, hp, L, c))
                b["neg_W1_pp"].copy_(-w1_pp.reshape(*lead, L, hp, L, cp))
                state[k_fc] = merged
                converted = True
        if converted and conv.rad_func is not None:
            sizes = [conv.fc_m0.in_features, conv.fc_m0_p.in_features]
            for m_conv in conv.so2_m_conv:
                sizes += [m_conv.num_coefficients * c, m_conv.num_coefficients * cp]
            for suffix in ("weight", "bias"):
                key = f"{pre}rad_func.{_last_linear(conv)}.{suffix}"
                parts = list(state[key].split(sizes, dim=0))
                new = parts[:2]
                for j, m_conv in enumerate(conv.so2_m_conv):
                    L = m_conv.num_coefficients
                    o, p = parts[2 + 2 * j], parts[3 + 2 * j]
                    rest = o.shape[1:]
                    new.append(torch.cat((o.reshape(L, c, *rest), p.reshape(L, cp, *rest)), dim=1)
                               .reshape(L * (c + cp), *rest))
                state[key] = torch.cat(new, dim=0)
    if is_split_layout(state):
        raise KeyError(f"split-layout tensors left with no convolution of the model to take them: "
                       f"{[k for k in state if '.fc_p.' in k][:5]}")
    return state
