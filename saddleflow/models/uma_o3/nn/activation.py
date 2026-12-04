# Ported over from fairchem's UMA: https://github.com/facebookresearch/fairchem/blob/fairchem_core-2.21.0/src/fairchem/core/models/uma/nn/activation.py
# Copied from release fairchem_core-2.21.0 (commit f47a0a6f0f594ea051b70091304864242df933e1). Modified for parity (ordinary and pseudo channels; see git history). fairchem is MIT-licensed; see LICENSE in this directory.

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledSiLU(nn.Module):
    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        self.inplace = inplace
        self.scale_factor = 1.6791767923989418

    def forward(self, inputs):
        return F.silu(inputs, inplace=self.inplace) * self.scale_factor

    def extra_repr(self):
        str = f"scale_factor={self.scale_factor}"
        if self.inplace:
            str = str + ", inplace=True"
        return str


# Reference: https://github.com/facebookresearch/llama/blob/main/llama/model.py#L175
class ScaledSwiGLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = True) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.w = torch.nn.Linear(in_channels, 2 * out_channels, bias=bias)
        self.act = ScaledSiLU()

    def forward(self, inputs):
        w = self.w(inputs)
        w_1 = w.narrow(-1, 0, self.out_channels)
        w_1 = self.act(w_1)
        w_2 = w.narrow(-1, self.out_channels, self.out_channels)
        return w_1 * w_2


# Reference: https://github.com/facebookresearch/llama/blob/main/llama/model.py#L175
class SwiGLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = True) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.w = torch.nn.Linear(in_channels, 2 * out_channels, bias=bias)
        self.act = torch.nn.SiLU()

    def forward(self, inputs):
        w = self.w(inputs)
        w_1 = w.narrow(-1, 0, self.out_channels)
        w_1 = self.act(w_1)
        w_2 = w.narrow(-1, self.out_channels, self.out_channels)
        return w_1 * w_2


class SmoothLeakyReLU(torch.nn.Module):
    def __init__(self, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.alpha = negative_slope

    def forward(self, x):
        x1 = ((1 + self.alpha) / 2) * x
        x2 = ((1 - self.alpha) / 2) * x * (2 * torch.sigmoid(x) - 1)
        return x1 + x2

    def extra_repr(self):
        return f"negative_slope={self.alpha}"


class ScaledSmoothLeakyReLU(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.act = SmoothLeakyReLU(0.2)
        self.scale_factor = 1.531320475574866

    def forward(self, x):
        return self.act(x) * self.scale_factor

    def extra_repr(self):
        return f"negative_slope={self.act.alpha}, scale_factor={self.scale_factor}"


class ScaledSigmoid(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale_factor = 1.8467055342154763

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x) * self.scale_factor


class GateActivation(torch.nn.Module):
    # m_prime -> order is l0m0, l1m0, l2m0.. , l1m1 , l2m1, ... , l1m-1, l2m-1,...
    def __init__(
        self,
        lmax: int,
        mmax: int,
        num_channels: int,
        m_prime: bool = False,
        pseudo_channels: int = 0,
    ) -> None:
        """Parity: with pseudo_channels > 0 the input is [ordinary (num_channels) | pseudo (pseudo_channels)]
        along channels and `gating_scalars` holds lmax * (num_channels + pseudo_channels) gates, so every
        ordinary and pseudo channel gets its own gate at each l >= 1. The gates come from ordinary
        (invariant) scalars, so multiplying either kind by them is allowed. At l = 0 ordinary channels take
        SiLU and pseudo channels the odd activation x * sigmoid(|x|), which keeps their sign flip."""
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.num_channels = num_channels
        self.pseudo_channels = pseudo_channels

        # compute `expand_index` based on `lmax` and `mmax`
        num_components = 0
        for lval in range(1, self.lmax + 1):
            num_m_components = min((2 * lval + 1), (2 * self.mmax + 1))
            num_components = num_components + num_m_components
        expand_index = torch.zeros([num_components]).long()

        self.m_prime = m_prime
        if self.m_prime:
            start_idx = 0
            length = self.lmax
            expand_index[start_idx : (start_idx + length)] = torch.arange(self.lmax)
            start_idx = start_idx + length
            for mval in range(1, self.mmax + 1):
                length = 2 * (self.lmax + 1 - mval)
                expand_index[start_idx : (start_idx + length)] = torch.cat(
                    [
                        torch.arange(mval - 1, self.lmax),
                        torch.arange(mval - 1, self.lmax),
                    ]
                )
                start_idx = start_idx + length
        else:
            start_idx = 0
            for lval in range(1, self.lmax + 1):
                length = min((2 * lval + 1), (2 * self.mmax + 1))
                expand_index[start_idx : (start_idx + length)] = lval - 1
                start_idx = start_idx + length
        self.register_buffer("expand_index", expand_index, persistent=False)

        self.scalar_act = (
            torch.nn.SiLU()
        )  # SwiGLU(self.num_channels, self.num_channels)  # #
        self.gate_act = torch.nn.Sigmoid()  # torch.nn.SiLU() # #

    def forward(self, gating_scalars, input_tensors):
        """
        `gating_scalars`: shape [N, lmax * num_channels]
        `input_tensors`: shape  [N, (lmax + 1) ** 2, num_channels]
        """
        gating_scalars = self.gate_act(gating_scalars).view(
            gating_scalars.shape[0], self.lmax, self.num_channels + self.pseudo_channels
        )

        gating_scalars = torch.index_select(
            gating_scalars, dim=1, index=self.expand_index
        )
        input_tensors_scalars, input_tensors_vectors = input_tensors.split(
            (1, input_tensors.shape[1] - 1), 1
        )

        if self.pseudo_channels > 0:
            scalars_o, scalars_p = input_tensors_scalars.split(
                (self.num_channels, self.pseudo_channels), dim=2
            )
            input_tensors_scalars = torch.cat(
                (self.scalar_act(scalars_o), scalars_p * torch.sigmoid(scalars_p.abs())),
                dim=2,
            )
        else:
            input_tensors_scalars = self.scalar_act(input_tensors_scalars)
        input_tensors_vectors = input_tensors_vectors * gating_scalars

        return torch.cat((input_tensors_scalars, input_tensors_vectors), dim=1)


class ParityGateActivation(torch.nn.Module):
    """Gate for [ordinary (H) | pseudo (Hp)] features whose logits include pseudoscalars (pseudo_gate="parity").

    gating_scalars: (N, lmax (H + Hp) + lmax H) = [even logits (lmax, H + Hp) | odd logits (lmax, H)]. The even
        logits are what GateActivation takes: t_e for the ordinary channels, then t_p, each pseudo channel's own
        gate, per l. The odd logits t_o come from pseudo inputs through a map with no bias, so they flip sign under a
        mirror.
    input_tensors: (N, K, H + Hp), row 0 = l0 m0, the other rows l >= 1 (mapped to l - 1 by `expand_index`).

    With s± = sigmoid(phi(t_e ± t_o)) a mirror swaps s+ and s-, so g_even = (s+ + s-)/2 is invariant (it depends on
    t_o**2) and g_odd = (s+ - s-)/2 is a pseudoscalar. Pseudo channel k is paired with ordinary channel k (k < Hp):
        e' = g_even e + g_odd o,   o' = g_p o + g_odd e,   g_p = mean of sigmoid(phi(t_p ± t_o[:Hp])).
    Ordinary channels k >= Hp get g_even only. With t_o = 0 and scalar_act="odd" this is GateActivation. With Hp = H,
    t_p = t_e and scalar_act="pair" it is the stock gate run on u = e + o and w = e - o, recombined as half-sum
    (ordinary) and half-difference (pseudo).

    logit_act: phi, "identity" (edge gate) or "silu" (feed-forward gate, whose logits pass through SiLU first).
    scalar_act: l = 0 activation, "odd" (SiLU on ordinary, x sigmoid(|x|) on pseudo, as GateActivation) or "pair"
        (SiLU run on e0 ± o0 of each pair, recombined the same way; SiLU's odd part is x/2, so a pseudoscalar alone
        passes linearly and its nonlinearity comes from its ordinary partner, as in the stock model).
    odd_logits: False when no odd logits are given (gating_scalars is the even part only, t_o = 0): the paired l = 0
        activation without the pseudoscalar gate (pseudo_gate="ordinary", pseudo_scalar_act="pair").

    The odd parts are half-differences of O(1) numbers, so the gates and the l = 0 activation are computed in at
    least float32 (under bf16 autocast the logits arrive in bf16, whose spacing near 0.5 is 4e-3) and cast back to
    the features' dtype. Mirror equivariance is exact either way: rounding is the same for s+ and s-.
    """

    def __init__(self, lmax: int, mmax: int, num_channels: int, pseudo_channels: int, m_prime: bool = False,
                 logit_act: str = "identity", scalar_act: str = "odd", odd_logits: bool = True) -> None:
        super().__init__()
        if not 0 < pseudo_channels <= num_channels:
            raise ValueError(f"the parity gate pairs pseudo channel k with ordinary channel k: needs "
                             f"0 < pseudo_channels ({pseudo_channels}) <= num_channels ({num_channels})")
        if logit_act not in ("identity", "silu") or scalar_act not in ("odd", "pair"):
            raise ValueError(f"logit_act {logit_act!r} (identity|silu), scalar_act {scalar_act!r} (odd|pair)")
        ref = GateActivation(lmax, mmax, num_channels, m_prime=m_prime)  # only for its expand_index
        self.register_buffer("expand_index", ref.expand_index.clone(), persistent=False)
        self.lmax, self.mmax, self.m_prime = lmax, mmax, m_prime
        self.num_channels, self.pseudo_channels = num_channels, pseudo_channels
        self.logit_act, self.scalar_act, self.odd_logits = logit_act, scalar_act, odd_logits

    def extra_repr(self) -> str:
        return (f"lmax={self.lmax}, mmax={self.mmax}, num_channels={self.num_channels}, "
                f"pseudo_channels={self.pseudo_channels}, logit_act={self.logit_act}, scalar_act={self.scalar_act}, "
                f"odd_logits={self.odd_logits}")

    def forward(self, gating_scalars: torch.Tensor, input_tensors: torch.Tensor) -> torch.Tensor:
        n, h, hp, L = input_tensors.shape[0], self.num_channels, self.pseudo_channels, self.lmax
        dtype = input_tensors.dtype
        gating_scalars = gating_scalars.to(torch.promote_types(gating_scalars.dtype, torch.float32))
        if self.odd_logits:
            z_even, z_odd = gating_scalars.split((L * (h + hp), L * h), dim=-1)
            z_even = z_even.reshape(n, L, h + hp)       # reshape, not view: the split slices are not contiguous
            t_e, t_p = z_even[..., :h], z_even[..., h:]
            t_o = z_odd.reshape(n, L, h)
            t_o_p = t_o[..., :hp]
            # the four gate families in one sigmoid and one row expansion: [s+ (H) | s- (H) | p+ (Hp) | p- (Hp)]
            z = torch.cat((t_e + t_o, t_e - t_o, t_p + t_o_p, t_p - t_o_p), dim=-1)
        else:
            z = gating_scalars.reshape(n, L, h + hp)
        if self.logit_act == "silu":
            z = F.silu(z)
        gates = torch.sigmoid(z).index_select(1, self.expand_index)

        x0, xv = input_tensors.split((1, input_tensors.shape[1] - 1), dim=1)
        e0, o0 = x0.split((h, hp), dim=-1)
        ev, ov = xv.split((h, hp), dim=-1)

        # l >= 1: paired ordinary channels take g_odd * (their pseudo partner); unpaired ones only g_even
        if self.odd_logits:
            s_plus, s_minus, p_plus, p_minus = gates.split((h, h, hp, hp), dim=-1)
            g_even, g_odd = (0.5 * (s_plus + s_minus)).to(dtype), (0.5 * (s_plus - s_minus)).to(dtype)
            g_p, g_odd_p = (0.5 * (p_plus + p_minus)).to(dtype), g_odd[..., :hp]
            e_v = g_even[..., :hp] * ev[..., :hp] + g_odd_p * ov
            if hp < h:
                e_v = torch.cat((e_v, g_even[..., hp:] * ev[..., hp:]), dim=-1)
            o_v = g_p * ov + g_odd_p * ev[..., :hp]
            v = torch.cat((e_v, o_v), dim=-1)
        else:
            v = gates.to(dtype) * xv

        # l = 0
        if self.scalar_act == "pair":
            wide = torch.promote_types(dtype, torch.float32)
            e0p, o0w = e0[..., :hp].to(wide), o0.to(wide)
            fu, fw = F.silu(e0p + o0w), F.silu(e0p - o0w)
            e_0 = (0.5 * (fu + fw)).to(dtype)
            if hp < h:
                e_0 = torch.cat((e_0, F.silu(e0[..., hp:])), dim=-1)
            o_0 = (0.5 * (fu - fw)).to(dtype)
        else:
            e_0 = F.silu(e0)
            o_0 = o0 * torch.sigmoid(o0.abs())

        return torch.cat((torch.cat((e_0, o_0), dim=-1), v), dim=1)


class S2Activation(torch.nn.Module):
    """
    Assume we only have one resolution
    """

    def __init__(self, lmax: int, mmax: int, SO3_grid) -> None:
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.act = torch.nn.SiLU()
        self.SO3_grid = SO3_grid

    def forward(self, inputs):
        to_grid_mat = self.SO3_grid["lmax_mmax"].get_to_grid_mat()
        from_grid_mat = self.SO3_grid["lmax_mmax"].get_from_grid_mat()
        x_grid = torch.einsum("bai, zic -> zbac", to_grid_mat, inputs)
        x_grid = self.act(x_grid)
        return torch.einsum("bai, zbac -> zic", from_grid_mat, x_grid)


class SeparableS2Activation(torch.nn.Module):
    def __init__(self, lmax: int, mmax: int, SO3_grid) -> None:
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.scalar_act = torch.nn.SiLU()
        self.s2_act = S2Activation(self.lmax, self.mmax, SO3_grid)

    def forward(self, input_scalars, input_tensors):
        output_scalars = self.scalar_act(input_scalars)
        output_scalars = output_scalars.reshape(
            output_scalars.shape[0], 1, output_scalars.shape[-1]
        )
        output_tensors = self.s2_act(input_tensors)
        return torch.cat(
            (
                output_scalars,
                output_tensors.narrow(1, 1, output_tensors.shape[1] - 1),
            ),
            dim=1,
        )


class S2Activation_M(torch.nn.Module):
    """
    Assume we only have one resolution
    """

    def __init__(self, lmax: int, mmax: int, SO3_grid, to_m: torch.Tensor) -> None:
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.act = torch.nn.SiLU()
        self.SO3_grid = SO3_grid
        to_grid_mat = self.SO3_grid["lmax_mmax"].get_to_grid_mat()
        to_grid_mat_m = torch.einsum("ji,bai->jba", to_m, to_grid_mat)
        self.register_buffer("to_grid_mat_m", to_grid_mat_m, persistent=False)
        from_grid_mat = self.SO3_grid["lmax_mmax"].get_from_grid_mat()
        from_grid_mat_m = torch.einsum("ji,bai->baj", to_m, from_grid_mat)
        self.register_buffer("from_grid_mat_m", from_grid_mat_m, persistent=False)

    def forward(self, inputs):
        x_grid = torch.einsum("iba, zic -> zbac", self.to_grid_mat_m, inputs)
        x_grid = self.act(x_grid)
        return torch.einsum("bai, zbac -> zic", self.from_grid_mat_m, x_grid)


class SeparableS2Activation_M(torch.nn.Module):
    def __init__(self, lmax: int, mmax: int, SO3_grid, to_m) -> None:
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.scalar_act = torch.nn.SiLU()
        self.s2_act = S2Activation_M(self.lmax, self.mmax, SO3_grid, to_m)

    def forward(self, input_scalars, input_tensors):
        output_scalars = self.scalar_act(input_scalars)
        output_scalars = output_scalars.reshape(
            output_scalars.shape[0], 1, output_scalars.shape[-1]
        )
        output_tensors = self.s2_act(input_tensors)
        return torch.cat(
            (
                output_scalars,
                output_tensors.narrow(1, 1, output_tensors.shape[1] - 1),
            ),
            dim=1,
        )
