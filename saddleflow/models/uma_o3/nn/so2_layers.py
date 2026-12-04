# Ported over from fairchem's UMA: https://github.com/facebookresearch/fairchem/blob/fairchem_core-2.21.0/src/fairchem/core/models/uma/nn/so2_layers.py
# Copied from release fairchem_core-2.21.0 (commit f47a0a6f0f594ea051b70091304864242df933e1). Modified for parity (ordinary and pseudo channels; see git history). fairchem is MIT-licensed; see LICENSE in this directory.

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import copy
import math
import os
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.nn import Linear

from fairchem.core.models.uma.nn.radial import RadialMLP

if TYPE_CHECKING:
    from fairchem.core.models.uma.common.so3 import CoefficientMapping


def _fuse_selected(name: str) -> bool:
    """SADDLEFLOW_FUSE_PARITY: 1 (default) compiles every fused_on_cuda function, 0 none, and a comma-separated list
    of names only those (gather_parity_message, parity_conv_inputs, parity_conv_output)."""
    value = os.environ.get("SADDLEFLOW_FUSE_PARITY", "1").strip()
    if value in ("0", "1"):
        return value == "1"
    names = {v.strip() for v in value.split(",") if v.strip()}
    unknown = names - FUSED_NAMES
    if unknown:
        raise ValueError(f"SADDLEFLOW_FUSE_PARITY: unknown names {sorted(unknown)}; expected {sorted(FUSED_NAMES)}")
    return name in names


FUSED_NAMES: set[str] = set()


def fused_on_cuda(fn):
    """`fn` run through torch.compile when its first argument is a CUDA tensor, and eagerly otherwise. Used for the
    copies around the parity matmuls (gathers, splits, the radial product, the quarter-turn, concatenations): each is
    cheap in arithmetic but writes a whole edge tensor, and compiled they fuse into a few kernels. Set
    SADDLEFLOW_FUSE_PARITY=0 to run them eagerly everywhere, or to a comma-separated list of names (the function's
    name without its leading underscore) to compile only those."""
    compiled = torch.compile(fn)  # compiles on its first call
    name = fn.__name__.lstrip("_")
    FUSED_NAMES.add(name)

    def run(*args):
        if args[0].is_cuda and _fuse_selected(name):
            return compiled(*args)
        return fn(*args)

    run.eager = fn
    return run


def rotate_parity_input(x_m: torch.Tensor, c: int) -> torch.Tensor:
    """x_m (E, 2, L, C + Cp), the (a, b) halves of one order with [ordinary | pseudo] channels, to the input of the
    merged matmul, xi = [o | i p] as (E, 2, L (C + Cp)), with i (a, b) = (-b, a)."""
    x_p = x_m[..., c:]
    xi = torch.cat((x_m[..., :c], torch.stack((-x_p[:, 1], x_p[:, 0]), dim=1)), dim=-1)
    return xi.reshape(x_m.shape[0], 2, -1)


def rotate_parity_output(y: torch.Tensor, h: int, num_coefficients: int) -> torch.Tensor:
    """y (E, 2, L (H + Hp)), the output [o_out | q] of the merged matmul, to [o_out | i q] as (E, 2 L, H + Hp)."""
    y = y.view(y.shape[0], 2, num_coefficients, -1)
    q = y[..., h:]
    y = torch.cat((y[..., :h], torch.stack((-q[:, 1], q[:, 0]), dim=1)), dim=-1)
    return y.view(y.shape[0], 2 * num_coefficients, -1)


@fused_on_cuda
def _parity_conv_inputs(
    x: torch.Tensor,
    x_edge: torch.Tensor | None,
    m_split_sizes: list[int],
    edge_split_sizes: list[int],
    c: int,
) -> list[torch.Tensor]:
    """The inputs of every matmul of a parity SO2_Convolution: [m0 ordinary (E, L0 C), m0 pseudo (E, L0 Cp),
    xi for m = 1 (E, 2, L1 (C + Cp)), m = 2, ...], each multiplied by its radial weights when `x_edge` is given."""
    num_edges, width = x.shape[0], x.shape[2]
    x_by_m = x.split(m_split_sizes, dim=1)
    x_0_o = x_by_m[0][..., :c].reshape(num_edges, -1)
    x_0_p = x_by_m[0][..., c:].reshape(num_edges, -1)
    if x_edge is not None:
        x_edge_by_m = x_edge.split(edge_split_sizes, dim=1)
        x_0_o = x_0_o * x_edge_by_m[0]
        x_0_p = x_0_p * x_edge_by_m[1]
    out = [x_0_o, x_0_p]
    for j, x_m in enumerate(x_by_m[1:]):
        x_m = x_m.view(num_edges, 2, -1, width)
        if x_edge is not None:
            x_m = x_m * x_edge_by_m[j + 2].view(num_edges, 1, x_m.shape[2], width)
        out.append(rotate_parity_input(x_m, c))
    return out


@fused_on_cuda
def _parity_conv_output(
    x_0_o: torch.Tensor,
    x_0_p: torch.Tensor,
    ys: list[torch.Tensor],
    num_coefficients: list[int],
    h: int,
    hp: int,
) -> torch.Tensor:
    """The output (E, coefficients, H + Hp) of a parity SO2_Convolution from the outputs of its matmuls."""
    num_edges = x_0_o.shape[0]
    out = [torch.cat((x_0_o.view(num_edges, -1, h), x_0_p.view(num_edges, -1, hp)), dim=2)]
    for y, L in zip(ys, num_coefficients):
        out.append(rotate_parity_output(y, h, L))
    return torch.cat(out, dim=1)


class SO2_m_Conv(torch.nn.Module):
    """
    SO(2) Conv: Perform an SO(2) convolution on features corresponding to +- m

    Args:
        m (int):                    Order of the spherical harmonic coefficients
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels used during the SO(2) conv
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
    """

    def __init__(
        self,
        m: int,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        pseudo_channels: int = 0,
        m_output_pseudo_channels: int = 0,
    ) -> None:
        super().__init__()

        self.m = m
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.pseudo_channels = pseudo_channels
        self.m_output_pseudo_channels = m_output_pseudo_channels
        assert (pseudo_channels > 0) == (m_output_pseudo_channels > 0)

        assert self.mmax >= m
        num_coefficents = self.lmax - m + 1
        num_channels = num_coefficents * self.sphere_channels

        self.out_channels_half = self.m_output_channels * (
            num_channels // self.sphere_channels
        )
        if self.pseudo_channels == 0:
            self.fc = Linear(
                num_channels,
                2 * self.out_channels_half,
                bias=False,
            )
            self.fc.weight.data.mul_(1 / math.sqrt(2))
        else:
            # Parity. Write an order-m pair as z = a + i b, o for ordinary and p for pseudo. A mirror
            # through the bond allows W1 z, which keeps the kind, and i W2 z (the quarter-turn), which
            # switches it:
            #     o_out = W1_oo o + i W2_po p,      p_out = W1_pp p + i W2_op o.
            # All four maps are one matmul on xi = [o | i p]:
            #     [o_out | q] = M xi,   M = [[W1_oo, W2_po], [W2_op, -W1_pp]],   p_out = i q,
            # with i (a, b) = (-b, a). `fc` holds M (no zero blocks, so no wasted work). Its columns are the
            # input coefficients with [ordinary | pseudo] channels each, l * (C + Cp) + c, and its rows the
            # output coefficients with [ordinary | pseudo] channels each, l * (C_out + Cp_out) + c: the
            # layout of the edge tensor, so neither side is split by kind. `blocks` views M by kind.
            self.num_coefficients = num_coefficents
            self.fc = Linear(
                num_coefficents * (self.sphere_channels + self.pseudo_channels),
                num_coefficents * (self.m_output_channels + self.m_output_pseudo_channels),
                bias=False,
            )
            self.fc.weight.data.mul_(1 / math.sqrt(2))

    def blocks(self, w: torch.Tensor) -> dict[str, torch.Tensor]:
        """Views of the merged weight `w` ((..., out, in), the weight of `fc` or of one of its experts) by kind:
        {"W1_oo", "W2_po", "W2_op", "neg_W1_pp"}, each (..., L, C_out or Cp_out, L, C_in or Cp_in). "neg_W1_pp" is
        -W1_pp as stored."""
        L = self.num_coefficients
        c, cp = self.sphere_channels, self.pseudo_channels
        h, hp = self.m_output_channels, self.m_output_pseudo_channels
        v = w.view(*w.shape[:-2], L, h + hp, L, c + cp)
        return {
            "W1_oo": v[..., :h, :, :c],
            "W2_po": v[..., :h, :, c:],
            "W2_op": v[..., h:, :, :c],
            "neg_W1_pp": v[..., h:, :, c:],
        }

    def forward(self, x_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_m = self.fc(x_m)
        x_r_0, x_i_0, x_r_1, x_i_1 = x_m.reshape(
            x_m.shape[0], -1, self.out_channels_half
        ).split(1, dim=1)
        x_m_r = x_r_0 - x_i_1  # x_r[:, 0] - x_i[:, 1]
        x_m_i = x_r_1 + x_i_0  # x_r[:, 1] + x_i[:, 0]
        return (
            x_m_r.view(x_m.shape[0], -1, self.m_output_channels),
            x_m_i.view(x_m.shape[0], -1, self.m_output_channels),
        )

    def forward_parity(self, x_m: torch.Tensor) -> torch.Tensor:
        """x_m: (E, 2, L, C_in + Cp_in), the (a, b) halves of one order with [ordinary | pseudo] channels.
        Returns (E, 2 L, C_out + Cp_out), the (a, b) halves of the output in the same layout, with the sign
        convention of `forward`: (W1 + i W2)(a + i b) = (W1 a - W2 b) + i (W1 b + W2 a)."""
        y = self.fc(rotate_parity_input(x_m, self.sphere_channels))
        return rotate_parity_output(y, self.m_output_channels, self.num_coefficients)


@torch.no_grad()
def match_split_init_(module: torch.nn.Module, mole: bool) -> None:
    """Rescale each block of every merged m > 0 `fc` in `module` to the initial scale it had as a layer of its own
    (before the merged layout): a fresh merged layer is initialised for the fan-in of [ordinary | pseudo], L (C + Cp),
    while the ordinary-input blocks were initialised for L C and the pseudo-input blocks for L Cp. The init bound goes
    as 1 / sqrt(fan-in). mole: rescale the mixture-of-experts layers (`weights`) if True, else the plain Linear ones
    (`weight`); the backbone calls this once for each kind, right after creating the layers of that kind."""
    seen = set()
    for mod in module.modules():
        if not isinstance(mod, SO2_m_Conv) or mod.pseudo_channels == 0:
            continue
        w = getattr(mod.fc, "weights" if mole else "weight", None)
        if w is None or id(w) in seen:
            continue
        seen.add(id(w))
        c, cp = mod.sphere_channels, mod.pseudo_channels
        b = mod.blocks(w)
        for kind in ("W1_oo", "W2_op"):
            b[kind].mul_(math.sqrt((c + cp) / c))
        for kind in ("W2_po", "neg_W1_pp"):
            b[kind].mul_(math.sqrt((c + cp) / cp))


class SO2_m_Conv_Block(torch.nn.Module):
    """
    SO(2) Conv with block-diagonal matrix formulation for m > 0.

    Uses a single larger GEMM instead of the standard approach:
        [x_real, x_imag] @ [[W1, -W2], [W2, W1]]^T

    Produces identical results to SO2_m_Conv but with better tensor
    core utilization (1.3-1.5x faster).

    Args:
        m (int):                    Order of the spherical harmonic coefficients
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
    """

    def __init__(
        self,
        m: int,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
    ) -> None:
        super().__init__()

        self.m = m
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax

        assert self.mmax >= m
        num_coefficents = self.lmax - m + 1
        num_channels = num_coefficents * self.sphere_channels

        self.out_channels_half = self.m_output_channels * (
            num_channels // self.sphere_channels
        )
        self.in_size = num_channels
        self.num_l = self.out_channels_half // self.m_output_channels

        self.fc = Linear(
            num_channels,
            2 * self.out_channels_half,
            bias=False,
        )
        self.fc.weight.data.mul_(1 / math.sqrt(2))

        self.register_buffer("_w_block", None, persistent=False)

    @torch.no_grad()
    def _build_w_block(self) -> None:
        """
        Build and cache the block matrix from fc weights.

        Converts from standard weight layout to block matrix:
            [[W1, -W2], [W2, W1]]
        """
        W1, W2 = self.fc.weight.split(self.out_channels_half, dim=0)
        self._w_block = torch.cat(
            [
                torch.cat([W1, -W2], dim=1),
                torch.cat([W2, W1], dim=1),
            ],
            dim=0,
        ).contiguous()

    def forward(self, x_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass using block matrix GEMM.

        Args:
            x_m: [E, 2, in_size] where dim 1 is [real, imag]

        Returns:
            (out_real, out_imag): each [E, num_l, m_output_channels]
        """
        if self._w_block is None:
            self._build_w_block()

        x_cat = x_m.flatten(1)
        out_cat = x_cat @ self._w_block.T

        return out_cat.view(-1, 2, self.num_l, self.m_output_channels).unbind(1)


class SO2_Conv1_WithRadialBlock(torch.nn.Module):
    """
    First SO2 convolution using block-diagonal GEMM for m > 0.

    Replaces SO2_Convolution for conv1 (external radial weights,
    extra m0 gating channels). Always returns (output, gating).

    Args:
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
        mappingReduced (CoefficientMapping): Coefficient mapping
        extra_m0_output_channels (int): Extra channels for gating
        edge_channels_list (list[int]): Edge embedding channels
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
        extra_m0_output_channels: int,
        edge_channels_list: list[int],
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced
        self.extra_m0_output_channels = extra_m0_output_channels

        num_channels_m0 = (lmax + 1) * sphere_channels

        m0_output_channels = (
            m_output_channels * (num_channels_m0 // sphere_channels)
            + extra_m0_output_channels
        )
        self.fc_m0 = Linear(num_channels_m0, m0_output_channels)
        num_channels_rad = self.fc_m0.in_features

        self.so2_m_conv = nn.ModuleList()
        for m in range(1, mmax + 1):
            self.so2_m_conv.append(
                SO2_m_Conv_Block(
                    m,
                    sphere_channels,
                    m_output_channels,
                    lmax,
                    mmax,
                )
            )
            num_channels_rad += self.so2_m_conv[-1].fc.in_features

        edge_channels_list = copy.deepcopy(edge_channels_list)
        edge_channels_list.append(int(num_channels_rad))
        self.rad_func = RadialMLP(edge_channels_list)

        self.m_split_sizes = [mappingReduced.m_size[0]] + (
            torch.tensor(mappingReduced.m_size[1:]) * 2
        ).tolist()
        self.edge_split_sizes = [self.fc_m0.in_features] + [
            mod.fc.in_features for mod in self.so2_m_conv
        ]

    def forward(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input features [E, coeffs, channels]
            x_edge: Precomputed radial embeddings [E, radial_features]

        Returns:
            (output, gating): output [E, coeffs, m_output_channels],
                gating [E, extra_m0_output_channels]
        """
        x_edge_by_m = x_edge.split(self.edge_split_sizes, dim=1)
        x_by_m = x.split(self.m_split_sizes, dim=1)
        num_edges = x.shape[0]

        # m=0: apply radial, linear, split gating
        x_0 = x_by_m[0].view(num_edges, -1) * x_edge_by_m[0]
        x_0 = self.fc_m0(x_0)
        x_0_extra, x_0 = x_0.split(
            (
                self.extra_m0_output_channels,
                self.fc_m0.out_features - self.extra_m0_output_channels,
            ),
            -1,
        )
        out = [x_0.view(num_edges, -1, self.m_output_channels)]

        # m>0: apply radial, block GEMM
        for m in range(1, self.mmax + 1):
            x_m = x_by_m[m].view(num_edges, 2, -1)
            x_m = x_m * x_edge_by_m[m].unsqueeze(1)
            x_m = self.so2_m_conv[m - 1](x_m)
            out.extend(x_m)

        return torch.cat(out, dim=1), x_0_extra


class SO2_Conv2_InternalBlock(torch.nn.Module):
    """
    Second SO2 convolution using block-diagonal GEMM for m > 0.

    Replaces SO2_Convolution for conv2 (internal weights, no radial,
    no extra m0 channels). Always returns a single tensor.

    Args:
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
        mappingReduced (CoefficientMapping): Coefficient mapping
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced

        num_channels_m0 = (lmax + 1) * sphere_channels

        self.fc_m0 = Linear(num_channels_m0, m_output_channels * (lmax + 1))

        self.so2_m_conv = nn.ModuleList()
        for m in range(1, mmax + 1):
            self.so2_m_conv.append(
                SO2_m_Conv_Block(
                    m,
                    sphere_channels,
                    m_output_channels,
                    lmax,
                    mmax,
                )
            )

        self.m_split_sizes = [mappingReduced.m_size[0]] + (
            torch.tensor(mappingReduced.m_size[1:]) * 2
        ).tolist()

    def forward(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass -- internal weights only, no radial.

        Args:
            x: [E, coeffs, channels]
            x_edge: Unused. Accepted for call-site compatibility
                with Edgewise.

        Returns:
            Output features [E, coeffs, m_output_channels]
        """
        x_by_m = x.split(self.m_split_sizes, dim=1)
        num_edges = x.shape[0]

        # m=0: just linear
        x_0 = x_by_m[0].view(num_edges, -1)
        x_0 = self.fc_m0(x_0)
        out = [x_0.view(num_edges, -1, self.m_output_channels)]

        # m>0: block GEMM
        for m in range(1, self.mmax + 1):
            x_m = x_by_m[m].view(num_edges, 2, -1)
            x_m = self.so2_m_conv[m - 1](x_m)
            out.extend(x_m)

        return torch.cat(out, dim=1)


def convert_so2_conv1(
    old: SO2_Convolution,
) -> SO2_Conv1_WithRadialBlock:
    """
    Convert an SO2_Convolution (conv1) to SO2_Conv1_WithRadialBlock.

    Replaces SO2_m_Conv with SO2_m_Conv_Block for block-diagonal
    GEMM. Weights transfer via load_state_dict (identical keys).
    Block matrices are eagerly built.

    Args:
        old: Initialized SO2_Convolution with internal_weights=False
            and extra_m0_output_channels set.

    Returns:
        SO2_Conv1_WithRadialBlock with identical weights.
    """
    assert old.rad_func is not None, (
        "convert_so2_conv1 requires an SO2_Convolution with a RadialMLP "
        "(internal_weights=False). Got an SO2_Convolution without rad_func, "
        "which means it was created with internal_weights=True."
    )
    device = old.fc_m0.weight.device
    new = SO2_Conv1_WithRadialBlock(
        sphere_channels=old.sphere_channels,
        m_output_channels=old.m_output_channels,
        lmax=old.lmax,
        mmax=old.mmax,
        mappingReduced=old.mappingReduced,
        extra_m0_output_channels=old.extra_m0_output_channels,
        edge_channels_list=old.edge_channels_list,
    )
    new.load_state_dict(old.state_dict())
    for m_conv in new.so2_m_conv:
        m_conv._build_w_block()
    return new.to(device)


def convert_so2_conv2(
    old: SO2_Convolution,
) -> SO2_Conv2_InternalBlock:
    """
    Convert an SO2_Convolution (conv2) to SO2_Conv2_InternalBlock.

    Replaces SO2_m_Conv with SO2_m_Conv_Block for block-diagonal
    GEMM. Weights transfer via load_state_dict (identical keys).
    Block matrices are eagerly built.

    Args:
        old: Initialized SO2_Convolution with internal_weights=True
            and no extra_m0_output_channels.

    Returns:
        SO2_Conv2_InternalBlock with identical weights.
    """
    device = old.fc_m0.weight.device
    new = SO2_Conv2_InternalBlock(
        sphere_channels=old.sphere_channels,
        m_output_channels=old.m_output_channels,
        lmax=old.lmax,
        mmax=old.mmax,
        mappingReduced=old.mappingReduced,
    )
    new.load_state_dict(old.state_dict())
    for m_conv in new.so2_m_conv:
        m_conv._build_w_block()
    return new.to(device)


class SO2_Convolution(torch.nn.Module):
    """
    SO(2) Block: Perform SO(2) convolutions for all m (orders)

    Args:
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels used during the SO(2) conv
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
        mappingReduced (CoefficientMapping): Used to extract a subset of m components
        internal_weights (bool):    If True, not using radial function to multiply inputs features
        edge_channels_list (list:int):  List of sizes of invariant edge embedding. For example, [input_channels, hidden_channels, hidden_channels].
        extra_m0_output_channels (int): If not None, return `out_embedding` and `extra_m0_features` (Tensor).
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
        internal_weights: bool = True,
        edge_channels_list: list[int] | None = None,
        extra_m0_output_channels: int | None = None,
        pseudo_channels: int = 0,
        m_output_pseudo_channels: int = 0,
        extra_m0_pseudo_output_channels: int | None = None,
    ) -> None:
        """Parity: with pseudo_channels > 0 the input is [ordinary (sphere_channels) | pseudo
        (pseudo_channels)] along channels and the output is [ordinary (m_output_channels) | pseudo
        (m_output_pseudo_channels)]. m = 0 mixes ordinary with ordinary (`fc_m0`, with bias) and pseudo with
        pseudo (`fc_m0_p`, no bias); m > 0 is one matmul per order on [ordinary | pseudo], described in
        SO2_m_Conv. The radial function also scales the pseudo inputs. The extra m = 0 outputs (the gates)
        are computed from the ordinary inputs (`fc_m0`); with extra_m0_pseudo_output_channels set (pseudo_gate=
        "parity"), `fc_m0_p_gate` (no bias) also maps the radial-weighted pseudo m = 0 inputs, each a pseudoscalar
        of the bond, to that many odd gate logits, appended after the extra outputs of `fc_m0`."""
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.pseudo_channels = pseudo_channels
        self.m_output_pseudo_channels = m_output_pseudo_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced
        self.internal_weights = internal_weights
        self.extra_m0_output_channels = extra_m0_output_channels
        self.edge_channels_list = (
            copy.deepcopy(edge_channels_list)
            if edge_channels_list is not None
            else None
        )

        num_channels_m0 = (self.lmax + 1) * self.sphere_channels

        # SO(2) convolution for m = 0
        m0_output_channels = self.m_output_channels * (
            num_channels_m0 // self.sphere_channels
        )
        if self.extra_m0_output_channels is not None:
            m0_output_channels = m0_output_channels + self.extra_m0_output_channels
        self.fc_m0 = Linear(num_channels_m0, m0_output_channels)
        num_channels_rad = self.fc_m0.in_features
        if self.pseudo_channels > 0:
            self.fc_m0_p = Linear(
                (self.lmax + 1) * self.pseudo_channels,
                (self.lmax + 1) * self.m_output_pseudo_channels,
                bias=False,
            )
            num_channels_rad = num_channels_rad + self.fc_m0_p.in_features
        self.extra_m0_pseudo_output_channels = extra_m0_pseudo_output_channels
        if extra_m0_pseudo_output_channels:
            if self.pseudo_channels == 0 or self.extra_m0_output_channels is None:
                raise ValueError("extra_m0_pseudo_output_channels needs pseudo channels and extra_m0_output_channels")
            # a separate layer, not more rows of fc_m0_p, so old state dicts load; it reads the same radial-weighted
            # input as fc_m0_p, so the radial function does not change. No bias: its outputs must flip sign.
            self.fc_m0_p_gate = Linear(
                (self.lmax + 1) * self.pseudo_channels, extra_m0_pseudo_output_channels, bias=False
            )

        # SO(2) convolution for non-zero m
        self.so2_m_conv = nn.ModuleList()
        for m in range(1, self.mmax + 1):
            self.so2_m_conv.append(
                SO2_m_Conv(
                    m,
                    self.sphere_channels,
                    self.m_output_channels,
                    self.lmax,
                    self.mmax,
                    pseudo_channels=self.pseudo_channels,
                    m_output_pseudo_channels=self.m_output_pseudo_channels,
                )
            )
            num_channels_rad = num_channels_rad + self.so2_m_conv[-1].fc.in_features

        # Embedding function of distance
        self.rad_func = None
        if not self.internal_weights:
            assert edge_channels_list is not None
            edge_channels_list = copy.deepcopy(edge_channels_list)
            edge_channels_list.append(int(num_channels_rad))
            # This can moved outside of SO2 conv and into Edgewise
            self.rad_func = RadialMLP(edge_channels_list)

        self.m_split_sizes = [self.mappingReduced.m_size[0]] + (
            torch.tensor(self.mappingReduced.m_size[1:]) * 2
        ).tolist()
        self.edge_split_sizes = [self.fc_m0.in_features] + [
            mod.fc.in_features for mod in self.so2_m_conv
        ]
        if self.pseudo_channels > 0:
            # radial weights in the order [m0 ordinary, m0 pseudo, m1, m2, ...]; each m > 0 block is in the
            # layout of its `fc` input, l * (C + Cp) + c
            self.edge_split_sizes = [
                self.fc_m0.in_features,
                self.fc_m0_p.in_features,
            ] + [mod.fc.in_features for mod in self.so2_m_conv]

    def forward(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.pseudo_channels > 0:
            return self._forward_parity(x, x_edge)
        # Compute radial embedding from raw x_edge if we have external weights
        if self.rad_func is not None:
            x_edge = self.rad_func(x_edge)

        x_by_m = x.split(self.m_split_sizes, dim=1)

        # Split radial embeddings if provided (external weights mode)
        if x_edge is not None:
            x_edge_by_m = x_edge.split(self.edge_split_sizes, dim=1)

        num_edges = x.shape[0]
        # Compute m=0 coefficients separately since they only have real values (no imaginary)
        x_0 = x_by_m[0].view(num_edges, -1)
        if x_edge is not None:
            x_0 = x_0 * x_edge_by_m[0]
        x_0 = self.fc_m0(x_0)

        # extract extra m0 features
        if self.extra_m0_output_channels is not None:
            x_0_extra, x_0 = x_0.split(
                (
                    self.extra_m0_output_channels,
                    self.fc_m0.out_features - self.extra_m0_output_channels,
                ),
                -1,
            )

        out = [x_0.view(num_edges, -1, self.m_output_channels)]  # m0

        # Compute the values for the m > 0 coefficients
        for m in range(1, self.mmax + 1):
            x_m = x_by_m[m].view(num_edges, 2, -1)
            if x_edge is not None:
                x_m = x_m * x_edge_by_m[m].unsqueeze(1)
            x_m = self.so2_m_conv[m - 1](x_m)
            out.extend(x_m)

        out = torch.cat(out, dim=1)

        if self.extra_m0_output_channels is not None:
            return out, x_0_extra
        else:
            return out

    def _forward_parity(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """`forward` with the ordinary and pseudo channels kept apart (see the class docstring)."""
        if self.rad_func is not None:
            x_edge = self.rad_func(x_edge)

        # all copies before and after the matmuls happen in _parity_conv_inputs and _parity_conv_output, which fuse
        # them into a few kernels on GPU
        x_0_o, x_0_p, *xis = _parity_conv_inputs(
            x, x_edge, self.m_split_sizes, self.edge_split_sizes, self.sphere_channels
        )

        # m = 0: ordinary -> ordinary (with bias and the extra gate outputs), pseudo -> pseudo (no bias)
        x_0_o = self.fc_m0(x_0_o)
        if self.extra_m0_output_channels is not None:
            x_0_extra, x_0_o = x_0_o.split(
                (
                    self.extra_m0_output_channels,
                    self.fc_m0.out_features - self.extra_m0_output_channels,
                ),
                -1,
            )
        if self.extra_m0_pseudo_output_channels:
            x_0_extra = torch.cat((x_0_extra, self.fc_m0_p_gate(x_0_p)), dim=-1)  # odd gate logits
        x_0_p = self.fc_m0_p(x_0_p)

        # m > 0: one matmul per order on xi = [o | i p] (see SO2_m_Conv)
        ys = [m_conv.fc(xi) for m_conv, xi in zip(self.so2_m_conv, xis)]
        out = _parity_conv_output(
            x_0_o,
            x_0_p,
            ys,
            [m_conv.num_coefficients for m_conv in self.so2_m_conv],
            self.m_output_channels,
            self.m_output_pseudo_channels,
        )

        if self.extra_m0_output_channels is not None:
            return out, x_0_extra
        else:
            return out


class SO2_Linear(torch.nn.Module):
    """
    SO(2) Linear: Perform SO(2) linear for all m (orders).

    Args:
        sphere_channels (int):      Number of spherical channels
        m_output_channels (int):    Number of output channels used during the SO(2) conv
        lmax (int):                 degrees (l)
        mmax (int):                 orders (m)
        mappingReduced (CoefficientMapping): Used to extract a subset of m components
        internal_weights (bool):    If True, not using radial function to multiply inputs features
        edge_channels_list (list:int):  List of sizes of invariant edge embedding. For example, [input_channels, hidden_channels, hidden_channels].
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
        internal_weights: bool = False,
        edge_channels_list: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.mappingReduced = mappingReduced
        self.internal_weights = internal_weights
        self.edge_channels_list = copy.deepcopy(edge_channels_list)

        num_channels_m0 = (self.lmax + 1) * self.sphere_channels

        # SO(2) linear for m = 0
        self.fc_m0 = Linear(
            num_channels_m0,
            self.m_output_channels * (num_channels_m0 // self.sphere_channels),
        )
        num_channels_rad = self.fc_m0.in_features

        # SO(2) linear for non-zero m
        self.so2_m_fc = nn.ModuleList()
        for m in range(1, self.mmax + 1):
            num_coefficents = self.lmax - m + 1
            num_in_channels = num_coefficents * self.sphere_channels
            fc = Linear(
                num_in_channels,
                self.m_output_channels * (num_in_channels // self.sphere_channels),
                bias=False,
            )
            num_channels_rad = num_channels_rad + fc.in_features
            self.so2_m_fc.append(fc)

        # Embedding function of distance
        self.rad_func = None
        if not self.internal_weights:
            assert self.edge_channels_list is not None
            self.edge_channels_list.append(int(num_channels_rad))
            self.rad_func = RadialMLP(self.edge_channels_list)

    def forward(self, x: torch.Tensor, x_edge: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        out = []

        # Reshape the spherical harmonics based on m (order)
        x = torch.einsum("nac,ba->nbc", x, self.mappingReduced.to_m)

        # radial function
        if self.rad_func is not None:
            x_edge = self.rad_func(x_edge)
        offset_rad = 0

        # Compute m=0 coefficients separately since they only have real values (no imaginary)
        x_0 = x.narrow(1, 0, self.mappingReduced.m_size[0])
        x_0 = x_0.reshape(batch_size, -1)
        if self.rad_func is not None:
            x_edge_0 = x_edge.narrow(1, 0, self.fc_m0.in_features)
            x_0 = x_0 * x_edge_0
        x_0 = self.fc_m0(x_0)
        x_0 = x_0.view(batch_size, -1, self.m_output_channels)
        out.append(x_0)
        offset_rad = offset_rad + self.fc_m0.in_features

        # Compute the values for the m > 0 coefficients
        offset = self.mappingReduced.m_size[0]
        for m in range(1, self.mmax + 1):
            # Get the m order coefficients
            x_m = x.narrow(1, offset, 2 * self.mappingReduced.m_size[m])
            x_m = x_m.reshape(batch_size, 2, -1)
            if self.rad_func is not None:
                x_edge_m = x_edge.narrow(
                    1, offset_rad, self.so2_m_fc[m - 1].in_features
                )
                x_edge_m = x_edge_m.reshape(
                    batch_size, 1, self.so2_m_fc[m - 1].in_features
                )
                x_m = x_m * x_edge_m

            # Perform SO(2) linear
            x_m = self.so2_m_fc[m - 1](x_m)
            x_m = x_m.view(batch_size, -1, self.m_output_channels)
            out.append(x_m)

            offset = offset + 2 * self.mappingReduced.m_size[m]
            offset_rad = offset_rad + self.so2_m_fc[m - 1].in_features

        out = torch.cat(out, dim=1)

        # Reshape the spherical harmonics based on l (degree)
        out = torch.einsum("nac,ab->nbc", out, self.mappingReduced.to_m)
        return out
