# Ported over from fairchem's UMA: https://github.com/facebookresearch/fairchem/blob/fairchem_core-2.21.0/src/fairchem/core/models/uma/nn/layer_norm.py
# Copied from release fairchem_core-2.21.0 (commit f47a0a6f0f594ea051b70091304864242df933e1). Modified for parity (ordinary and pseudo channels; see git history). fairchem is MIT-licensed; see LICENSE in this directory.

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

1. Normalize features of shape (N, sphere_basis, C),
with sphere_basis = (lmax + 1) ** 2.

2. The difference from `layer_norm.py` is that all type-L vectors have
the same number of channels and input features are of shape (N, sphere_basis, C).
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn


def get_normalization_layer(
    norm_type: Literal["layer_norm", "layer_norm_sh", "rms_norm_sh"],
    lmax: int,
    num_channels: int,
    eps: float = 1e-5,
    affine: bool = True,
    normalization: str = "component",
    pseudo_channels: int = 0,
    pseudo_norm: str = "joint",
):
    assert norm_type in ["layer_norm", "layer_norm_sh", "rms_norm_sh"]
    if pseudo_channels > 0:
        if norm_type != "rms_norm_sh":
            raise ValueError(f"pseudo channels are implemented for rms_norm_sh only, not {norm_type}")
        return EquivariantRMSNormArraySphericalHarmonicsV2(
            lmax, num_channels, eps, affine, normalization, pseudo_channels=pseudo_channels, pseudo_norm=pseudo_norm
        )
    if pseudo_norm != "joint":
        raise ValueError(f"pseudo_norm={pseudo_norm!r} needs pseudo channels")
    if norm_type == "layer_norm":
        norm_class = EquivariantLayerNormArray
    elif norm_type == "layer_norm_sh":
        norm_class = EquivariantLayerNormArraySphericalHarmonics
    elif norm_type == "rms_norm_sh":
        norm_class = EquivariantRMSNormArraySphericalHarmonicsV2
    else:
        raise ValueError
    return norm_class(lmax, num_channels, eps, affine, normalization)


def get_l_to_all_m_expand_index(lmax: int):
    expand_index = torch.zeros([(lmax + 1) ** 2]).long()
    for lval in range(lmax + 1):
        start_idx = lval**2
        length = 2 * lval + 1
        expand_index[start_idx : (start_idx + length)] = lval
    return expand_index


class EquivariantLayerNormArray(nn.Module):
    def __init__(
        self,
        lmax: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
        normalization: str = "component",
    ):
        super().__init__()

        self.lmax = lmax
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if affine:
            self.affine_weight = nn.Parameter(torch.ones(lmax + 1, num_channels))
            self.affine_bias = nn.Parameter(torch.zeros(num_channels))
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

        assert normalization in ["norm", "component"]
        self.normalization = normalization

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(lmax={self.lmax}, num_channels={self.num_channels}, eps={self.eps})"

    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(self, node_input):
        """
        Assume input is of shape [N, sphere_basis, C]
        """

        out = []

        for lval in range(self.lmax + 1):
            start_idx = lval**2
            length = 2 * lval + 1

            feature = node_input.narrow(1, start_idx, length)

            # For scalars, first compute and subtract the mean
            if lval == 0:
                feature_mean = torch.mean(feature, dim=2, keepdim=True)
                feature = feature - feature_mean

            # Then compute the rescaling factor (norm of each feature vector)
            # Rescaling of the norms themselves based on the option "normalization"
            if self.normalization == "norm":
                feature_norm = feature.pow(2).sum(dim=1, keepdim=True)  # [N, 1, C]
            elif self.normalization == "component":
                feature_norm = feature.pow(2).mean(dim=1, keepdim=True)  # [N, 1, C]

            feature_norm = torch.mean(feature_norm, dim=2, keepdim=True)  # [N, 1, 1]
            feature_norm = (feature_norm + self.eps).pow(-0.5)

            if self.affine:
                weight = self.affine_weight.narrow(0, lval, 1)  # [1, C]
                weight = weight.view(1, 1, -1)  # [1, 1, C]
                feature_norm = feature_norm * weight  # [N, 1, C]

            feature = feature * feature_norm

            if self.affine and lval == 0:
                bias = self.affine_bias
                bias = bias.view(1, 1, -1)
                feature = feature + bias

            out.append(feature)

        return torch.cat(out, dim=1)


class EquivariantLayerNormArraySphericalHarmonics(nn.Module):
    """
    1. Normalize over L = 0.
    2. Normalize across all m components from degrees L > 0.
    3. Do not normalize separately for different L (L > 0).
    """

    def __init__(
        self,
        lmax: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
        normalization: str = "component",
        std_balance_degrees: bool = True,
    ):
        super().__init__()

        self.lmax = lmax
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.std_balance_degrees = std_balance_degrees

        # for L = 0
        self.norm_l0 = torch.nn.LayerNorm(
            self.num_channels, eps=self.eps, elementwise_affine=self.affine
        )

        # for L > 0
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.lmax, self.num_channels))
        else:
            self.register_parameter("affine_weight", None)

        assert normalization in ["norm", "component"]
        self.normalization = normalization

        if self.std_balance_degrees:
            balance_degree_weight = torch.zeros((self.lmax + 1) ** 2 - 1, 1)
            for lval in range(1, self.lmax + 1):
                start_idx = lval**2 - 1
                length = 2 * lval + 1
                balance_degree_weight[start_idx : (start_idx + length), :] = (
                    1.0 / length
                )
            balance_degree_weight = balance_degree_weight / self.lmax
            self.register_buffer(
                "balance_degree_weight", balance_degree_weight, persistent=False
            )
        else:
            self.balance_degree_weight = None

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(lmax={self.lmax}, num_channels={self.num_channels}, eps={self.eps}, std_balance_degrees={self.std_balance_degrees})"

    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(self, node_input):
        """
        Assume input is of shape [N, sphere_basis, C]
        """

        out = []

        # for L = 0
        feature = node_input.narrow(1, 0, 1)
        feature = self.norm_l0(feature)
        out.append(feature)

        # for L > 0
        if self.lmax > 0:
            num_m_components = (self.lmax + 1) ** 2
            feature = node_input.narrow(1, 1, num_m_components - 1)

            # Then compute the rescaling factor (norm of each feature vector)
            # Rescaling of the norms themselves based on the option "normalization"
            if self.normalization == "norm":
                feature_norm = feature.pow(2).sum(dim=1, keepdim=True)  # [N, 1, C]
            elif self.normalization == "component":
                if self.std_balance_degrees:
                    feature_norm = feature.pow(
                        2
                    )  # [N, (L_max + 1)**2 - 1, C], without L = 0
                    feature_norm = torch.einsum(
                        "nic, ia -> nac",
                        feature_norm,
                        self.balance_degree_weight,
                    )  # [N, 1, C]
                else:
                    feature_norm = feature.pow(2).mean(dim=1, keepdim=True)  # [N, 1, C]

            feature_norm = torch.mean(feature_norm, dim=2, keepdim=True)  # [N, 1, 1]
            feature_norm = (feature_norm + self.eps).pow(-0.5)

            for lval in range(1, self.lmax + 1):
                start_idx = lval**2
                length = 2 * lval + 1
                feature = node_input.narrow(1, start_idx, length)  # [N, (2L + 1), C]
                if self.affine:
                    weight = self.affine_weight.narrow(0, (lval - 1), 1)  # [1, C]
                    weight = weight.view(1, 1, -1)  # [1, 1, C]
                    feature_scale = feature_norm * weight  # [N, 1, C]
                else:
                    feature_scale = feature_norm
                feature = feature * feature_scale
                out.append(feature)

        return torch.cat(out, dim=1)


class EquivariantRMSNormArraySphericalHarmonics(nn.Module):
    """
    1. Normalize across all m components from degrees L >= 0.
    """

    def __init__(
        self,
        lmax: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
        normalization: str = "component",
    ):
        super().__init__()

        self.lmax = lmax
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        # for L >= 0
        if self.affine:
            self.affine_weight = nn.Parameter(
                torch.ones((self.lmax + 1), self.num_channels)
            )
        else:
            self.register_parameter("affine_weight", None)

        assert normalization in ["norm", "component"]
        self.normalization = normalization

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(lmax={self.lmax}, num_channels={self.num_channels}, eps={self.eps})"

    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(self, node_input):
        """
        Assume input is of shape [N, sphere_basis, C]
        """

        out = []

        # for L >= 0
        feature = node_input
        if self.normalization == "norm":
            feature_norm = feature.pow(2).sum(dim=1, keepdim=True)  # [N, 1, C]
        elif self.normalization == "component":
            feature_norm = feature.pow(2).mean(dim=1, keepdim=True)  # [N, 1, C]

        feature_norm = torch.mean(feature_norm, dim=2, keepdim=True)  # [N, 1, 1]
        feature_norm = (feature_norm + self.eps).pow(-0.5)

        for lval in range(self.lmax + 1):
            start_idx = lval**2
            length = 2 * lval + 1
            feature = node_input.narrow(1, start_idx, length)  # [N, (2L + 1), C]
            if self.affine:
                weight = self.affine_weight.narrow(0, lval, 1)  # [1, C]
                weight = weight.view(1, 1, -1)  # [1, 1, C]
                feature_scale = feature_norm * weight  # [N, 1, C]
            else:
                feature_scale = feature_norm
            feature = feature * feature_scale
            out.append(feature)

        return torch.cat(out, dim=1)


class EquivariantRMSNormArraySphericalHarmonicsV2(nn.Module):
    """
    1. Normalize across all m components from degrees L >= 0.
    2. Expand weights and multiply with normalized feature to prevent slicing and concatenation.
    """

    def __init__(
        self,
        lmax: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True,
        normalization: str = "component",
        centering: bool = True,
        std_balance_degrees: bool = True,
        pseudo_channels: int = 0,
        pseudo_norm: str = "joint",
    ):
        """Parity: with pseudo_channels > 0 the input is [ordinary (num_channels) | pseudo (pseudo_channels)]
        along channels. The l = 0 centering subtracts each kind's own mean; `affine_weight_p` scales the pseudo
        channels per l; the l = 0 bias is added to ordinary channels only. The RMS statistic:

        pseudo_norm="joint": one value per atom over all channels of both kinds.
        pseudo_norm="pair": the stock statistic (over C channels) of u = e + o and of w = e - o, pseudo channel k
            paired with ordinary channel k (needs pseudo_channels <= num_channels and component normalisation).
            With r± = 1 / rms(e ± o), r_even = (r+ + r-)/2 (invariant) and r_odd = (r+ - r-)/2 (a pseudoscalar):
                e' = r_even e + r_odd o,   o' = r_even o + r_odd e.
            With pseudo_channels = num_channels and affine_weight_p = affine_weight this is (N(u) ± N(w)) / 2, N the
            stock norm; with o = 0 it is the stock norm of e, whatever pseudo_channels is. With pseudo_channels <
            num_channels, o is padded with zeros to num_channels (pseudo channel k is the odd part of channel k), the
            norm runs at full width (centring included) and the first pseudo_channels pseudo outputs are kept."""
        super().__init__()
        if pseudo_norm not in ("joint", "pair"):
            raise ValueError(f"pseudo_norm {pseudo_norm!r}, expected 'joint' or 'pair'")
        if pseudo_norm == "pair" and not (0 < pseudo_channels <= num_channels and normalization == "component"):
            raise ValueError(f"pseudo_norm='pair' needs 0 < pseudo_channels ({pseudo_channels}) <= num_channels "
                             f"({num_channels}) and normalization='component' ({normalization!r})")
        self.pseudo_norm = pseudo_norm

        self.lmax = lmax
        self.num_channels = num_channels
        self.pseudo_channels = pseudo_channels
        self.eps = eps
        self.affine = affine
        self.centering = centering
        self.std_balance_degrees = std_balance_degrees

        # for L >= 0
        if self.affine:
            self.affine_weight = nn.Parameter(
                torch.ones((self.lmax + 1), self.num_channels)
            )
            if self.centering:
                self.affine_bias = nn.Parameter(torch.zeros(self.num_channels))
            else:
                self.register_parameter("affine_bias", None)
            if self.pseudo_channels > 0:
                self.affine_weight_p = nn.Parameter(
                    torch.ones((self.lmax + 1), self.pseudo_channels)
                )
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

        assert normalization in ["norm", "component"]
        self.normalization = normalization

        expand_index = get_l_to_all_m_expand_index(self.lmax)
        self.register_buffer("expand_index", expand_index, persistent=False)

        if self.std_balance_degrees:
            balance_degree_weight = torch.zeros((self.lmax + 1) ** 2, 1)
            for lval in range(self.lmax + 1):
                start_idx = lval**2
                length = 2 * lval + 1
                balance_degree_weight[start_idx : (start_idx + length), :] = (
                    1.0 / length
                )
            balance_degree_weight = balance_degree_weight / (self.lmax + 1)
            self.register_buffer(
                "balance_degree_weight", balance_degree_weight, persistent=False
            )
        else:
            self.balance_degree_weight = None

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(lmax={self.lmax}, num_channels={self.num_channels}, eps={self.eps}, centering={self.centering}, std_balance_degrees={self.std_balance_degrees})"

    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(self, node_input):
        """
        Assume input is of shape [N, sphere_basis, C]
        """

        feature = node_input
        pair_pad = self.num_channels - self.pseudo_channels if self.pseudo_norm == "pair" else 0
        if pair_pad:
            # Cp < C: pseudo channel k is the odd part of channel k and the missing ones are zero, so the paired norm
            # runs on o padded to C (centring, statistics) and keeps the first Cp pseudo outputs
            feature = torch.cat((feature, feature.new_zeros(*feature.shape[:2], pair_pad)), dim=2)

        if self.centering and self.pseudo_channels > 0:
            feature_l0_o, feature_l0_p = feature.narrow(1, 0, 1).split(
                (self.num_channels, feature.shape[2] - self.num_channels), dim=2
            )
            feature_l0 = torch.cat(
                (
                    feature_l0_o - feature_l0_o.mean(dim=2, keepdim=True),
                    feature_l0_p - feature_l0_p.mean(dim=2, keepdim=True),
                ),
                dim=2,
            )
            feature = torch.cat(
                (feature_l0, feature.narrow(1, 1, feature.shape[1] - 1)), dim=1
            )
        elif self.centering:
            feature_l0 = feature.narrow(1, 0, 1)
            feature_l0_mean = feature_l0.mean(dim=2, keepdim=True)  # [N, 1, 1]
            feature_l0 = feature_l0 - feature_l0_mean
            feature = torch.cat(
                (feature_l0, feature.narrow(1, 1, feature.shape[1] - 1)), dim=1
            )

        if self.pseudo_norm == "pair":
            return self._forward_pair(feature)

        # for L >= 0
        if self.normalization == "norm":
            assert not self.std_balance_degrees
            feature_norm = feature.pow(2).sum(dim=1, keepdim=True)  # [N, 1, C]
        elif self.normalization == "component":
            if self.std_balance_degrees:
                feature_norm = feature.pow(2)  # [N, (L_max + 1)**2, C]
                feature_norm = torch.einsum(
                    "nic, ia -> nac", feature_norm, self.balance_degree_weight
                )  # [N, 1, C]
            else:
                feature_norm = feature.pow(2).mean(dim=1, keepdim=True)  # [N, 1, C]

        feature_norm = torch.mean(feature_norm, dim=2, keepdim=True)  # [N, 1, 1]
        feature_norm = (feature_norm + self.eps).pow(-0.5)

        if self.affine:
            affine_weight = self.affine_weight
            if self.pseudo_channels > 0:
                affine_weight = torch.cat((affine_weight, self.affine_weight_p), dim=1)
            weight = affine_weight.view(
                1, (self.lmax + 1), self.num_channels + self.pseudo_channels
            )  # [1, L_max + 1, C]
            weight = torch.index_select(
                weight, dim=1, index=self.expand_index
            )  # [1, (L_max + 1)**2, C]
            feature_norm = feature_norm * weight  # [N, (L_max + 1)**2, C]

        out = feature * feature_norm

        if self.affine and self.centering:
            out[:, 0:1, : self.num_channels] = out[
                :, 0:1, : self.num_channels
            ] + self.affine_bias.view(1, 1, self.num_channels)

        return out

    def _expanded_affine_weight(self) -> torch.Tensor:
        """[affine_weight | affine_weight_p] per coefficient: (1, (lmax + 1)**2, C + Cp)."""
        weight = torch.cat((self.affine_weight, self.affine_weight_p), dim=1).unsqueeze(0)
        return torch.index_select(weight, dim=1, index=self.expand_index)

    def _forward_pair(self, feature: torch.Tensor) -> torch.Tensor:
        """pseudo_norm="pair" on the centred feature (class docstring)."""
        c = self.num_channels
        cp = feature.shape[2] - c                       # C when the pseudo channels were padded (forward)
        e, o = feature.split((c, cp), dim=2)
        e_p = e.narrow(2, 0, cp)

        def stat(f2):                  # the stock statistic's mean over coefficients, summed over channels: (N, 1, 1)
            if self.std_balance_degrees:
                f2 = torch.einsum("nic, ia -> nac", f2, self.balance_degree_weight)
            else:
                f2 = f2.mean(dim=1, keepdim=True)
            return f2.sum(dim=2, keepdim=True)

        # mean over the C channels of (e ± o)**2 = e**2 + o**2 ± 2 e o (o is zero past channel Cp)
        s_sq = (stat(e.pow(2)) + stat(o.pow(2))) / c
        s_cross = 2.0 * stat(e_p * o) / c
        # (s_sq ± s_cross) is the mean of (e ± o)**2, never negative; computed as a difference, float32 rounding can take
        # it below -eps (large features, e ≈ ±o at an atom) and the power to NaN, so clamp it
        r_u = ((s_sq + s_cross).clamp_min(0) + self.eps).pow(-0.5)
        r_w = ((s_sq - s_cross).clamp_min(0) + self.eps).pow(-0.5)
        r_even, r_odd = 0.5 * (r_u + r_w), 0.5 * (r_u - r_w)
        out_e = e * r_even
        out_e = torch.cat((out_e.narrow(2, 0, cp) + o * r_odd, out_e.narrow(2, cp, c - cp)), dim=2)
        out = torch.cat((out_e, o * r_even + e_p * r_odd), dim=2)
        out = out.narrow(2, 0, c + self.pseudo_channels)   # drop the padding

        if self.affine:
            out = out * self._expanded_affine_weight()
            if self.centering:
                out[:, 0:1, :c] = out[:, 0:1, :c] + self.affine_bias.view(1, 1, c)
        return out


class EquivariantDegreeLayerScale(nn.Module):
    """
    1. Similar to Layer Scale used in CaiT (Going Deeper With Image Transformers (ICCV'21)), we scale the output of both attention and FFN.
    2. For degree L > 0, we scale down the square root of 2 * L, which is to emulate halving the number of channels when using higher L.
    """

    def __init__(self, lmax: int, num_channels: int, scale_factor: float = 2.0) -> None:
        super().__init__()

        self.lmax = lmax
        self.num_channels = num_channels
        self.scale_factor = scale_factor

        self.affine_weight = nn.Parameter(
            torch.ones(1, (self.lmax + 1), self.num_channels)
        )
        for lval in range(1, self.lmax + 1):
            self.affine_weight.data[0, lval, :].mul_(
                1.0 / math.sqrt(self.scale_factor * lval)
            )
        expand_index = get_l_to_all_m_expand_index(self.lmax)
        self.register_buffer("expand_index", expand_index, persistent=False)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(lmax={self.lmax}, num_channels={self.num_channels}, scale_factor={self.scale_factor})"

    def forward(self, node_input):
        weight = torch.index_select(
            self.affine_weight, dim=1, index=self.expand_index
        )  # [1, (L_max + 1)**2, C]
        return node_input * weight  # [N, (L_max + 1)**2, C]
