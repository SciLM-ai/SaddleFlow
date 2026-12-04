# Ported over from fairchem's UMA: https://github.com/facebookresearch/fairchem/blob/fairchem_core-2.21.0/src/fairchem/core/models/uma/escn_md_block.py
# Copied from release fairchem_core-2.21.0 (commit f47a0a6f0f594ea051b70091304864242df933e1). Modified for parity (ordinary and pseudo channels; see git history). fairchem is MIT-licensed; see LICENSE in this directory.

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.profiler import record_function
from typing_extensions import Literal

from fairchem.core.common import gp_utils
from saddleflow.models.uma_o3.nn.activation import (
    GateActivation,
    ParityGateActivation,
    SeparableS2Activation_M,
)
from saddleflow.models.uma_o3.nn.layer_norm import (
    get_normalization_layer,
)
from fairchem.core.models.uma.nn.mole import MOLE
from saddleflow.models.uma_o3.nn.so2_layers import SO2_Convolution, fused_on_cuda
from saddleflow.models.uma_o3.nn.so3_layers import SO3_Linear

if TYPE_CHECKING:
    from fairchem.core.models.uma.common.so3 import CoefficientMapping, SO3_Grid
    from fairchem.core.models.uma.nn.execution_backends import ExecutionBackend


def set_mole_ac_start_index(module: nn.Module, index: int) -> None:
    for submodule in module.modules():
        if isinstance(submodule, MOLE):
            submodule.global_mole_tensors.ac_start_idx = index


PSEUDO_GATES = ("ordinary", "parity")
PSEUDO_SCALAR_ACTS = ("odd", "pair")
PSEUDO_NORMS = ("joint", "pair")


def check_pseudo_options(pseudo_channels: int, pseudo_gate: str, pseudo_scalar_act: str, pseudo_norm: str) -> None:
    """The nonlinearity switches of uma_o3 (see ParityGateActivation and the paired norm); all but the defaults need
    pseudo channels."""
    for name, value, allowed in (("pseudo_gate", pseudo_gate, PSEUDO_GATES),
                                 ("pseudo_scalar_act", pseudo_scalar_act, PSEUDO_SCALAR_ACTS),
                                 ("pseudo_norm", pseudo_norm, PSEUDO_NORMS)):
        if value not in allowed:
            raise ValueError(f"{name} {value!r}, expected one of {allowed}")
        if value != allowed[0] and pseudo_channels == 0:
            raise ValueError(f"{name}={value!r} needs pseudo channels (pseudo_channels > 0)")


def _parity_gate(lmax, mmax, h, hp, m_prime, logit_act, pseudo_gate, pseudo_scalar_act):
    """The gate of a uma_o3 block: GateActivation unless the pseudoscalar gate or the paired l = 0 activation is on."""
    if pseudo_gate == "ordinary" and pseudo_scalar_act == "odd":
        return None
    return ParityGateActivation(lmax, mmax, h, hp, m_prime=m_prime, logit_act=logit_act,
                                scalar_act=pseudo_scalar_act, odd_logits=pseudo_gate == "parity")


@torch.no_grad()
def zero_parity_gate_(module: nn.Module) -> list[str]:
    """Zero the weights that make the odd gate logits (conv1's `fc_m0_p_gate`, the feed-forward `scalar_mlp_p`), so
    a pseudo_gate="parity" model computes what the pseudo_gate="ordinary" one with the same other weights does. Called
    at the end of the backbone's construction, after any conversion to experts (which makes fresh weights)."""
    zeroed = []
    for name, mod in module.named_modules():
        layer = getattr(mod, "fc_m0_p_gate", None) if isinstance(mod, SO2_Convolution) else None
        if layer is None and isinstance(mod, SpectralAtomwise):
            layer = getattr(mod, "scalar_mlp_p", None)
        if layer is not None:
            (layer.weights if hasattr(layer, "weights") else layer.weight).zero_()
            zeroed.append(name)
    return zeroed


@fused_on_cuda
def _gather_parity_message(x_full: torch.Tensor, edge_index: torch.Tensor, c: int) -> torch.Tensor:
    """The edge message (E, coefficients, 2 (C + Cp)) of node features x_full [O | P], in the order so2_conv_1 takes:
    [O_src, O_dst | P_src, P_dst], with the ordinary part laid out as in the stock model."""
    x_source = x_full[edge_index[0]]
    x_target = x_full[edge_index[1]]
    return torch.cat((x_source[..., :c], x_target[..., :c], x_source[..., c:], x_target[..., c:]), dim=2)


class Edgewise(torch.nn.Module):
    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        edge_channels_list: list[int],
        mappingReduced: CoefficientMapping,
        SO3_grid: SO3_Grid,
        cutoff: float,
        # Enables activation checkpointing of edges in
        # activation_checkpoint_chunk_size size edge blocks
        activation_checkpoint_chunk_size: int | None,
        backend: ExecutionBackend,
        act_type: Literal["gate", "s2"] = "gate",
        pseudo_channels: int = 0,
        pseudo_hidden_channels: int = 0,
        pseudo_gate: str = "ordinary",
        pseudo_scalar_act: str = "odd",
    ):
        super().__init__()

        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        # Parity: node features are [ordinary (sphere_channels) | pseudo (pseudo_channels)] along channels,
        # and the hidden edge features are [ordinary (hidden_channels) | pseudo (pseudo_hidden_channels)].
        self.pseudo_channels = pseudo_channels
        self.pseudo_hidden_channels = pseudo_hidden_channels
        assert (pseudo_channels > 0) == (pseudo_hidden_channels > 0)
        if pseudo_channels > 0 and act_type != "gate":
            raise ValueError(f"pseudo channels are implemented for act_type='gate' only, not {act_type}")
        self.lmax = lmax
        self.mmax = mmax
        self.activation_checkpoint_chunk_size = activation_checkpoint_chunk_size
        self.backend = backend

        self.mappingReduced = mappingReduced
        self.SO3_grid = SO3_grid
        self.act_type = act_type

        # parity: the pseudoscalar gate takes lmax * H odd logits from conv1's pseudo m = 0 inputs (fc_m0_p_gate)
        self.pseudo_gate = pseudo_gate
        extra_m0_pseudo_output_channels = self.lmax * hidden_channels if pseudo_gate == "parity" else None
        if self.act_type == "gate":
            self.act = _parity_gate(self.lmax, self.mmax, self.hidden_channels, self.pseudo_hidden_channels, True,
                                    "identity", pseudo_gate, pseudo_scalar_act) or GateActivation(
                lmax=self.lmax,
                mmax=self.mmax,
                num_channels=self.hidden_channels,
                m_prime=True,
                pseudo_channels=self.pseudo_hidden_channels,
            )
            extra_m0_output_channels = self.lmax * (
                self.hidden_channels + self.pseudo_hidden_channels
            )
        elif self.act_type == "s2":
            # NOTE: this is the only place where the SO3 grid of the edges (lmax/mmax) is used
            self.act = SeparableS2Activation_M(
                lmax=self.lmax,
                mmax=self.mmax,
                SO3_grid=self.SO3_grid,
                to_m=self.mappingReduced.to_m,
            )
            extra_m0_output_channels = self.hidden_channels
        else:
            raise ValueError(f"Unknown activation type {self.act_type}")

        self.so2_conv_1 = SO2_Convolution(
            2 * self.sphere_channels,
            self.hidden_channels,
            self.lmax,
            self.mmax,
            self.mappingReduced,
            internal_weights=False,
            edge_channels_list=copy.deepcopy(edge_channels_list),
            extra_m0_output_channels=extra_m0_output_channels,
            pseudo_channels=2 * self.pseudo_channels,
            m_output_pseudo_channels=self.pseudo_hidden_channels,
            extra_m0_pseudo_output_channels=extra_m0_pseudo_output_channels,
        )
        self.so2_conv_2 = SO2_Convolution(
            self.hidden_channels,
            self.sphere_channels,
            self.lmax,
            self.mmax,
            self.mappingReduced,
            internal_weights=True,
            edge_channels_list=None,
            extra_m0_output_channels=None,
            pseudo_channels=self.pseudo_hidden_channels,
            m_output_pseudo_channels=self.pseudo_channels,
        )

    def forward(
        self,
        x,
        x_edge,
        edge_index,
        wigner,
        wigner_inv_envelope,
        total_atoms_across_gp_ranks,
        node_offset: int = 0,
    ):
        # we perform the all gather upfront once during each forward call so we don't need to repeat this multiple times during activation checkpointing.
        if gp_utils.initialized():
            x_full = gp_utils.gather_from_model_parallel_region_sum_grad(
                x, total_atoms_across_gp_ranks
            )
        else:
            x_full = x

        if self.activation_checkpoint_chunk_size is None:
            return self.forward_chunk(
                x_full,
                x.shape[0],
                x_edge,
                edge_index,
                wigner,
                wigner_inv_envelope,
                node_offset,
            )
        edge_index_partitions = edge_index.split(
            self.activation_checkpoint_chunk_size, dim=1
        )
        wigner_partitions = wigner.split(self.activation_checkpoint_chunk_size, dim=0)
        wigner_inv_partitions = wigner_inv_envelope.split(
            self.activation_checkpoint_chunk_size, dim=0
        )
        x_edge_partitions = x_edge.split(self.activation_checkpoint_chunk_size, dim=0)
        new_embeddings = []
        # when chunking, we need to keep track of the start index of the chunk and give this information
        # to the mole layers
        ac_mole_start_idx = 0

        for idx in range(len(edge_index_partitions)):
            new_embeddings.append(
                torch.utils.checkpoint.checkpoint(
                    self.forward_chunk,
                    x_full,
                    x.shape[0],
                    x_edge_partitions[idx],
                    edge_index_partitions[idx],
                    wigner_partitions[idx],
                    wigner_inv_partitions[idx],
                    node_offset,
                    ac_mole_start_idx,
                    use_reentrant=False,
                )
            )
            ac_mole_start_idx += edge_index_partitions[idx].shape[1]

            if len(new_embeddings) > 8:
                new_embeddings = [torch.stack(new_embeddings).sum(axis=0)]
        return torch.stack(new_embeddings).sum(axis=0)

    def forward_chunk(
        self,
        x_full,
        x_original_shape,
        x_edge,
        edge_index,
        wigner,
        wigner_inv_envelope,
        node_offset: int = 0,
        ac_mole_start_idx: int = 0,
    ):
        # here we need to update the ac_start_idx of the mole layers under here for this chunking to
        # work properly with MoLE together
        set_mole_ac_start_index(self, ac_mole_start_idx)

        with record_function("SO2Conv"):
            if self.pseudo_channels > 0:
                x_message = torch.bmm(
                    wigner, _gather_parity_message(x_full, edge_index, self.sphere_channels)
                )
            else:
                x_message = self.backend.node_to_edge_wigner_permute(
                    x_full, edge_index, wigner
                )
            x_message, x_0_gating = self.so2_conv_1(x_message, x_edge)
            x_message = self.act(x_0_gating, x_message)
            x_message = self.so2_conv_2(x_message)
            new_embedding = self.backend.permute_wigner_inv_edge_to_node(
                x_message,
                wigner_inv_envelope,
                edge_index,
                x_original_shape,
                node_offset,
            )

        # reset ac start index
        set_mole_ac_start_index(self, 0)
        return new_embedding


class SpectralAtomwise(torch.nn.Module):
    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        SO3_grid: SO3_Grid,
        pseudo_channels: int = 0,
        pseudo_hidden_channels: int = 0,
        pseudo_gate: str = "ordinary",
        pseudo_scalar_act: str = "odd",
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax
        self.SO3_grid = SO3_grid
        # Parity: features are [ordinary | pseudo] along channels. The gates are computed from the
        # ordinary l = 0 channels only and gate every ordinary and pseudo hidden channel; the two
        # SO3_Linear layers map ordinary to ordinary and pseudo to pseudo.
        self.pseudo_channels = pseudo_channels
        self.pseudo_hidden_channels = pseudo_hidden_channels

        self.scalar_mlp = nn.Sequential(
            nn.Linear(
                self.sphere_channels,
                self.lmax * (self.hidden_channels + self.pseudo_hidden_channels),
                bias=True,
            ),
            nn.SiLU(),
        )

        self.so3_linear_1 = SO3_Linear(
            self.sphere_channels,
            self.hidden_channels,
            lmax=self.lmax,
            pseudo_in_features=self.pseudo_channels,
            pseudo_out_features=self.pseudo_hidden_channels,
        )
        # parity: the gate applies scalar_mlp's SiLU itself (logit_act="silu"), so that the odd logits from the
        # pseudo l = 0 channels (scalar_mlp_p, no bias, zero at init) enter before it, as in the stock gate
        self.pseudo_gate = pseudo_gate
        self.act = _parity_gate(self.lmax, self.lmax, self.hidden_channels, self.pseudo_hidden_channels, False,
                                "silu", pseudo_gate, pseudo_scalar_act) or GateActivation(
            lmax=self.lmax,
            mmax=self.lmax,
            num_channels=self.hidden_channels,
            pseudo_channels=self.pseudo_hidden_channels,
        )
        if pseudo_gate == "parity":
            self.scalar_mlp_p = nn.Linear(self.pseudo_channels, self.lmax * self.hidden_channels, bias=False)
        self.so3_linear_2 = SO3_Linear(
            self.hidden_channels,
            self.sphere_channels,
            lmax=self.lmax,
            pseudo_in_features=self.pseudo_hidden_channels,
            pseudo_out_features=self.pseudo_channels,
        )

    def forward(self, x):
        x0 = x.narrow(1, 0, 1)
        if isinstance(self.act, ParityGateActivation):
            gating_scalars = self.scalar_mlp[0](x0.narrow(2, 0, self.sphere_channels))  # pre-SiLU
            if self.pseudo_gate == "parity":
                z_odd = self.scalar_mlp_p(x0.narrow(2, self.sphere_channels, self.pseudo_channels))
                gating_scalars = torch.cat((gating_scalars, z_odd), dim=-1)
        else:
            gating_scalars = self.scalar_mlp(x0.narrow(2, 0, self.sphere_channels))
        x = self.so3_linear_1(x)
        x = self.act(gating_scalars, x)
        x = self.so3_linear_2(x)
        return x


class GridAtomwise(torch.nn.Module):
    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        SO3_grid: SO3_Grid,
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax
        self.SO3_grid = SO3_grid

        self.grid_mlp = nn.Sequential(
            nn.Linear(self.sphere_channels, self.hidden_channels, bias=False),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels, bias=False),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.sphere_channels, bias=False),
        )

    def forward(self, x):
        # Project to grid
        x_grid = self.SO3_grid["lmax_lmax"].to_grid(x, self.lmax, self.lmax)
        # Perform point-wise operations
        x_grid = self.grid_mlp(x_grid)
        # Project back to spherical harmonic coefficients
        x = self.SO3_grid["lmax_lmax"].from_grid(x_grid, self.lmax, self.lmax)
        return x


class eSCNMD_Block(torch.nn.Module):
    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        mappingReduced: CoefficientMapping,
        SO3_grid: SO3_Grid,
        edge_channels_list: list[int],
        cutoff: float,
        norm_type: Literal["layer_norm", "layer_norm_sh", "rms_norm_sh"],
        act_type: Literal["gate", "s2"],
        ff_type: Literal["spectral", "grid"],
        activation_checkpoint_chunk_size: int | None,
        backend: ExecutionBackend,
        pseudo_channels: int = 0,
        pseudo_hidden_channels: int = 0,
        pseudo_gate: str = "ordinary",
        pseudo_scalar_act: str = "odd",
        pseudo_norm: str = "joint",
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax
        self.pseudo_channels = pseudo_channels
        self.pseudo_hidden_channels = pseudo_hidden_channels
        if pseudo_channels > 0 and ff_type != "spectral":
            raise ValueError(f"pseudo channels are implemented for ff_type='spectral' only, not {ff_type}")

        self.norm_1 = get_normalization_layer(
            norm_type,
            lmax=self.lmax,
            num_channels=sphere_channels,
            pseudo_channels=pseudo_channels,
            pseudo_norm=pseudo_norm,
        )

        self.edge_wise = Edgewise(
            sphere_channels=sphere_channels,
            hidden_channels=hidden_channels,
            lmax=lmax,
            mmax=mmax,
            edge_channels_list=edge_channels_list,
            mappingReduced=mappingReduced,
            SO3_grid=SO3_grid,
            cutoff=cutoff,
            act_type=act_type,
            activation_checkpoint_chunk_size=activation_checkpoint_chunk_size,
            backend=backend,
            pseudo_channels=pseudo_channels,
            pseudo_hidden_channels=pseudo_hidden_channels,
            pseudo_gate=pseudo_gate,
            pseudo_scalar_act=pseudo_scalar_act,
        )

        self.norm_2 = get_normalization_layer(
            norm_type,
            lmax=self.lmax,
            num_channels=sphere_channels,
            pseudo_channels=pseudo_channels,
            pseudo_norm=pseudo_norm,
        )

        if ff_type == "spectral":
            self.atom_wise = SpectralAtomwise(
                sphere_channels=sphere_channels,
                hidden_channels=hidden_channels,
                lmax=lmax,
                mmax=mmax,
                SO3_grid=SO3_grid,
                pseudo_channels=pseudo_channels,
                pseudo_hidden_channels=pseudo_hidden_channels,
                pseudo_gate=pseudo_gate,
                pseudo_scalar_act=pseudo_scalar_act,
            )
        elif ff_type == "grid":
            self.atom_wise = GridAtomwise(
                sphere_channels=sphere_channels,
                hidden_channels=hidden_channels,
                lmax=lmax,
                mmax=mmax,
                SO3_grid=SO3_grid,
            )

    def forward(
        self,
        x,
        x_edge,
        edge_index,
        wigner,
        wigner_inv_envelope,
        total_atoms_across_gp_ranks,
        sys_node_embedding=None,
        node_offset: int = 0,
    ):
        x_res = x
        x = self.norm_1(x)

        if sys_node_embedding is not None:
            # ordinary channels only: nothing constant is added to a pseudo feature
            c = self.sphere_channels
            x[:, 0, :c] = x[:, 0, :c] + sys_node_embedding

        with record_function("edgewise"):
            x = self.edge_wise(
                x,
                x_edge,
                edge_index,
                wigner,
                wigner_inv_envelope,
                total_atoms_across_gp_ranks=total_atoms_across_gp_ranks,
                node_offset=node_offset,
            )
            x = x + x_res

        x_res = x
        x = self.norm_2(x)

        with record_function("atomwise"):
            x = self.atom_wise(x)
            x = x + x_res

        return x
