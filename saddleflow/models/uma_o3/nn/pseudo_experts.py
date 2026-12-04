"""Pseudo experts: give the pseudo weights of uma_o3 a mixture of experts of their own (`pseudo_num_experts`).

UMA mixes 32 copies ("experts") of every SO(2) convolution weight per system, with coefficients from one router
(`routing_mlp`, on the composition and the charge, spin and task embedding). With pseudo channels (SO2_m_Conv), each
merged m > 0 weight holds four blocks, [[W1_oo, W2_po], [W2_op, -W1_pp]], and by default all four are mixed from the
same `num_experts` experts, as are `fc_m0_p`, the pseudo m = 0 weight, and `fc_m0_p_gate`, conv1's odd gate logits
(pseudo_gate="parity"). `pseudo_num_experts` changes only the weights that touch a pseudo channel (W2_po, W2_op, W1_pp,
`fc_m0_p` and `fc_m0_p_gate`):

    None   the default: the same experts as the ordinary weights (one MOLE per merged weight, as before)
    0      no experts: one shared weight
    K > 0  K experts with their own router (`routing_mlp_pseudo`, the same inputs and the same shape as `routing_mlp`),
           whatever `num_experts` is

W1_oo always keeps the backbone's `num_experts` experts and router. The four blocks are assembled into the merged
weight once per system and applied as before, so the work per edge does not change; the pseudo experts only save
parameters, gradients and optimizer state. The pseudo channels' own gate rows of conv1's `fc_m0` (computed from
ordinary scalars) stay with the ordinary experts.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from fairchem.core.models.uma.nn.mole import MOLE, MOLEGlobals, interval_intersection

BLOCKS = ("W1_oo", "W2_po", "W2_op", "neg_W1_pp")


def _mix(w: torch.Tensor, coefficients: torch.Tensor | None, num_systems: int) -> torch.Tensor:
    """Per-system weights from experts (K, ...) and coefficients (systems, K), or a shared weight (...) repeated."""
    if coefficients is None:
        return w.expand(num_systems, *w.shape)
    return torch.einsum("e...,be->b...", w, coefficients)


class ParityMOLE(nn.Module):
    """The merged m > 0 weight of a pseudo SO2_m_Conv, with W1_oo mixed from the backbone's experts and the three
    pseudo blocks from the pseudo experts (or shared). Takes the place of `SO2_m_Conv.fc` (a MOLE): the same input and
    output layout (coefficient-major, [ordinary | pseudo] channels per coefficient) and the same per-system matmul."""

    def __init__(self, num_coefficients: int, c: int, cp: int, h: int, hp: int, num_experts: int,
                 global_mole_tensors: MOLEGlobals, pseudo_num_experts: int, global_mole_tensors_pseudo: MOLEGlobals):
        super().__init__()
        if num_experts < 1:
            raise ValueError("ParityMOLE needs the backbone's experts (num_experts > 0)")
        L = num_coefficients
        self.num_coefficients, self.c, self.cp, self.h, self.hp = L, c, cp, h, hp
        self.num_experts, self.pseudo_num_experts = num_experts, pseudo_num_experts
        self.in_features, self.out_features = L * (c + cp), L * (h + hp)
        self.global_mole_tensors = global_mole_tensors
        self.global_mole_tensors_pseudo = global_mole_tensors_pseudo
        pseudo_lead = (pseudo_num_experts,) if pseudo_num_experts > 0 else ()
        # each block at the scale of a layer of its own: uniform within 1 / sqrt(fan-in), as MOLE's init_linear and as
        # match_split_init_ leaves the blocks of a merged MOLE
        shapes = {"W1_oo": ((num_experts,), h, c), "W2_po": (pseudo_lead, h, cp),
                  "W2_op": (pseudo_lead, hp, c), "neg_W1_pp": (pseudo_lead, hp, cp)}
        for kind, (lead, out_ch, in_ch) in shapes.items():
            bound = math.sqrt(1.0 / (L * in_ch))
            self.register_parameter(kind, nn.Parameter(bound * 2 * (torch.rand(*lead, L, out_ch, L, in_ch) - 0.5)))

    def blocks(self) -> dict[str, torch.Tensor]:
        """The four blocks, {"W1_oo", "W2_po", "W2_op", "neg_W1_pp"}, each ([experts,] L, out, L, in), as
        SO2_m_Conv.blocks gives them for a merged weight."""
        return {kind: getattr(self, kind) for kind in BLOCKS}

    def system_weights(self) -> torch.Tensor:
        """The merged weight of every system in the batch: (systems, L (H + Hp), L (C + Cp))."""
        with torch.autocast(device_type=self.W1_oo.device.type, enabled=False):
            co = self.global_mole_tensors.expert_mixing_coefficients
            cp = self.global_mole_tensors_pseudo.expert_mixing_coefficients if self.pseudo_num_experts > 0 else None
            n = co.shape[0]
            oo = _mix(self.W1_oo, co, n)
            po, op, pp = (_mix(getattr(self, k), cp, n) for k in ("W2_po", "W2_op", "neg_W1_pp"))
            w = torch.cat((torch.cat((oo, po), dim=-1), torch.cat((op, pp), dim=-1)), dim=2)
            return w.reshape(n, self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """MOLE.forward (fairchem 2.21.0, the "pytorch" layer type) with these weights: one matmul per system."""
        weights = self.system_weights()
        globals_ = self.global_mole_tensors
        ac_start_idx = globals_.ac_start_idx
        start_idxs = [0] + torch.cumsum(globals_.mole_sizes, dim=0).tolist()
        input_segment = (ac_start_idx, ac_start_idx + x.shape[0])
        out = []
        for n, segment in enumerate(zip(start_idxs, start_idxs[1:])):
            overlap = interval_intersection(input_segment, segment)
            if overlap is not None:
                out.append(F.linear(x[overlap[0] - ac_start_idx:overlap[1] - ac_start_idx], weights[n]))
        result = torch.concatenate(out, dim=0)
        assert result.shape[0] == x.shape[0], f"result shape {result.shape} does not match input shape {x.shape}"
        return result

    def merged_linear_layer(self) -> nn.Linear:
        """One Linear with the first system's weight (merge_MOLE_model, inference on one composition)."""
        linear = nn.Linear(self.in_features, self.out_features, bias=False).to(self.W1_oo.device)
        with torch.no_grad():
            linear.weight.copy_(self.system_weights()[0])
        return linear


def routing_mlp(in_features: int, num_experts: int) -> nn.Sequential:
    """A router of the shape of convert_model_to_MOLE_model's `routing_mlp`, with num_experts outputs."""
    return nn.Sequential(nn.Linear(in_features, num_experts * 2, bias=True), nn.SiLU(),
                         nn.Linear(num_experts * 2, num_experts * 2, bias=True), nn.SiLU(),
                         nn.Linear(num_experts * 2, num_experts, bias=True), nn.SiLU())


def convert_pseudo_experts(model: nn.Module, pseudo_num_experts: int) -> None:
    """Give the pseudo weights of every mixture-of-experts SO(2) convolution of `model` (an eSCNMDMoeBackbone with
    pseudo channels, after convert_model_to_MOLE_model) `pseudo_num_experts` experts of their own (module docstring).
    The new weights are freshly initialised."""
    from .so2_layers import SO2_Convolution

    if pseudo_num_experts < 0:
        raise ValueError(f"pseudo_num_experts {pseudo_num_experts}, expected None, 0 or a positive number")
    if getattr(model, "num_experts", 0) == 0:
        raise ValueError("pseudo_num_experts needs a backbone with experts (num_experts > 0)")
    model.global_mole_tensors_pseudo = MOLEGlobals(expert_mixing_coefficients=None, mole_sizes=None)
    model.routing_mlp_pseudo = (routing_mlp(model.routing_mlp[0].in_features, pseudo_num_experts)
                                if pseudo_num_experts > 0 else None)
    converted = 0
    for conv in model.modules():
        if not isinstance(conv, SO2_Convolution) or conv.pseudo_channels == 0 or not isinstance(conv.fc_m0, MOLE):
            continue
        device = conv.fc_m0.weights.device
        for attr in ("fc_m0_p", "fc_m0_p_gate"):
            old = getattr(conv, attr, None)
            if old is None:
                continue
            if pseudo_num_experts > 0:
                new = MOLE(num_experts=pseudo_num_experts, global_mole_tensors=model.global_mole_tensors_pseudo,
                           in_features=old.in_features, out_features=old.out_features, bias=False)
            else:
                new = nn.Linear(old.in_features, old.out_features, bias=False)
            setattr(conv, attr, new.to(device))
        for m_conv in conv.so2_m_conv:
            m_conv.fc = ParityMOLE(m_conv.num_coefficients, m_conv.sphere_channels, m_conv.pseudo_channels,
                                   m_conv.m_output_channels, m_conv.m_output_pseudo_channels, model.num_experts,
                                   model.global_mole_tensors, pseudo_num_experts,
                                   model.global_mole_tensors_pseudo).to(device)
        converted += 1
    if converted == 0:
        raise ValueError("pseudo_num_experts: no mixture-of-experts SO(2) convolution with pseudo channels found")
