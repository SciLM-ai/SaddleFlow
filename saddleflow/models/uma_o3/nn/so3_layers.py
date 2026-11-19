# Ported over from fairchem's UMA: https://github.com/facebookresearch/fairchem/blob/fairchem_core-2.21.0/src/fairchem/core/models/uma/nn/so3_layers.py
# Copied from release fairchem_core-2.21.0 (commit f47a0a6f0f594ea051b70091304864242df933e1). Modified for parity (ordinary and pseudo channels; see git history). fairchem is MIT-licensed; see LICENSE in this directory.

"""
Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

from __future__ import annotations

import math

import torch


class SO3_Linear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        lmax: int,
        pseudo_in_features: int = 0,
        pseudo_out_features: int = 0,
    ) -> None:
        """
        1. Use `torch.einsum` to prevent slicing and concatenation
        2. Need to specify some behaviors in `no_weight_decay` and weight initialization.

        Parity: with pseudo features the input is [ordinary (in_features) | pseudo (pseudo_in_features)]
        along channels, and the output is [ordinary | pseudo] the same way. `weight` and `bias` map ordinary
        to ordinary as before; `weight_p` maps pseudo to pseudo and there is no pseudo bias.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.lmax = lmax
        self.pseudo_in_features = pseudo_in_features
        self.pseudo_out_features = pseudo_out_features
        assert (pseudo_in_features > 0) == (pseudo_out_features > 0)

        self.weight = torch.nn.Parameter(
            torch.randn((self.lmax + 1), out_features, in_features)
        )
        bound = 1 / math.sqrt(self.in_features)
        torch.nn.init.uniform_(self.weight, -bound, bound)
        self.bias = torch.nn.Parameter(torch.zeros(out_features))

        if self.pseudo_in_features > 0:
            self.weight_p = torch.nn.Parameter(
                torch.empty((self.lmax + 1), pseudo_out_features, pseudo_in_features)
            )
            bound_p = 1 / math.sqrt(self.pseudo_in_features)
            torch.nn.init.uniform_(self.weight_p, -bound_p, bound_p)

        expand_index = torch.zeros([(lmax + 1) ** 2]).long()
        for lval in range(lmax + 1):
            start_idx = lval**2
            length = 2 * lval + 1
            expand_index[start_idx : (start_idx + length)] = lval
        self.register_buffer("expand_index", expand_index, persistent=False)

    def forward(self, input_embedding):
        if self.pseudo_in_features > 0:
            return self._forward_parity(input_embedding)
        weight = torch.index_select(
            self.weight, dim=0, index=self.expand_index
        )  # [(L_max + 1) ** 2, C_out, C_in]
        # NOTE: einsum may return non-contiguous tensors depending on input layout.
        # This caused torch.compile recompiles due to changing tensor strides.
        # Adding .contiguous() ensures consistent memory layout.
        out = torch.einsum(
            "bmi, moi -> bmo", input_embedding, weight
        ).contiguous()  # [N, (L_max + 1) ** 2, C_out]
        bias = self.bias.view(1, 1, self.out_features)
        out[:, 0:1, :] = out.narrow(1, 0, 1) + bias
        return out

    def _forward_parity(self, input_embedding):
        x_o, x_p = input_embedding.split(
            (self.in_features, self.pseudo_in_features), dim=2
        )
        weight = torch.index_select(self.weight, dim=0, index=self.expand_index)
        weight_p = torch.index_select(self.weight_p, dim=0, index=self.expand_index)
        out_o = torch.einsum("bmi, moi -> bmo", x_o, weight).contiguous()
        out_o[:, 0:1, :] = out_o.narrow(1, 0, 1) + self.bias.view(1, 1, self.out_features)
        out_p = torch.einsum("bmi, moi -> bmo", x_p, weight_p)
        return torch.cat((out_o, out_p), dim=2)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(in_features={self.in_features}, out_features={self.out_features}, lmax={self.lmax})"
