"""Parity-aware (O(3)) copy of fairchem's UMA backbone.

Ported over from fairchem's UMA: https://github.com/facebookresearch/fairchem/tree/fairchem_core-2.21.0/src/fairchem/core/models/uma
(release fairchem_core-2.21.0, commit f47a0a6f0f594ea051b70091304864242df933e1). Modules are imported explicitly, not
here, so that importing this package does not touch fairchem's model registry.
"""
