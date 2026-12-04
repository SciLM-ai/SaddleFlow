"""
Torch transforms used inside the flow loop (training and inference).

All functions are pure torch: autograd-safe, device-agnostic, no ASE/numpy.
MIC unwrap is not here — it lives in `core.py` and is applied once at data
conversion / dataset `__getitem__` time, so it does not run inside the flow
loop.
"""

import torch


def wrap_positions(positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
    """Wrap Cartesian positions into the unit cell.

    Uses the fractional round-trip `frac = pos @ inv(cell); frac -= floor(frac);
    pos = frac @ cell`. The convention matches `ase.geometry.wrap_positions`
    with `pretty_translation=False` (the default in fairchem's data pipeline).

    Args:
        positions: (..., N, 3) float tensor in Å. Lattice vectors are assumed
            to be the ROWS of `cell`, matching ASE.
        cell: (3, 3) or (..., 3, 3) float tensor in Å.

    Returns:
        Wrapped positions, same shape as input.
    """
    # These are matmuls: torch.autocast would run them in bf16, quantising
    # ~10 A coordinates to ~0.05 A. Force at least fp32 regardless of autocast (fp64 input stays fp64).
    wide = torch.promote_types(positions.dtype, torch.float32)
    with torch.autocast(device_type=positions.device.type, enabled=False):
        p32 = positions.to(wide)
        c32 = cell.to(wide)
        frac = p32 @ torch.linalg.inv(c32)
        frac = frac - torch.floor(frac)
        out = frac @ c32
    return out.to(positions.dtype)


def mic_displacement(
    target: torch.Tensor,
    current: torch.Tensor,
    cell: torch.Tensor,
) -> torch.Tensor:
    """Per-atom shortest-image displacement `target − current` under PBC.

    Used by Mode-1 (product-conditional) flow: at each integration step we need
    the vector from the current configuration `x_t` to a fixed partner endpoint
    (R or P), and we want the *nearest periodic image* of the partner so the
    direction is locally meaningful when `x_t` has been wrapped into the cell.

    The fractional round-trip `frac = delta @ inv(cell); frac -= round(frac);
    delta = frac @ cell` gives the unique image whose fractional coordinates
    lie in [-½, ½]^3 — i.e., the closest one. Returns the same shape as input.
    """
    # Same autocast hazard as `wrap_positions`: these are matmuls, so
    # torch.autocast silently runs them in bf16/fp16. The error here is much
    # smaller than in `wrap_positions` (measured 0.0001 A mean / 0.008 A max vs
    # 0.027 / 0.094) because this operates on DIFFERENCES of order 1 A rather
    # than absolute coordinates of order 10 A, and bf16's representable-value
    # spacing grows with magnitude. It is still the training target and the
    # delta_R/delta_P conditioning signal, so pin it too.
    dev = target.device.type
    wide = torch.promote_types(target.dtype, torch.float32)
    with torch.autocast(device_type=dev, enabled=False):
        delta = target.to(wide) - current.to(wide)
        c32 = cell.to(wide)
        frac = delta @ torch.linalg.inv(c32)
        frac = frac - torch.round(frac)
        out = frac @ c32
    return out.to(target.dtype)


def gaussian_perturbation(
    mobile_mask: torch.Tensor,
    sigma: float | torch.Tensor,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw an isotropic Gaussian `N(0, σ² · I_{3M})` over mobile atoms; zero on frozen.

    Matches the perturbation in CLAUDE.md §"Perturbation geometry" used by
    objectives (1), (2), and inference. `σ` is in Å.

    Args:
        mobile_mask: (N,) bool tensor; True for mobile atoms.
        sigma: standard deviation in Å. Scalar or 0-d tensor.
        generator: optional `torch.Generator` for reproducibility.
        dtype: output dtype (default float32).

    Returns:
        (N, 3) perturbation tensor on `mobile_mask.device`, with zeros on frozen rows.
    """
    device = mobile_mask.device
    n = mobile_mask.shape[0]
    eps = torch.zeros(n, 3, dtype=dtype, device=device)
    m = int(mobile_mask.sum().item())
    if m == 0:
        return eps
    noise = torch.randn(m, 3, dtype=dtype, device=device, generator=generator)
    eps[mobile_mask] = noise * sigma
    return eps


def transform_structure(atoms, R):
    """A copy of ASE `atoms` with the orthogonal 3x3 map R (a rotation, mirror or inversion) applied.

    Positions become R r. If R maps the lattice onto itself (always true for inversion) the original cell
    is kept; otherwise the cell is mapped too, and a mirror's left-handed cell is made right-handed again
    by negating its last vector, which leaves the lattice unchanged. Map positions back with `p @ R`.
    """
    import numpy as np

    out = atoms.copy()
    out.set_positions(atoms.positions @ np.asarray(R).T, apply_constraint=False)
    old = atoms.cell.array
    new = old @ np.asarray(R).T
    M = new @ np.linalg.inv(old)
    if np.allclose(M, np.round(M), atol=1e-6) and np.isclose(abs(np.linalg.det(np.round(M))), 1):
        new = old
    elif np.linalg.det(new) * np.linalg.det(old) < 0:
        new[2] *= -1
    out.set_cell(new)
    return out
