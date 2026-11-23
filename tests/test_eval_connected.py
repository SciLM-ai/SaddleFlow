"""eval_connected_uncond.py: the two curvature options (--hessian dense / lowest) and the barrier limit."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "MaterialsSaddles"))
from eval_connected_uncond import hessian_index, outcome, verdict      # noqa: E402

from saddleflow.classical_saddle_search import PESBackend              # noqa: E402


class _Quadratic(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, h, x0):
        super().__init__()
        self.h, self.x0 = h, x0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        dx = atoms.get_positions().ravel() - self.x0
        self.results = {"energy": 0.5 * dx @ self.h @ dx, "forces": -(self.h @ dx).reshape(-1, 3)}


def _pes(negatives, n_free=8, fixed=True, seed=0):
    """A quadratic surface over n_free free atoms with `negatives` negative eigenvalues (one fixed atom, or none)."""
    rng = np.random.default_rng(seed)
    n = n_free + (1 if fixed else 0)
    at = Atoms("H" * n, positions=rng.uniform(0, 8, (n, 3)), cell=[12] * 3, pbc=True)
    dim = 3 * n_free
    spectrum = np.concatenate([-np.linspace(0.4, 0.8, negatives), np.linspace(0.3, 3.0, dim - negatives)])
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    h = np.eye(3 * n) * 10.0
    if fixed:
        at.set_constraint(FixAtoms(indices=[0]))
        h[3:, 3:] = q @ np.diag(spectrum) @ q.T
    else:
        # a periodic cell: the three uniform translations are exact zero modes, the rest of the spectrum is orthogonal
        t = np.zeros((n, 3, 3))
        for k in range(3):
            t[:, k, k] = 1.0
        t = t.reshape(dim, 3) / np.sqrt(n)
        rest = rng.normal(size=(dim, dim - 3))
        rest -= t @ (t.T @ rest)
        rest, _ = np.linalg.qr(rest)
        spectrum = spectrum[: dim - 3]
        h = rest @ np.diag(spectrum) @ rest.T
    at.calc = _Quadratic(h, at.get_positions().ravel())
    pes = PESBackend(at, at.calc)
    return pes, pes.dofs.pack(at.positions), np.sort(spectrum)


@pytest.mark.parametrize("negatives", [0, 1, 2])
def test_lowest_matches_dense(negatives):
    pes, x, spectrum = _pes(negatives)
    k_dense, v_dense, vec_dense, calls_dense = hessian_index(pes, x, "dense")
    k_low, v_low, vec_low, calls_low = hessian_index(pes, x, "lowest", n_modes=3)
    assert k_dense == k_low == negatives
    assert np.allclose(v_dense, spectrum, atol=1e-4)
    assert np.allclose(v_low, spectrum[:3], atol=1e-3)
    assert abs(vec_low[:, 0] @ vec_dense[:, 0]) > 0.999                    # the same lowest mode (up to sign)
    assert calls_dense == 2 * len(x) and calls_low > 0          # fewer than dense only for large systems


def test_lowest_caps_the_index_at_n_modes():
    pes, x, _ = _pes(4)
    assert hessian_index(pes, x, "dense")[0] == 4
    assert hessian_index(pes, x, "lowest", n_modes=3)[0] == 3                # "at least 3"


def test_lowest_with_no_fixed_atom_ignores_translations():
    """With no fixed atom the three uniform translations are projected out (lowest_modes_block)."""
    pes, x, _ = _pes(1, fixed=False)
    assert pes.dofs.dimension == 24
    k, values, _, _ = hessian_index(pes, x, "lowest", n_modes=3)
    assert k == 1 and np.isclose(values[0], -0.4, atol=1e-3)


def test_unknown_hessian_raises():
    pes, x, _ = _pes(1)
    with pytest.raises(ValueError):
        hessian_index(pes, x, "full")


def test_barrier_limit_per_row():
    row = dict(endpoint_index=1, endpoint_to_minimum=1.0, refined_index=1, distance=0.05, barrier=1.4, connected=True)
    assert outcome(row) == "first-order saddle above 1 eV"                    # rows from before the option: 1 eV
    assert outcome(dict(row, max_barrier=2.0)) == "first-order saddle within 0.2 A, connected"
    assert verdict(dict(row, max_barrier=2.0)) == "success"
