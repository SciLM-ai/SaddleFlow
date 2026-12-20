"""Soft-mode conditions: tell the model which collective direction out of a minimum to follow.

The Hessian at a minimum gives its vibration modes. A condition is a per-atom field (N, 3) in the span of the k softest
modes, normalised so its most-moving atom has length 1, fed to the backbone through the zero-initialised HintFiLM
(TimeFiLMBackbone(inject_hint=True)). The modes are either global (the whole Hessian) or local (radius r): the block of
the Hessian over the mobile atoms within r of a centre atom, the rest held at the minimum. The global soft modes of a
slab are collective phonons that hold little of a local hop; local ones hold much more. No saddle is used at inference:

    training   the condition of a record is its start -> saddle displacement projected onto the k softest modes of the
               start minimum (`project_condition`; local: around the saddle's most-moving atom), optionally tilted
               within a cone in the k-dimensional mode space, so the model learns "go where the condition points"
    inference  random combinations of the same k modes (`random_condition`; local: around a chosen centre atom,
               e.g. the atom of interest whose neighbourhood is also flagged), one per draw

A record whose start has no modes (e.g. a product minimum when only the reactant's Hessian was computed), or whose
condition is dropped (`drop_prob`), gets the zero field: the model also learns to run with no condition.

    soft_modes(atoms, calculator)        Hessian at the minimum over the mobile atoms -> SoftModes
    soft_modes_batched(atoms, evaluate)  the same Hessian, its displaced copies evaluated in batches (make_uma_calculator)
    SoftModes.save / SoftModes.load      .npz files (all modes kept; k is chosen when they are used)
    SoftModes.local(centre, radius)      local modes from the full Hessian's block (exact; no force calls)
    local_soft_modes(atoms, calc, ...)   local modes from force calls over the region only (3 x region atoms + 1)
    SoftModeTable(list of SoftModes)     finds the modes of a structure (same numbers, every atom within 0.05 A)
    SoftModeStore(.npz chunks)           the modes of many minima keyed by id (a MaterialsSaddles endpoint's ms_id)
    SoftConditionDataset(dataset, ...)   adds `hint_field` to every record of a training dataset
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

FLOOR = 0.05        # eV/A^2: eigenvalues are floored here when random conditions are weighted by 1/sqrt(eigenvalue)
SAME_MINIMUM = 0.05  # A: a structure within this (largest per-atom distance, minimum image) is that minimum


@dataclass
class SoftModes:
    """The vibration modes of one minimum, softest first.

    positions (N, 3), numbers (N,), cell (3, 3), mobile (N,) bool, eigenvalues (m,) in eV/A^2 and modes (m, N, 3),
    orthonormal over the mobile atoms and zero on fixed ones. With no fixed atoms the three translations are removed
    (m = 3N - 3); with fixed atoms m = 3 x (mobile atoms).
    """
    positions: np.ndarray
    numbers: np.ndarray
    cell: np.ndarray
    mobile: np.ndarray
    eigenvalues: np.ndarray
    modes: np.ndarray

    def save(self, path):
        np.savez_compressed(path, positions=self.positions, numbers=self.numbers, cell=self.cell, mobile=self.mobile,
                            eigenvalues=self.eigenvalues, modes=self.modes)

    @classmethod
    def load(cls, path) -> SoftModes:
        z = np.load(path)
        return cls(**{k: z[k] for k in ("positions", "numbers", "cell", "mobile", "eigenvalues", "modes")})

    def basis(self, k: int) -> np.ndarray:
        """The k softest modes, (k, N, 3)."""
        if not 0 < k <= len(self.eigenvalues):
            raise ValueError(f"k={k}: this minimum has {len(self.eigenvalues)} modes")
        return self.modes[:k]

    def hessian(self) -> np.ndarray:
        """The Hessian over the mobile coordinates (3n, 3n), rebuilt from the modes. Exact only when every mode is
        kept (fixed atoms present: 3n modes); with the translations removed it is their projection."""
        if getattr(self, "_H", None) is None:
            V = self.modes[:, self.mobile].reshape(len(self.eigenvalues), -1)
            self._H = (V.T * self.eigenvalues) @ V
        return self._H

    def local(self, centre: int, radius: float) -> SoftModes:
        """Local modes: the block of the Hessian over the mobile atoms within `radius` (A, minimum image) of atom
        `centre`, the other atoms held at the minimum. Cached per (centre, radius)."""
        cache = self.__dict__.setdefault("_local", {})
        key = (int(centre), float(radius))
        if key not in cache:
            region = ball(self.positions, self.cell, self.mobile, centre, radius)
            mobile_index = np.cumsum(self.mobile) - 1
            cs = np.array([3 * mobile_index[a] + c for a in region for c in range(3)])
            values, U = np.linalg.eigh(self.hessian()[np.ix_(cs, cs)])
            cache[key] = _from_block(self, region, values, U)
        return cache[key]


def ball(positions, cell, mobile, centre: int, radius: float) -> np.ndarray:
    """The mobile atoms within `radius` (A, minimum image) of atom `centre`, in index order."""
    d = (np.asarray(positions) - np.asarray(positions)[centre]) @ np.linalg.inv(cell)
    d = np.linalg.norm((d - np.round(d)) @ cell, axis=1)
    return np.flatnonzero(np.asarray(mobile) & (d <= radius))


def _from_block(parent: SoftModes, region, values, U) -> SoftModes:
    mobile = np.zeros(len(parent.numbers), bool)
    mobile[region] = True
    modes = np.zeros((len(values), len(parent.numbers), 3))
    modes[:, region] = U.T.reshape(len(values), len(region), 3)
    return SoftModes(positions=parent.positions, numbers=parent.numbers, cell=parent.cell, mobile=mobile,
                     eigenvalues=values, modes=modes)


def local_soft_modes(atoms, calculator, centre: int, radius: float, eps: float = 0.01) -> SoftModes:
    """Local modes of `atoms` (a minimum) by force calls: the forward-difference Hessian block over the mobile atoms
    within `radius` of `centre` (3 x region atoms + 1 force calls), without the full Hessian."""
    from ..classical_saddle_search import PESBackend
    from ..classical_saddle_search.verify import local_hessian

    pes = PESBackend(atoms, calculator)
    region = ball(atoms.get_positions(), np.asarray(atoms.cell), pes.dofs.free, centre, radius)
    H, _, _ = local_hessian(pes, pes.dofs.pack(atoms.get_positions()), region, eps=eps)
    values, U = np.linalg.eigh(H)
    parent = SoftModes(positions=atoms.get_positions().copy(), numbers=atoms.numbers.copy(),
                       cell=np.asarray(atoms.cell).copy(), mobile=pes.dofs.free.copy(), eigenvalues=values, modes=U)
    return _from_block(parent, region, values, U)


def soft_modes(atoms, calculator, eps: float = 0.01) -> SoftModes:
    """Forward-difference Hessian at `atoms` (a minimum) over its mobile atoms, 3 x (mobile atoms) + 1 force calls."""
    from ase.constraints import FixAtoms

    from ..classical_saddle_search import PESBackend
    from ..classical_saddle_search.verify import local_hessian

    pes = PESBackend(atoms, calculator)
    x = pes.dofs.pack(atoms.get_positions())
    free = np.flatnonzero(pes.dofs.free)
    H, coords, _ = local_hessian(pes, x, free, eps=eps)
    if not np.array_equal(coords, np.arange(3 * len(free))):
        raise RuntimeError("the Hessian's coordinates are not the mobile atoms in order")
    fixed_any = any(isinstance(c, FixAtoms) and len(c.get_indices()) for c in atoms.constraints)
    return _modes_from_hessian(atoms, H, free, fixed_any)


def soft_modes_batched(atoms, evaluate, eps: float = 0.01, batch_size: int = 32) -> SoftModes:
    """`soft_modes` with the 3 x (mobile atoms) + 1 force calls made in batches: `evaluate(structures)` returns
    (energies, list of forces), as the second value of saddleflow.classical_saddle_search.make_uma_calculator. The same
    forward-difference Hessian (step `eps`, A), symmetrised, over the atoms FixAtoms leaves free."""
    from ase.constraints import FixAtoms

    fixed = np.zeros(len(atoms), bool)
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            fixed[c.get_indices()] = True
    free = np.flatnonzero(~fixed)
    coords = [(a, c) for a in free for c in range(3)]
    base = atoms.copy()
    base.calc = None
    structures = [base]
    for a, c in coords:
        moved = base.copy()
        moved.positions[a, c] += eps
        structures.append(moved)
    forces = []
    for i in range(0, len(structures), batch_size):
        forces += evaluate(structures[i:i + batch_size])[1]
    f0 = np.asarray(forces[0])[free].reshape(-1)
    H = np.empty((len(coords), len(coords)))
    for col in range(len(coords)):
        H[:, col] = -(np.asarray(forces[col + 1])[free].reshape(-1) - f0) / eps
    return _modes_from_hessian(atoms, 0.5 * (H + H.T), free, bool(fixed.any()))


def _modes_from_hessian(atoms, H, free, fixed_any: bool) -> SoftModes:
    """SoftModes from the Hessian over the coordinates of the atoms `free` (in order); without fixed atoms the three
    uniform translations are projected out."""
    n = len(free)
    mobile = np.zeros(len(atoms), bool)
    mobile[free] = True
    if fixed_any:
        values, V = np.linalg.eigh(H)
    else:                                                   # project out the three uniform translations
        from scipy.linalg import null_space
        T = np.zeros((3 * n, 3))
        for c in range(3):
            T[c::3, c] = 1.0
        Q = null_space(T.T)
        values, V = np.linalg.eigh(Q.T @ H @ Q)
        V = Q @ V
    modes = np.zeros((V.shape[1], len(atoms), 3))
    modes[:, free] = V.T.reshape(V.shape[1], n, 3)
    return SoftModes(positions=atoms.get_positions().copy(), numbers=atoms.numbers.copy(),
                     cell=np.asarray(atoms.cell).copy(), mobile=mobile, eigenvalues=values, modes=modes)


def _normalise(field: np.ndarray) -> np.ndarray:
    scale = np.linalg.norm(field, axis=-1).max()
    return field / scale if scale > 0 else field


def _combine(coeffs: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return _normalise(np.tensordot(coeffs, basis, axes=1))


def project_condition(delta: np.ndarray, basis: np.ndarray, tilt_deg: float = 0.0,
                      rng: np.random.Generator | None = None) -> np.ndarray:
    """Training condition (N, 3): `delta` (start -> saddle, N x 3) projected onto `basis` (k, N, 3), tilted by an
    angle drawn uniformly from [0, tilt_deg] towards a random direction of the k-dimensional mode space."""
    c = np.tensordot(basis, delta, axes=([1, 2], [0, 1]))
    norm = np.linalg.norm(c)
    if norm == 0:
        return np.zeros_like(delta)
    c = c / norm
    if tilt_deg > 0 and len(c) > 1:
        rng = rng or np.random.default_rng()
        e = rng.normal(size=len(c))
        e -= (e @ c) * c
        e /= np.linalg.norm(e)
        a = np.deg2rad(tilt_deg) * rng.uniform()
        c = np.cos(a) * c + np.sin(a) * e
    return _combine(c, basis)


def random_condition(modes: SoftModes, k: int, rng: np.random.Generator, weighting: str = "soft") -> np.ndarray:
    """Inference condition (N, 3): a random combination of the k softest modes, each weighted by 1/sqrt(eigenvalue)
    (`soft`, a thermal-like direction) or equally (`uniform`)."""
    c = rng.normal(size=k)
    if weighting == "soft":
        c = c / np.sqrt(np.maximum(modes.eigenvalues[:k], FLOOR))
    elif weighting != "uniform":
        raise ValueError(f"weighting must be 'soft' or 'uniform', got {weighting!r}")
    return _combine(c, modes.basis(k))


def captured_share(delta: np.ndarray, basis: np.ndarray) -> float:
    """Share of |delta|^2 that lies in the span of `basis` (k, N, 3) (orthonormal modes)."""
    total = float((delta ** 2).sum())
    if total == 0:
        return 0.0
    c = np.tensordot(basis, delta, axes=([1, 2], [0, 1]))
    return float((c ** 2).sum() / total)


def _largest_distance(a, b, cell):
    d = (a - b) @ np.linalg.inv(cell)
    return float(np.linalg.norm((d - np.round(d)) @ cell, axis=-1).max())


class SoftModeTable:
    """The minima that have modes; `find` returns the modes of a structure, or None. It compares a structure with every
    minimum in turn: for a few minima (one surface); SoftModeStore is the one for a dataset."""

    cache_records = True

    def __init__(self, minima: list[SoftModes]):
        self.minima = list(minima)

    def lookup(self, record: dict) -> SoftModes | None:
        """The modes of a training record's start."""
        return self.find(record["start_pos"].numpy(), record["Z"].numpy())

    @classmethod
    def load(cls, paths) -> SoftModeTable:
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        return cls([SoftModes.load(p) for p in paths])

    def find(self, positions, numbers) -> SoftModes | None:
        positions, numbers = np.asarray(positions, float), np.asarray(numbers)
        for m in self.minima:
            if (len(m.numbers) == len(numbers) and np.array_equal(m.numbers, numbers)
                    and _largest_distance(positions, m.positions, m.cell) < SAME_MINIMUM):
                return m
        return None


def endpoint_ms_id(record: dict) -> int | None:
    """The ms_id of a MaterialsSaddles record's start: the reactant's for R2S records, the product's for P2S ones."""
    side = {"R2S": "reactant_info", "P2S": "product_info"}.get(record.get("role"))
    info = (record.get("metadata") or {}).get(side) or {}
    return int(info["ms_id"]) if "ms_id" in info else None


class SoftModeStore:
    """The modes of many minima, keyed by an integer id: for MaterialsSaddles, each endpoint's ms_id
    (examples/MaterialsSaddles/soft_modes.py writes them). `paths`: .npz chunk files, or directories of them. A chunk
    holds, for every id, `<id>.positions`, `.numbers`, `.cell`, `.mobile`, `.eigenvalues` and `.modes` (float32).

    `lookup(record)` finds a training record's start by its ms_id and checks that the stored minimum is that structure
    (the same numbers, every atom within SAME_MINIMUM); it returns None for a start that has no modes. Files are opened
    in each process on first use (DataLoader workers included), and the last `cache_size` minima are kept in memory.
    """

    cache_records = False          # SoftConditionDataset keeps no per-record copy: the store has its own small cache

    FIELDS = ("positions", "numbers", "cell", "mobile", "eigenvalues", "modes")

    def __init__(self, paths, cache_size: int = 256):
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        files = []
        for p in map(Path, paths):
            files += sorted(p.glob("*.npz")) if p.is_dir() else [p]
        if not files:
            raise FileNotFoundError(f"no .npz files in {paths}")
        self.files = [str(f) for f in files]
        self.index: dict[int, int] = {}
        for i, f in enumerate(self.files):
            with np.load(f) as z:
                for name in z.files:
                    if name.endswith(".eigenvalues"):
                        self.index[int(name.split(".")[0])] = i
        self.cache_size = int(cache_size)
        self._handles: dict[int, np.lib.npyio.NpzFile] = {}
        self._pid = None
        self._cache: OrderedDict[int, SoftModes] = OrderedDict()

    def __len__(self):
        return len(self.index)

    def __contains__(self, key):
        return int(key) in self.index

    @staticmethod
    def save_chunk(path, minima: dict[int, SoftModes]):
        arrays = {}
        for key, m in minima.items():
            for field in SoftModeStore.FIELDS:
                value = getattr(m, field)
                arrays[f"{int(key)}.{field}"] = value.astype(np.float32) if field == "modes" else value
        np.savez(path, **arrays)

    def get(self, key: int) -> SoftModes | None:
        key = int(key)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        if key not in self.index:
            return None
        if self._pid != os.getpid():                # a forked worker opens its own file handles
            self._handles, self._pid = {}, os.getpid()
        i = self.index[key]
        if i not in self._handles:
            self._handles[i] = np.load(self.files[i])
        z = self._handles[i]
        m = SoftModes(**{field: np.asarray(z[f"{key}.{field}"]) for field in self.FIELDS})
        m.modes = m.modes.astype(np.float64)
        self._cache[key] = m
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return m

    def lookup(self, record: dict) -> SoftModes | None:
        key = endpoint_ms_id(record)
        m = None if key is None else self.get(key)
        if m is None:
            return None
        positions, numbers = record["start_pos"].numpy().astype(float), record["Z"].numpy()
        if not (np.array_equal(m.numbers, numbers) and _largest_distance(positions, m.positions, m.cell) < SAME_MINIMUM):
            raise ValueError(f"ms_id {key}: the stored minimum is not this record's start")
        return m


class SoftConditionDataset(torch.utils.data.Dataset):
    """Wrap a training dataset so every record carries `hint_field` (N, 3), the soft-mode condition of its start.

    k: modes kept; radius: None for global modes, else local modes around the record's most-moving mobile atom (start
    -> saddle) within this radius (A); tilt_deg: cone of the training condition; drop_prob: share of records with
    modes given the zero field anyway. Records whose start is not in `table` always get the zero field. `hint_field`
    is a function of the record's start -> saddle displacement only, so it is the same whatever start the
    flow-matching recipe then draws. `table` is a SoftModeTable or a SoftModeStore (anything with `lookup(record)`).
    """

    def __init__(self, dataset, table: SoftModeTable, k: int, tilt_deg: float = 0.0, drop_prob: float = 0.0,
                 radius: float | None = None):
        if not 0.0 <= drop_prob <= 1.0:
            raise ValueError("drop_prob must lie in [0, 1]")
        self.dataset, self.table, self.k, self.tilt_deg, self.drop_prob = dataset, table, int(k), tilt_deg, drop_prob
        self.radius = None if radius is None else float(radius)
        self._cache: dict[int, SoftModes | None] = {}

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):                  # stats_cache, num_triplets, ... of the wrapped dataset
        # Never forward special names: DataLoader fetches through a dataset's __getitems__ when it has one, and
        # forwarding Subset's would bypass __getitem__ and drop hint_field.
        if name == "dataset" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def modes_of(self, idx: int, record: dict) -> SoftModes | None:
        if not getattr(self.table, "cache_records", True):
            return self.table.lookup(record)
        if idx not in self._cache:
            self._cache[idx] = self.table.lookup(record)
        return self._cache[idx]

    def __getitem__(self, idx):
        record = dict(self.dataset[idx])
        start = record["start_pos"]
        field = np.zeros(tuple(start.shape))
        modes = self.modes_of(idx, record)
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 62, ()).item()))
        if modes is not None and rng.uniform() >= self.drop_prob:
            delta = (record["saddle_un_pos"] - start).numpy().astype(float)
            delta[~modes.mobile] = 0.0
            if self.radius is not None:
                centre = int(np.argmax(np.linalg.norm(delta, axis=1)))
                modes = modes.local(centre, self.radius)
                delta[~modes.mobile] = 0.0
            field = project_condition(delta, modes.basis(min(self.k, len(modes.eigenvalues))), self.tilt_deg, rng)
        record["hint_field"] = torch.as_tensor(field, dtype=torch.float32)
        return record
