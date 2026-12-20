"""Tests for the soft-mode condition (saddleflow.flow.soft_modes) and its input in SaddleFlow."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from saddleflow.flow.soft_modes import (
    SoftConditionDataset,
    ball,
    local_soft_modes,
    SoftModes,
    SoftModeStore,
    SoftModeTable,
    captured_share,
    endpoint_ms_id,
    project_condition,
    random_condition,
    soft_modes,
    soft_modes_batched,
)


def _cluster(fixed=True):
    at = Atoms("Cu5", positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0], [1.25, 1.25, 1.8]],
               cell=[12, 12, 12], pbc=True)
    at.positions += 3.0
    if fixed:
        at.set_constraint(FixAtoms(indices=[0, 1]))
    at.calc = EMT()
    BFGS(at, logfile=None).run(fmax=1e-4)
    return at


@pytest.fixture(scope="module")
def fixed_modes():
    at = _cluster(True)
    return at, soft_modes(at, EMT(), eps=1e-3)


def _flat(m):
    return m.modes.reshape(len(m.modes), -1)


def test_modes_with_fixed_atoms(fixed_modes):
    at, m = fixed_modes
    assert m.modes.shape == (9, 5, 3) and np.all(np.diff(m.eigenvalues) >= -1e-9)
    assert np.allclose(m.modes[:, :2], 0) and np.array_equal(m.mobile, [False, False, True, True, True])
    assert np.allclose(_flat(m) @ _flat(m).T, np.eye(9), atol=1e-8)


def test_modes_without_fixed_atoms_drop_translations():
    at = _cluster(False)
    m = soft_modes(at, EMT(), eps=1e-3)
    assert m.modes.shape == (12, 5, 3)
    assert np.allclose(_flat(m) @ _flat(m).T, np.eye(12), atol=1e-8)
    assert np.abs(m.modes.sum(axis=1)).max() < 1e-8                      # orthogonal to every uniform translation


def test_save_load_and_table(fixed_modes, tmp_path):
    at, m = fixed_modes
    m.save(tmp_path / "m.npz")
    table = SoftModeTable.load(tmp_path / "m.npz")
    assert table.find(at.positions + 0.01, at.numbers) is not None
    assert table.find(at.positions + np.array([12.0, 0, 0]), at.numbers) is not None          # another image
    far = at.positions.copy(); far[4] += 0.3
    assert table.find(far, at.numbers) is None


def _emt_batch(structures):
    """make_uma_calculator's batched access, with EMT."""
    forces, energies = [], []
    for at in structures:
        at = at.copy(); at.calc = EMT()
        forces.append(at.get_forces(apply_constraint=False)); energies.append(at.get_potential_energy())
    return np.array(energies), forces


@pytest.mark.parametrize("fixed", [True, False])
def test_batched_hessian_is_the_serial_one(fixed):
    at = _cluster(fixed)
    serial = soft_modes(at, EMT(), eps=1e-3)
    batched = soft_modes_batched(at, _emt_batch, eps=1e-3, batch_size=4)       # several batches, the last one short
    assert np.allclose(batched.eigenvalues, serial.eigenvalues, atol=1e-8)
    assert np.array_equal(batched.mobile, serial.mobile)
    overlap = np.abs(_flat(batched) @ _flat(serial).T)                        # the same modes, up to sign
    assert np.allclose(np.diag(overlap), 1.0, atol=1e-6)


def _ms_record(start, saddle, Z, role, ms_id):
    side = {"R2S": "reactant_info", "P2S": "product_info"}[role]
    return {"start_pos": torch.as_tensor(start, dtype=torch.float32),
            "saddle_un_pos": torch.as_tensor(saddle, dtype=torch.float32), "Z": torch.as_tensor(Z), "role": role,
            "metadata": {side: {"ms_id": ms_id}}}


def test_store_finds_starts_by_ms_id(fixed_modes, tmp_path):
    at, m = fixed_modes
    SoftModeStore.save_chunk(tmp_path / "c0.npz", {101: m})
    SoftModeStore.save_chunk(tmp_path / "c1.npz", {202: m})
    store = SoftModeStore(tmp_path)
    assert len(store) == 2 and 101 in store and 303 not in store
    saddle = at.positions.copy(); saddle[4, 0] += 0.7
    r = _ms_record(at.positions + np.array([12.0, 0, 0]), saddle, at.numbers, "P2S", 202)     # another image
    assert endpoint_ms_id(r) == 202
    got = store.lookup(r)
    assert np.allclose(got.eigenvalues, m.eigenvalues) and np.allclose(got.modes, m.modes, atol=1e-6)
    assert store.lookup(_ms_record(at.positions, saddle, at.numbers, "R2S", 303)) is None           # no modes
    far = at.positions.copy(); far[4] += 0.3
    with pytest.raises(ValueError, match="not this record's start"):
        store.lookup(_ms_record(far, saddle, at.numbers, "R2S", 101))


def test_dataset_on_a_store(fixed_modes, tmp_path):
    at, m = fixed_modes
    SoftModeStore.save_chunk(tmp_path / "c0.npz", {7: m})
    saddle = at.positions.copy(); saddle[4, 0] += 0.7
    records = [_ms_record(at.positions, saddle, at.numbers, "R2S", 7),
               _ms_record(at.positions, saddle, at.numbers, "P2S", 8)]
    base = type("L", (torch.utils.data.Dataset,), {"__len__": lambda self: 2, "__getitem__": lambda self, i: records[i]})()
    ds = SoftConditionDataset(base, SoftModeStore(tmp_path), k=4)
    expect = project_condition((saddle - at.positions) * m.mobile[:, None], m.basis(4))
    assert np.allclose(ds[0]["hint_field"].numpy(), expect, atol=1e-5)
    assert torch.equal(ds[1]["hint_field"], torch.zeros(5, 3))
    assert not ds._cache                                      # the store keeps its own cache, not one per record


def test_dataloader_over_a_subset_keeps_the_field(fixed_modes, tmp_path):
    """train.py wraps Subsets; DataLoader must fetch through the wrapper, not through Subset.__getitems__."""
    at, m = fixed_modes
    SoftModeStore.save_chunk(tmp_path / "c0.npz", {7: m})
    saddle = at.positions.copy(); saddle[4, 0] += 0.7
    records = [_ms_record(at.positions, saddle, at.numbers, "R2S", 7)] * 3
    base = type("L", (torch.utils.data.Dataset,), {"__len__": lambda self: 3, "__getitem__": lambda self, i: records[i]})()
    ds = SoftConditionDataset(torch.utils.data.Subset(base, [0, 1, 2]), SoftModeStore(tmp_path), k=4)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=lambda b: b)))
    assert all("hint_field" in r for r in batch)


def test_projection_in_span_and_normalised(fixed_modes):
    _, m = fixed_modes
    basis = m.basis(4)
    delta = np.tensordot(np.array([0.3, -0.2, 0.1, 0.05]), basis, axes=1)
    field = project_condition(delta, basis)
    scale = np.linalg.norm(delta, axis=1).max()
    assert np.allclose(field, delta / scale) and np.isclose(np.linalg.norm(field, axis=1).max(), 1)
    assert captured_share(delta, basis) == pytest.approx(1.0)
    assert np.allclose(project_condition(np.zeros_like(delta), basis), 0)
    assert np.allclose(project_condition(-delta, basis), -field)                   # the sign follows the saddle


def test_tilt_stays_in_its_cone(fixed_modes):
    _, m = fixed_modes
    basis = m.basis(6)
    delta = np.tensordot(np.random.default_rng(0).normal(size=6), basis, axes=1)
    c0 = np.tensordot(basis, project_condition(delta, basis), axes=([1, 2], [0, 1]))
    rng = np.random.default_rng(1)
    for _ in range(50):
        c = np.tensordot(basis, project_condition(delta, basis, tilt_deg=20, rng=rng), axes=([1, 2], [0, 1]))
        cos = c @ c0 / np.linalg.norm(c) / np.linalg.norm(c0)
        assert cos >= np.cos(np.deg2rad(20)) - 1e-9


def test_random_condition(fixed_modes):
    _, m = fixed_modes
    rng = np.random.default_rng(0)
    for w in ("soft", "uniform"):
        f = random_condition(m, 4, rng, w)
        assert np.allclose(f[:2], 0) and np.isclose(np.linalg.norm(f, axis=1).max(), 1)
        assert captured_share(f, m.basis(4)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        random_condition(m, 4, rng, "flat")


class _Records(torch.utils.data.Dataset):
    def __init__(self, starts, saddles, Z):
        self.starts, self.saddles, self.Z = starts, saddles, Z

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        return {"start_pos": torch.as_tensor(self.starts[i], dtype=torch.float32),
                "saddle_un_pos": torch.as_tensor(self.saddles[i], dtype=torch.float32), "Z": torch.as_tensor(self.Z)}


def test_dataset_conditions_only_starts_with_modes(fixed_modes):
    at, m = fixed_modes
    saddle = at.positions.copy(); saddle[4, 0] += 0.7
    other = at.positions.copy(); other[4] += 0.5                       # a different minimum: no modes
    base = _Records([at.positions, other], [saddle, saddle + 0.5], at.numbers)
    ds = SoftConditionDataset(base, SoftModeTable([m]), k=4)
    r0, r1 = ds[0], ds[1]
    assert r0["hint_field"].shape == (5, 3) and r0["hint_field"].abs().max() > 0
    assert torch.equal(r1["hint_field"], torch.zeros(5, 3))
    dropped = SoftConditionDataset(base, SoftModeTable([m]), k=4, drop_prob=1.0)
    assert torch.equal(dropped[0]["hint_field"], torch.zeros(5, 3))
    expect = project_condition((saddle - at.positions) * m.mobile[:, None], m.basis(4))
    assert np.allclose(r0["hint_field"].numpy(), expect, atol=1e-5)


def test_local_modes_are_the_hessian_block(fixed_modes):
    at, m = fixed_modes
    region = ball(at.positions, np.asarray(at.cell), m.mobile, 4, 3.0)
    assert set(region) <= {2, 3, 4} and 4 in region
    loc = m.local(4, 3.0)
    direct = local_soft_modes(at, EMT(), 4, 3.0, eps=1e-3)
    assert loc.modes.shape == (3 * len(region), 5, 3) and np.array_equal(loc.mobile, direct.mobile)
    assert np.allclose(loc.eigenvalues, direct.eigenvalues, atol=1e-6)
    out = np.setdiff1d(np.arange(5), region)
    assert np.allclose(loc.modes[:, out], 0)
    flat = loc.modes.reshape(len(loc.modes), -1)
    assert np.allclose(flat @ flat.T, np.eye(len(loc.modes)), atol=1e-8)
    assert m.local(4, 3.0) is loc                                            # cached


def test_dataset_local_condition_lives_on_the_ball(fixed_modes):
    at, m = fixed_modes
    saddle = at.positions.copy(); saddle[4, 0] += 0.7; saddle[2, 1] += 0.1
    ds = SoftConditionDataset(_Records([at.positions], [saddle], at.numbers), SoftModeTable([m]), k=2, radius=2.0)
    f = ds[0]["hint_field"].numpy()
    region = ball(at.positions, np.asarray(at.cell), m.mobile, 4, 2.0)          # around the most-moving atom, 4
    assert np.allclose(np.delete(f, region, axis=0), 0) and np.abs(f[region]).max() > 0
    loc = m.local(4, 2.0)
    expect = project_condition((saddle - at.positions) * loc.mobile[:, None], loc.basis(2))
    assert np.allclose(f, expect, atol=1e-5)


# ---------------------------------------------------------------- the condition input of the model
fairchem = pytest.importorskip("fairchem.core")


@pytest.fixture()
def conditioned():
    from test_pretrained import TINY
    from saddleflow.pretrained import SaddleFlow

    torch.manual_seed(0)
    m = SaddleFlow({**TINY, "soft_condition": {"k": 4}}).to("cpu").eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.01)
    return m


def test_model_without_condition_refuses_one():
    from test_pretrained import TINY, _cell
    from saddleflow.pretrained import SaddleFlow

    m = SaddleFlow(TINY).eval()
    assert not m.backbone.inject_hint
    with pytest.raises(ValueError):
        m.propose(_cell(), n=1, seed=0, condition=np.zeros((4, 3)))


def test_condition_none_is_the_zero_field_and_a_condition_matters(conditioned):
    from test_pretrained import _cell

    at = _cell()
    none = conditioned.propose(at, n=2, seed=0)
    zero = conditioned.propose(at, n=2, seed=0, condition=np.zeros((4, 3)))
    field = np.zeros((2, 4, 3)); field[:, 1:] = np.random.default_rng(0).normal(size=(2, 3, 3))
    given = conditioned.propose(at, n=2, seed=0, condition=field)
    for a, b, c in zip(none, zero, given):
        assert np.allclose(a.positions, b.positions, atol=1e-5)
        assert np.abs(a.positions - c.positions).max() > 1e-4
        assert np.allclose(c.positions[0], at.positions[0], atol=1e-5)          # the frozen atom never moves
    with pytest.raises(ValueError):
        conditioned.propose(at, n=2, seed=0, condition=np.zeros((3, 4, 3)))


@pytest.mark.parametrize("separation", [False, True, "uma_o3"])
def test_rotation_and_mirror_with_condition(separation):
    """The condition is a polar vector field: rotating (or, with conv-layer separation or the uma_o3 backbone with
    pseudo channels, mirroring and inverting) the structure and the field together rotates (mirrors) the velocity."""
    from fairchem.core.datasets.collaters.simple_collater import data_list_collater
    from scipy.spatial.transform import Rotation
    from test_pretrained import TINY, _cell
    from saddleflow.data.transforms import transform_structure
    from saddleflow.flow.matching import build_atomic_data
    from saddleflow.pretrained import SaddleFlow

    torch.manual_seed(0)
    cfg = {**TINY, "soft_condition": {"k": 4}, "conv_layer_separation": separation is True}
    if separation == "uma_o3":
        cfg["backbone"] = {**TINY["backbone"], "pseudo_channels": 4, "pseudo_hidden_channels": 4}
    m = SaddleFlow(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.05)
    at = _cell(fix_first=False)
    field = np.random.default_rng(3).normal(size=(4, 3))

    def velocity(atoms, h):
        rec = m._record(atoms, None)
        x = torch.as_tensor(atoms.positions, dtype=torch.float32)
        b = data_list_collater([build_atomic_data(x, rec["Z"], rec["cell"], rec["task_name"], rec["charge"],
                                                  rec["spin"], rec["fixed"])], otf_graph=True)
        t = torch.full((1,), 0.3)
        with torch.no_grad():
            e = m.backbone(b, t, b.batch, hint=torch.as_tensor(h, dtype=torch.float32))["node_embedding"]
            return m.velocity_head(e, t, b.batch)

    v = velocity(at, field)
    assert (v - velocity(at, np.zeros_like(field))).norm() > 1e-4 * v.norm()           # the field reaches the output
    maps = [Rotation.random(random_state=1).as_matrix()] + ([-np.eye(3), np.diag([1.0, 1.0, -1.0])] if separation else [])
    for R in maps:
        Rt = torch.as_tensor(R, dtype=torch.float32)
        v_map = velocity(transform_structure(at, R), field @ R.T)
        assert ((v_map - v @ Rt.T).norm() / v.norm()).item() < 1e-4, R
