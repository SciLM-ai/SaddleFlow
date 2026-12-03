"""saddleflow.flow.traj_bias: metadynamics-style hills along earlier draws' trajectories, and propose(traj_bias=...)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from saddleflow.flow.traj_bias import TrajBias


def _slab(fixed=True, n=6, seed=0):
    rng = np.random.default_rng(seed)
    at = Atoms("Cu" * n, positions=rng.uniform(4, 8, (n, 3)), cell=[12.0, 12.0, 12.0], pbc=True)
    if fixed:
        at.set_constraint(FixAtoms(indices=[0]))
    return at


def _direction(at, seed, length=3.0, fixed=True):
    """A random displacement of the mobile atoms of `at`, of the given length, (N, 3) float64."""
    d = np.random.default_rng(seed).normal(size=(len(at), 3))
    if fixed:
        d[0] = 0.0
    else:
        d -= d.mean(0)
    return length * d / np.linalg.norm(d)


def _rotate_towards(d, e, degrees):
    """d turned by `degrees` towards e (both (N, 3)), keeping its length."""
    u = d / np.linalg.norm(d)
    p = e - (e.ravel() @ u.ravel()) * u
    p /= np.linalg.norm(p)
    a = math.radians(degrees)
    return np.linalg.norm(d) * (math.cos(a) * u + math.sin(a) * p)


def _angle(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def _setup(fixed=True, tilt=10.0, **kw):
    """One hill at R + d0 and a point R + d, d at `tilt` degrees from d0; returns (bias, key, R, d0, point)."""
    at = _slab(fixed)
    bias = TrajBias(**{"width": 20, "strength": 10, "max_push": 100.0, **kw})
    key = bias.register(at)
    d0 = _direction(at, 1, fixed=fixed)
    bias.deposit(key, [at.positions + d0])
    d = _rotate_towards(d0, _direction(at, 2, fixed=fixed), tilt)
    return bias, key, at.positions, d0, torch.as_tensor(at.positions + d, dtype=torch.float32)


# ---------------------------------------------------------------- the push
def test_turn_rotates_away_and_keeps_length():
    bias, key, R, d0, point = _setup()
    delta, st = bias.turn(key, point, move=1.0)
    assert delta is not None and st["turn"] > 0
    before, after = point.numpy() - R, point.numpy() + delta.numpy() - R
    assert np.isclose(np.linalg.norm(after), np.linalg.norm(before), rtol=1e-5)          # a rotation
    assert _angle(after, d0) > _angle(before, d0) + 0.5 * st["turn"]                     # away from the hill
    assert np.isclose(_angle(after, before), st["turn"], atol=1e-3)


def test_turn_is_zero_on_fixed_atoms_and_mean_free_without_them():
    bias, key, _, _, point = _setup(fixed=True)
    delta, _ = bias.turn(key, point, move=1.0)
    assert torch.all(delta[0] == 0)
    bias, key, _, _, point = _setup(fixed=False)
    delta, _ = bias.turn(key, point, move=1.0)
    assert torch.allclose(delta.mean(0), torch.zeros(3), atol=1e-6)


def test_cap_limits_the_move():
    bias, key, _, _, point = _setup(max_push=0.05, strength=40)
    delta, st = bias.turn(key, point, move=1.0)
    assert st["capped"] and float(delta.norm()) <= 0.05 + 1e-5
    assert np.isclose(st["ratio"], 0.05, rtol=1e-3)


def test_bias_grows_as_the_point_leaves_the_start():
    bias, key, R, d0, _ = _setup()
    d = _rotate_towards(d0, _direction(_slab(), 2), 10.0)
    turns = []
    for scale in (0.05, 0.3, 1.0):                       # |d| = 0.15, 0.9, 3 A
        point = torch.as_tensor(R + scale * d, dtype=torch.float32)
        turns.append(bias.turn(key, point, move=1.0)[1]["turn"])
    assert turns[0] < turns[1] < turns[2]
    assert np.isclose(turns[2] / turns[0], (1 - math.exp(-3.0)) / (1 - math.exp(-0.15)), rtol=1e-3)


def test_far_from_every_hill_nothing_happens():
    bias, key, _, _, point = _setup(tilt=85.0)            # beyond 4 widths (80 degrees)
    delta, st = bias.turn(key, point, move=1.0)
    assert delta is None and st["nearest"] > 80
    empty = TrajBias()                                    # no hills at all
    assert empty.turn(empty.register(_slab()), point, 1.0)[0] is None
    bias, key, _, _, point = _setup(strength=0)
    assert bias.turn(key, point, 1.0)[0] is None


def test_profiles_cone_pushes_hardest_at_the_centre():
    turns = {}
    for profile in ("cone", "gaussian"):
        for tilt in (1.0, 20.0):
            bias, key, _, _, point = _setup(tilt=tilt, profile=profile)
            turns[profile, tilt] = bias.turn(key, point, 1.0)[1]["turn"]
    assert turns["cone", 1.0] > turns["cone", 20.0]                 # exp(-a^2/2w^2): largest at the centre
    assert turns["gaussian", 1.0] < turns["gaussian", 20.0]         # the slope of a Gaussian: zero at the centre
    assert np.isclose(turns["gaussian", 20.0], turns["cone", 1.0], rtol=0.05)   # both ~h at their peak


# ---------------------------------------------------------------- the hills
def test_well_tempered_heights_and_merging():
    at = _slab()
    g = 1 - math.exp(-3.0)                               # the envelope at 3 A, length 1
    bias = TrajBias(tempering=1.0)
    key = bias.register(at)
    p = at.positions + _direction(at, 1)
    h = bias.deposit(key, [p, p, p])
    assert np.isclose(h[0], g) and np.isclose(h[1], g * math.exp(-g)) and np.isclose(h[2], g * math.exp(-(g + h[1])))
    assert bias.hills(key) == 1                           # the same direction: one hill, heights added
    plain = TrajBias(tempering=0)
    k2 = plain.register(at)
    assert np.allclose(plain.deposit(k2, [p, p]), [g, g])


def test_symmetry_copies():
    """Four mobile atoms on a square about a fixed one: a 90-degree rotation maps the structure onto itself."""
    c = np.array([6.0, 6.0, 6.0])
    sq = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    at = Atoms("Cu5", positions=[c] + [c + [2 * x, 2 * y, 0] for x, y in sq], cell=[12.0] * 3, pbc=True)
    at.set_constraint(FixAtoms(indices=[0]))
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    perm = np.array([0, 2, 3, 4, 1])                      # atom 1 at +x goes to atom 2 at +y, ...
    assert np.allclose((at.positions[1:] - c) @ rot.T, at.positions[perm[1:]] - c)
    ops = [(perm, rot), (perm[perm], rot @ rot), (perm[perm[perm]], rot @ rot @ rot)]
    bias = TrajBias(symmetries=ops)
    key = bias.register(at)
    d = np.zeros((5, 3)); d[1] = [1.0, 0.0, 0.0]          # atom 1 moves along +x
    bias.deposit(key, [at.positions + d])
    assert bias.hills(key) == 4
    u = bias._u(bias._groups[key]).numpy().reshape(-1, 5, 3)
    want = {(2, 1): [0, 1, 0], (3, 2): [-1, 0, 0], (4, 3): [0, -1, 0]}
    for (atom, k), vec in want.items():
        assert np.allclose(u[k, atom], vec, atol=1e-9)
    with pytest.raises(ValueError):
        bias.register(_slab(n=7))                         # the operations do not fit another structure


def test_rotating_the_structure_rotates_the_push():
    bias, key, R, d0, point = _setup()
    delta, _ = bias.turn(key, point, move=1.0)
    q, _ = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))
    centre = np.array([6.0, 6.0, 6.0])
    rot = lambda x: (x - centre) @ q.T + centre                         # noqa: E731
    at = _slab()
    at.set_cell(np.asarray(at.cell) @ q.T)
    at.set_positions(rot(at.positions))
    b2 = TrajBias(width=20, strength=10, max_push=100.0)
    k2 = b2.register(at)
    b2.deposit(k2, [rot(R + d0)])
    delta2, _ = b2.turn(k2, torch.as_tensor(rot(point.numpy()), dtype=torch.float32), move=1.0)
    assert np.allclose(delta2.numpy(), delta.numpy() @ q.T, atol=1e-5)


def test_save_and_load(tmp_path):
    bias, key, _, _, point = _setup(tempering=0.5, deposit="endpoint")
    bias.save(tmp_path / "hills.npz")
    back = TrajBias.load(tmp_path / "hills.npz")
    assert back.config() == bias.config() and back.hills(key) == bias.hills(key)
    a, b = bias.turn(key, point, 1.0)[0], back.turn(key, point, 1.0)[0]
    assert torch.allclose(a, b)


def test_settings_are_checked():
    with pytest.raises(ValueError):
        TrajBias.from_config({"widht": 10})
    with pytest.raises(ValueError):
        TrajBias(on="velocity")
    with pytest.raises(ValueError):
        TrajBias(width=0)
    assert TrajBias.from_config({"width": 5}).config()["width"] == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_hills_match_cpu():
    at = _slab()
    pts = [at.positions + _direction(at, s) for s in range(5)]
    point = torch.as_tensor(at.positions + _rotate_towards(_direction(at, 1), _direction(at, 9), 10.0),
                            dtype=torch.float32)
    out = []
    for dev in ("cpu", "cuda"):
        bias = TrajBias(device=dev, max_push=100.0)
        key = bias.register(at)
        heights = bias.deposit(key, pts)
        delta, st = bias.turn(key, point, 1.0)
        out.append((heights, delta, st["turn"]))
    assert np.allclose(out[0][0], out[1][0]) and torch.allclose(out[0][1], out[1][1], atol=1e-5)
    assert out[1][1].device.type == "cpu"                 # the push comes back next to the CPU positions


# ---------------------------------------------------------------- the step
def test_prediction_step_heads_for_the_turned_endpoint():
    bias, key, R, d0, point = _setup()
    x = torch.as_tensor(R, dtype=torch.float32) + 0.2
    t = 0.25
    v = (point - x) / (1 - t)                             # the model predicts `point`
    stats = bias.new_stats(key)
    v_new, turned = bias.step(key, x, v, t, 4, stats)
    assert torch.allclose(x + (1 - t) * v_new, turned, atol=1e-5)
    assert stats["traj_bias_steps"] == 1 and stats["traj_bias_turn"] > 0 and stats["traj_bias_nearest_start"] < 15


def test_state_step_moves_the_state():
    bias, key, R, d0, point = _setup(on="state", max_push=0.3)
    v = torch.zeros_like(point) + 0.1
    v[0] = 0.0
    stats = bias.new_stats(key)
    v_new, turned = bias.step(key, point, v, 0.5, 4, stats)
    assert torch.allclose(point + v_new / 4, turned + v / 4, atol=1e-5)    # turned, then stepped
    assert stats["traj_bias_capped"] == 1                                   # 0.3 of a small step: the cap binds
    assert np.isclose(float((turned - point).norm()), 0.3 * float(v.norm()) / 4, rtol=1e-4)


# ---------------------------------------------------------------- propose(traj_bias=...)
pytest.importorskip("fairchem.core")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pretrained import TINY, _cell                  # noqa: E402

from saddleflow.pretrained import SaddleFlow             # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = SaddleFlow(TINY).to("cpu").eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.01)
    return m


STRONG = {"width": 90, "strength": 30, "max_push": 1.0}     # wide enough that the tiny model's draws are pushed


def test_one_batch_is_plain_sampling(model):
    """Draws of one batch see no hills: identical to sampling without the bias."""
    at = _cell()
    plain = model.propose(at, n=4, seed=0, batch_size=4)
    biased = model.propose(at, n=4, seed=0, batch_size=4, traj_bias=STRONG)
    for a, b in zip(plain, biased):
        assert np.array_equal(a.positions, b.positions)
        assert b.info["traj_bias_hills"] == 0 and b.info["traj_bias_steps"] == 0


def test_later_batches_are_turned_away(model):
    at = _cell()
    plain = model.propose(at, n=4, seed=0, batch_size=1)
    biased = model.propose(at, n=4, seed=0, batch_size=1, traj_bias=STRONG)
    assert np.array_equal(plain[0].positions, biased[0].positions)       # the first draw has no hills to avoid
    assert all(b.info["traj_bias_hills"] > 0 for b in biased[1:])
    assert any(b.info["traj_bias_steps"] > 0 for b in biased[1:])
    assert any(not np.allclose(a.positions, b.positions) for a, b in zip(plain[1:], biased[1:]))
    for b in biased:
        assert np.allclose(b.positions[0], at.positions[0], atol=1e-5)    # the frozen atom never moves
        assert b.info["traj_bias_max_ratio"] <= STRONG["max_push"] + 1e-4


def test_hills_persist_across_calls(model):
    at = _cell()
    bias = TrajBias(**STRONG)
    first = model.propose(at, n=2, seed=0, batch_size=2, traj_bias=bias)
    key = bias.key(at)
    n = bias.hills(key)
    assert n > 0 and first[0].info["traj_bias_hills"] == 0
    second = model.propose(at, n=2, seed=1, batch_size=2, traj_bias=bias)
    assert second[0].info["traj_bias_hills"] == n


def test_unbiased_steps_leave_draws_alone(model):
    """steps=() biases nothing (hills are still dropped): the draws equal plain sampling."""
    at = _cell(fix_first=False)
    plain = model.propose(at, n=3, seed=2, batch_size=1)
    biased = model.propose(at, n=3, seed=2, batch_size=1, traj_bias={**STRONG, "steps": ()})
    for a, b in zip(plain, biased):
        assert np.array_equal(a.positions, b.positions)
    assert biased[-1].info["traj_bias_hills"] > 0


def test_draws_give_the_same_proposals_as_the_full_run(model):
    at = _cell()
    full = model.propose(at, n=6, seed=3, batch_size=2)
    part = model.propose(at, n=6, seed=3, batch_size=2, draws=range(2, 5))
    assert part[0] is None and part[1] is None and part[5] is None
    for d in range(2, 5):
        assert np.array_equal(full[d].positions, part[d].positions)


def test_pieces_continued_from_saved_hills_equal_one_run(model, tmp_path):
    """A biased run split at a batch boundary, the second piece continuing from the first's saved hills."""
    at = _cell()
    full = model.propose(at, n=6, seed=1, batch_size=2, traj_bias=TrajBias(**STRONG))
    first = TrajBias(**STRONG)
    a = model.propose(at, n=6, seed=1, batch_size=2, traj_bias=first, draws=range(0, 2))
    first.save(tmp_path / "hills.npz")
    b = model.propose(at, n=6, seed=1, batch_size=2, traj_bias=TrajBias.load(tmp_path / "hills.npz"),
                      draws=range(2, 6))
    pieces = a[:2] + b[2:]
    assert any(p.info["traj_bias_steps"] > 0 for p in pieces[2:])        # the second piece was pushed
    for f, p in zip(full, pieces):
        assert np.allclose(f.positions, p.positions, atol=1e-6)
        assert f.info["traj_bias_hills"] == p.info["traj_bias_hills"]
