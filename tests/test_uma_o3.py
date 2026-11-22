"""The parity-aware UMA copy (saddleflow.models.uma_o3) on a tiny random model.

With pseudo_channels = 0 the copy must be fairchem 2.21.0's UMA. With pseudo channels the backbone, SaddleFlow's
time-FiLM and the velocity head must be rotation-, inversion- and mirror-equivariant, with ordinary features
transforming with (-1)^l under inversion and pseudo features with -(-1)^l, and every pseudo weight must train.
"""

import numpy as np
import pytest
import torch

pytest.importorskip("fairchem.core")

from ase import Atoms  # noqa: E402
from fairchem.core.datasets.collaters.simple_collater import data_list_collater  # noqa: E402
from fairchem.core.models.uma.escn_moe import eSCNMDMoeBackbone as FairchemMoeBackbone  # noqa: E402
from fairchem.core.models.uma.nn.mole import MOLE  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from saddleflow.flow.matching import build_atomic_data  # noqa: E402
from saddleflow.models.time_filmed_backbone import TimeFiLMBackbone  # noqa: E402
from saddleflow.models.uma_o3.escn_moe import eSCNMDMoeBackbone  # noqa: E402
from saddleflow.models.uma_o3.nn.so2_layers import SO2_m_Conv  # noqa: E402
from saddleflow.models.velocity_head import VelocityHead  # noqa: E402

BACKBONE = {
    "max_num_elements": 100, "sphere_channels": 16, "lmax": 2, "mmax": 2, "num_layers": 2,
    "hidden_channels": 16, "edge_channels": 16, "num_experts": 2, "cutoff": 6.0, "max_neighbors": 300,
    "distance_function": "gaussian", "num_distance_basis": 16, "norm_type": "rms_norm_sh",
    "act_type": "gate", "ff_type": "spectral", "dataset_list": ["oc20", "omat"],
    "regress_forces": False, "direct_forces": False, "chg_spin_emb_type": "rand_emb", "cs_emb_grad": True,
    "use_composition_embedding": True, "moe_layer_type": "pytorch",
    "always_use_pbc": False, "otf_graph": True, "radius_pbc_version": 2, "use_quaternion_wigner": True,
}
PSEUDO = 16
ROT = Rotation.random(random_state=1).as_matrix()
MIRROR = np.diag([1.0, 1.0, -1.0])        # maps the cubic test cell onto itself
INVERSION = -np.eye(3)


def _cell():
    return Atoms("Cu3Ag", positions=[[1, 1, 1], [3.5, 1.2, 1.1], [1.1, 3.4, 1.3], [2.4, 2.3, 3.0]],
                 cell=[7.0, 7.0, 7.0], pbc=True)


def _transform(atoms, R):
    """atoms with positions R r; the cubic cell is kept when R maps it onto itself, else rotated."""
    out = atoms.copy()
    out.set_positions(atoms.positions @ R.T)
    if not np.allclose(np.abs(R), np.round(np.abs(R))):
        out.set_cell(atoms.cell.array @ R.T)
    return out


def _batch(atoms, task="omat"):
    x = torch.as_tensor(atoms.positions, dtype=torch.float32)
    data = build_atomic_data(x, torch.as_tensor(atoms.numbers), torch.as_tensor(atoms.cell.array, dtype=torch.float32),
                             task, 0, 0, torch.zeros(len(atoms), dtype=torch.bool))
    return data_list_collater([data], otf_graph=True)


def _randomise_zero_params(m):
    """FiLM output layers start at zero; give them values so that time (and the pseudo time scale) matter."""
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.01)


def _parity_sign(lmax):
    return torch.cat([torch.full((2 * l + 1,), (-1.0) ** l) for l in range(lmax + 1)])[None, :, None]


class Model(torch.nn.Module):
    def __init__(self, pseudo_channels, activation_checkpointing=True, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        raw = eSCNMDMoeBackbone(**BACKBONE, activation_checkpointing=activation_checkpointing,
                                pseudo_channels=pseudo_channels)
        self.backbone = TimeFiLMBackbone(raw, inject_block_indices=[0, 1], inject_force=False)
        self.head = VelocityHead(sphere_channels=raw.sphere_channels, input_lmax=raw.lmax, depth=3)
        _randomise_zero_params(self)
        self.eval()

    @property
    def raw(self):
        return self.backbone.backbone

    def forward(self, atoms, t=0.3):
        batch = _batch(atoms)
        tt = torch.full((1,), t)
        emb = self.backbone(batch, tt, batch.batch)
        return emb, self.head(emb["node_embedding"], tt, batch.batch)


@pytest.fixture(scope="module", params=[True, False], ids=["checkpointing", "no-checkpointing"])
def model(request):
    return Model(PSEUDO, activation_checkpointing=request.param)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


# ---------------------------------------------------------------- pseudo_channels = 0 is fairchem's UMA
def test_switched_off_copy_is_fairchem():
    cfg = {**BACKBONE, "activation_checkpointing": True}
    torch.manual_seed(0)
    stock = FairchemMoeBackbone(**cfg).eval()
    copy_ = eSCNMDMoeBackbone(**cfg).eval()
    assert copy_.state_dict().keys() == stock.state_dict().keys()
    copy_.load_state_dict(stock.state_dict(), strict=True)
    at = _cell()
    with torch.no_grad():
        a = stock(_batch(at))["node_embedding"]
        a2 = stock(_batch(at))["node_embedding"]
        b = copy_(_batch(at))["node_embedding"]
    # not bitwise: two calls of the same model already differ at float32 rounding level on CPU
    noise = (a2 - a).abs().max().item()
    assert (b - a).abs().max().item() <= max(10 * noise, 1e-6), ((b - a).abs().max().item(), noise)


# ---------------------------------------------------------------- equivariance
def test_pseudo_features_are_used(model):
    at = _cell()
    with torch.no_grad():
        emb, _ = model(at)
    p, o = emb["node_embedding_pseudo"], emb["node_embedding"]
    assert p.shape == (len(at), 9, PSEUDO) and o.shape == (len(at), 9, 16)
    assert p.norm() > 1e-2 * o.norm()


def test_rotation(model):
    at = _cell()
    with torch.no_grad():
        emb, v = model(at)
        emb_r, v_r = model(_transform(at, ROT))
    R = torch.as_tensor(ROT, dtype=torch.float32)
    assert rel(v_r, v @ R.T) < 1e-4
    for key in ("node_embedding", "node_embedding_pseudo"):      # l = 0 of both kinds is rotation-invariant
        assert rel(emb_r[key][:, 0], emb[key][:, 0]) < 1e-4


def test_inversion(model):
    at = _cell()
    with torch.no_grad():
        emb, v = model(at)
        emb_i, v_i = model(_transform(at, INVERSION))
    sign = _parity_sign(model.raw.lmax)
    assert rel(v_i, -v) < 1e-4
    assert rel(emb_i["node_embedding"], sign * emb["node_embedding"]) < 1e-4
    assert rel(emb_i["node_embedding_pseudo"], -sign * emb["node_embedding_pseudo"]) < 1e-4


def test_mirror(model):
    at = _cell()
    with torch.no_grad():
        _, v = model(at)
        _, v_m = model(_transform(at, MIRROR))
    M = torch.as_tensor(MIRROR, dtype=torch.float32)
    assert rel(v_m, v @ M.T) < 1e-4


def test_stock_model_breaks_inversion():
    """The control: the same tests fail on the switched-off model, so they can fail."""
    m = Model(0)
    at = _cell()
    with torch.no_grad():
        _, v = m(at)
        _, v_r = m(_transform(at, ROT))
        _, v_i = m(_transform(at, INVERSION))
    assert rel(v_r, v @ torch.as_tensor(ROT, dtype=torch.float32).T) < 1e-4
    assert rel(v_i, -v) > 1e-2


# ---------------------------------------------------------------- structure
PSEUDO_BLOCKS = ("W2_po", "W2_op", "neg_W1_pp")     # the pseudo blocks of a merged m > 0 `fc` (SO2_m_Conv.blocks)


def _pseudo_params(m):
    """Pseudo parameters by name, and the pseudo blocks of every merged m > 0 `fc` as "<name>[<block>]"."""
    out = {n: p for n, p in m.named_parameters()
           if any(k in n for k in ("fc_m0_p.", "weight_p", "affine_weight_p"))}
    for name, mod in m.named_modules():
        if isinstance(mod, SO2_m_Conv) and mod.pseudo_channels > 0:
            for kind in PSEUDO_BLOCKS:
                out[f"{name}.fc[{kind}]"] = (mod, kind)
    return out


def _grad(entry):
    if isinstance(entry, tuple):
        mod, kind = entry
        w = mod.fc.weights if hasattr(mod.fc, "weights") else mod.fc.weight
        return None if w.grad is None else mod.blocks(w.grad)[kind]
    return entry.grad


def test_pseudo_layers_are_experts_and_have_no_bias():
    m = Model(PSEUDO)
    for block in m.raw.blocks:
        for conv in (block.edge_wise.so2_conv_1, block.edge_wise.so2_conv_2):
            assert isinstance(conv.fc_m0, MOLE) and isinstance(conv.fc_m0_p, MOLE)
            for c in conv.so2_m_conv:            # one merged layer per order, [ordinary | pseudo] in and out
                assert isinstance(c.fc, MOLE) and not hasattr(c, "fc_p")
                L = c.num_coefficients
                assert c.fc.weights.shape[1:] == (L * (c.m_output_channels + c.m_output_pseudo_channels),
                                                  L * (c.sphere_channels + c.pseudo_channels))
    assert not [n for n, p in m.named_parameters() if "fc_m0_p." in n and n.endswith("bias")]


def test_merged_layer_is_the_four_maps():
    """The merged m > 0 layer computes o_out = W1_oo o + i W2_po p and p_out = W1_pp p + i W2_op o, with
    (W1 + i W2)(a + i b) = (W1 a - W2 b) + i (W1 b + W2 a), written out by hand from its blocks."""
    torch.manual_seed(0)
    c, cp, h, hp, L = 5, 3, 4, 2, 3
    conv = SO2_m_Conv(1, c, h, L, 2, pseudo_channels=cp, m_output_pseudo_channels=hp)
    x = torch.randn(7, 2, L, c + cp)
    y = conv.forward_parity(x).view(7, 2, L, h + hp)
    b = {k: v.reshape(L * v.shape[1], L * v.shape[3]) for k, v in conv.blocks(conv.fc.weight).items()}
    o, p = x[..., :c].reshape(7, 2, -1), x[..., c:].reshape(7, 2, -1)
    w1_oo, w2_po, w2_op, w1_pp = b["W1_oo"], b["W2_po"], b["W2_op"], -b["neg_W1_pp"]
    o_r = o[:, 0] @ w1_oo.T - p[:, 1] @ w2_po.T
    o_i = o[:, 1] @ w1_oo.T + p[:, 0] @ w2_po.T
    p_r = p[:, 0] @ w1_pp.T - o[:, 1] @ w2_op.T
    p_i = p[:, 1] @ w1_pp.T + o[:, 0] @ w2_op.T
    want = torch.cat((torch.stack((o_r, o_i), 1).view(7, 2, L, h), torch.stack((p_r, p_i), 1).view(7, 2, L, hp)), -1)
    assert rel(y, want) < 1e-6


def test_merged_experts_match():
    """merge_MOLE_model (inference on one composition) folds the pseudo experts too."""
    m = Model(PSEUDO)
    at = _cell()
    batch = _batch(at)
    with torch.no_grad():
        ref = m.raw(batch)
        merged = m.raw.merge_MOLE_model(_batch(at)).eval()
        out = merged(_batch(at))
    for key in ("node_embedding", "node_embedding_pseudo"):
        assert rel(out[key], ref[key]) < 1e-5


def test_gradients_reach_pseudo_params():
    """One backward of a loss on the velocity and the final pseudo features. The only pseudo parameters without a
    gradient are those that only see zeros. The pseudo input of block 0 is always zero (no embedding writes pseudo
    channels), which silences block 0's first norm scale, its conv1 pseudo readers and the pseudo time scale of the
    FiLM before it (conv1's readers are its fc_m0_p and the W2_po and W1_pp blocks of its
    merged m > 0 layers; its W2_op reads ordinary channels and trains). The quarter-turn W2 exists only for m > 0, so block 0's hidden pseudo m = 0 parts are zero too,
    which silences block 0's conv2 fc_m0_p."""
    m = Model(PSEUDO).train()
    m.raw.eval()                                       # UMA's dropouts stay off, as in FlowMatchingLoss
    emb, v = m(_cell())
    g = torch.Generator().manual_seed(1)
    loss = (v * torch.randn(v.shape, generator=g)).sum() \
        + (emb["node_embedding_pseudo"] * torch.randn(emb["node_embedding_pseudo"].shape, generator=g)).sum()
    loss.backward()
    dead = {n for n, e in _pseudo_params(m).items() if (g := _grad(e)) is None or g.abs().sum() == 0}
    conv1 = "backbone.backbone.blocks.0.edge_wise.so2_conv_1."
    assert dead == {n for n in _pseudo_params(m)
                    if n.startswith(("backbone.backbone.blocks.0.norm_1.", f"{conv1}fc_m0_p.",
                                     "backbone.backbone.blocks.0.edge_wise.so2_conv_2.fc_m0_p."))
                    or (n.startswith(conv1) and n.endswith(("[W2_po]", "[neg_W1_pp]")))}
    film0 = m.backbone.films[0].mlp[-1]
    assert film0.weight.grad[32:].abs().sum() == 0 and film0.weight.grad[:32].abs().sum() > 0
    assert m.backbone.films[1].mlp[-1].weight.grad[32:].abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the parity copies are compiled only on CUDA")
def test_fused_parity_copies_match_eager(monkeypatch):
    """The compiled copies around the parity matmuls (fused_on_cuda) give the eager outputs and gradients."""
    m = Model(PSEUDO).cuda().train()
    m.raw.eval()
    batch = _batch(_cell()).to("cuda")
    tt = torch.full((1,), 0.3, device="cuda")

    def run():
        m.zero_grad(set_to_none=True)
        emb = m.backbone(batch, tt, batch.batch)
        v = m.head(emb["node_embedding"], tt, batch.batch)
        p = emb["node_embedding_pseudo"]
        (v.square().sum() + p.square().sum()).backward()
        return v.detach(), p.detach(), {n: q.grad.clone() for n, q in m.named_parameters() if q.grad is not None}

    monkeypatch.setenv("SADDLEFLOW_FUSE_PARITY", "0")
    v_ref, p_ref, g_ref = run()
    monkeypatch.setenv("SADDLEFLOW_FUSE_PARITY", "1")
    v, p, g = run()
    assert rel(v, v_ref) < 1e-5 and rel(p, p_ref) < 1e-5
    assert g.keys() == g_ref.keys()
    worst = max((rel(g[n], g_ref[n]), n) for n in g if g_ref[n].norm() > 0)
    assert worst[0] < 1e-4, worst
