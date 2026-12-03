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
from saddleflow.models.uma_o3.nn.pseudo_experts import ParityMOLE  # noqa: E402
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
    def __init__(self, pseudo_channels, activation_checkpointing=True, seed=0, pseudo_num_experts=None):
        super().__init__()
        torch.manual_seed(seed)
        raw = eSCNMDMoeBackbone(**BACKBONE, activation_checkpointing=activation_checkpointing,
                                pseudo_channels=pseudo_channels, pseudo_num_experts=pseudo_num_experts)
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


# ---------------------------------------------------------------- pseudo experts (pseudo_num_experts)
# The test backbone has num_experts = 2; 0, 1 and 3 pseudo experts cover a shared weight, fewer and more experts.
PSEUDO_EXPERTS = [0, 1, 3]


def _parity_moles(m):
    return [mod for mod in m.modules() if isinstance(mod, ParityMOLE)]


@pytest.mark.parametrize("k", PSEUDO_EXPERTS)
def test_pseudo_experts_layers(k):
    raw = Model(PSEUDO, pseudo_num_experts=k).raw
    assert (raw.routing_mlp_pseudo is None) == (k == 0)
    if k:
        assert raw.routing_mlp_pseudo[-2].out_features == k
    for block in raw.blocks:
        for conv in (block.edge_wise.so2_conv_1, block.edge_wise.so2_conv_2):
            assert isinstance(conv.fc_m0, MOLE) and conv.fc_m0.weights.shape[0] == BACKBONE["num_experts"]
            if k:
                assert isinstance(conv.fc_m0_p, MOLE) and conv.fc_m0_p.weights.shape[0] == k
                assert conv.fc_m0_p.global_mole_tensors is raw.global_mole_tensors_pseudo
            else:
                assert type(conv.fc_m0_p) is torch.nn.Linear and conv.fc_m0_p.bias is None
            for c in conv.so2_m_conv:
                b = c.fc.blocks()
                L, cc, cp, h, hp = c.num_coefficients, c.sphere_channels, c.pseudo_channels, \
                    c.m_output_channels, c.m_output_pseudo_channels
                lead = (k,) if k else ()
                assert b["W1_oo"].shape == (BACKBONE["num_experts"], L, h, L, cc)
                assert b["W2_po"].shape == (*lead, L, h, L, cp) and b["W2_op"].shape == (*lead, L, hp, L, cc)
                assert b["neg_W1_pp"].shape == (*lead, L, hp, L, cp)


def test_pseudo_experts_set_the_pseudo_parameter_count():
    """The pseudo blocks have k experts' worth of parameters (one for k = 0) and W1_oo the backbone's."""
    per_expert = sum(getattr(f, kind).numel() for f in _parity_moles(Model(PSEUDO, pseudo_num_experts=0))
                     for kind in PSEUDO_BLOCKS)
    for k in (1, 3):
        fcs = _parity_moles(Model(PSEUDO, pseudo_num_experts=k))
        assert sum(getattr(f, kind).numel() for f in fcs for kind in PSEUDO_BLOCKS) == k * per_expert


def test_pseudo_experts_off_without_pseudo_channels():
    with pytest.raises(ValueError, match="pseudo channels"):
        Model(0, pseudo_num_experts=2)


@torch.no_grad()
def test_pseudo_experts_assemble_the_merged_layer():
    """With as many pseudo experts as ordinary ones, the same weights and a copy of the router, the model with pseudo
    experts is the default model: the blocks are assembled into the merged layout in the right places."""
    ref = Model(PSEUDO)
    m = Model(PSEUDO, pseudo_num_experts=BACKBONE["num_experts"], seed=1)
    state = ref.state_dict()
    m.load_state_dict({k: v for k, v in state.items() if k in m.state_dict()
                       and m.state_dict()[k].shape == v.shape}, strict=False)
    m.raw.routing_mlp_pseudo.load_state_dict(ref.raw.routing_mlp.state_dict())
    old = dict(ref.named_modules())
    for name, mod in m.named_modules():
        if isinstance(mod, SO2_m_Conv) and isinstance(mod.fc, ParityMOLE):
            for kind, block in old[name].blocks(old[name].fc.weights).items():
                getattr(mod.fc, kind).copy_(block)
    at = _cell()
    emb_ref, v_ref = ref(at)
    emb, v = m(at)
    assert rel(v, v_ref) < 1e-5 and rel(emb["node_embedding_pseudo"], emb_ref["node_embedding_pseudo"]) < 1e-5


@pytest.fixture(scope="module", params=[(k, ac) for k in (0, 3) for ac in (True, False)],
                ids=[f"{k}-experts-{'checkpointing' if ac else 'no-checkpointing'}" for k in (0, 3) for ac in (True, False)])
def expert_model(request):
    k, ac = request.param
    return Model(PSEUDO, activation_checkpointing=ac, pseudo_num_experts=k)


def test_pseudo_experts_are_equivariant(expert_model):
    # pseudo features present (smaller than in test_pseudo_features_are_used at init: the softmax mixes 3 random
    # experts, which averages them down), so that the inversion test below checks them
    with torch.no_grad():
        emb, _ = expert_model(_cell())
    assert emb["node_embedding_pseudo"].norm() > 1e-3 * emb["node_embedding"].norm()
    test_rotation(expert_model)
    test_inversion(expert_model)
    test_mirror(expert_model)


@pytest.mark.parametrize("k", [0, 3])
def test_pseudo_experts_merge(k):
    """merge_MOLE_model folds the ordinary and the pseudo experts, each with its own router."""
    m = Model(PSEUDO, pseudo_num_experts=k)
    at = _cell()
    with torch.no_grad():
        ref = m.raw(_batch(at))
        merged = m.raw.merge_MOLE_model(_batch(at)).eval()
        out = merged(_batch(at))
    assert not [mod for mod in merged.modules() if isinstance(mod, (MOLE, ParityMOLE))]
    for key in ("node_embedding", "node_embedding_pseudo"):
        assert rel(out[key], ref[key]) < 1e-5


def test_pseudo_experts_train():
    """One backward: the pseudo router and the pseudo blocks of every merged layer past block 0's readers get a
    gradient, and so does W1_oo."""
    m = Model(PSEUDO, pseudo_num_experts=3).train()
    m.raw.eval()
    emb, v = m(_cell())
    g = torch.Generator().manual_seed(1)
    loss = (v * torch.randn(v.shape, generator=g)).sum() \
        + (emb["node_embedding_pseudo"] * torch.randn(emb["node_embedding_pseudo"].shape, generator=g)).sum()
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.raw.routing_mlp_pseudo.parameters())
    for name, mod in m.named_modules():
        if isinstance(mod, ParityMOLE):
            assert mod.W1_oo.grad.abs().sum() > 0 and mod.W2_op.grad.abs().sum() > 0, name
            if "blocks.1." in name:
                assert mod.W2_po.grad.abs().sum() > 0 and mod.neg_W1_pp.grad.abs().sum() > 0, name


def test_fuse_parity_selects_functions(monkeypatch):
    """SADDLEFLOW_FUSE_PARITY: 1 all, 0 none, or a list of the compiled functions' names; unknown names fail."""
    from saddleflow.models.uma_o3.nn import so2_layers

    names = so2_layers.FUSED_NAMES
    assert names == {"gather_parity_message", "parity_conv_inputs", "parity_conv_output"}
    for value, want in (("1", names), ("0", set()), ("parity_conv_output", {"parity_conv_output"}),
                        (" gather_parity_message , parity_conv_inputs", {"gather_parity_message", "parity_conv_inputs"})):
        monkeypatch.setenv("SADDLEFLOW_FUSE_PARITY", value)
        assert {n for n in names if so2_layers._fuse_selected(n)} == want, value
    monkeypatch.setenv("SADDLEFLOW_FUSE_PARITY", "conv_output")
    with pytest.raises(ValueError, match="unknown"):
        so2_layers._fuse_selected("parity_conv_output")


# ---------------------------------------------------------------- the pseudoscalar gate (ParityGateActivation), no backbone
def _gate_inputs(lmax, mmax, h, hp, m_prime, n=11, seed=0):
    """Random [e | o] features (n, K, H + Hp) and logits t_e (n, lmax, H), t_p (n, lmax, Hp), t_o (n, lmax, H)."""
    from saddleflow.models.uma_o3.nn.activation import GateActivation

    g = torch.Generator().manual_seed(seed)
    k = 1 + GateActivation(lmax, mmax, h, m_prime=m_prime).expand_index.numel()
    x = torch.randn(n, k, h + hp, generator=g, dtype=torch.float64)
    t_e, t_p, t_o = (torch.randn(n, lmax, w, generator=g, dtype=torch.float64) for w in (h, hp, h))
    return x, t_e, t_p, t_o


def _gate_logits(t_e, t_p, t_o):
    """ParityGateActivation's gating_scalars: [even (lmax, H + Hp) | odd (lmax, H)]."""
    n = t_e.shape[0]
    return torch.cat((torch.cat((t_e, t_p), -1).reshape(n, -1), t_o.reshape(n, -1)), -1)


def _bond_mirror_rows(lmax, mmax):
    """Signs (K,) of ordinary rows of an edge-frame tensor (m_prime layout) under a mirror through a plane containing
    the bond: m = 0 and the first half of each order kept, the second half negated. Pseudo rows take the opposite."""
    signs = [1.0] * (lmax + 1)
    for m in range(1, mmax + 1):
        signs += [1.0] * (lmax + 1 - m) + [-1.0] * (lmax + 1 - m)
    return torch.tensor(signs, dtype=torch.float64)[None, :, None]


GATE_WIDTHS = [(6, 6), (6, 4)]          # (H, Hp): every ordinary channel paired, or two left unpaired


@pytest.mark.parametrize("scalar_act", ["odd", "pair"])
@pytest.mark.parametrize("logit_act", ["identity", "silu"])
@pytest.mark.parametrize("h,hp", GATE_WIDTHS, ids=[f"{a}-{b}" for a, b in GATE_WIDTHS])
def test_parity_gate_is_mirror_equivariant(h, hp, logit_act, scalar_act):
    """Mirrored inputs (sign_o e, sign_p o, t_e, t_p, -t_o) give mirrored outputs (sign_o e', sign_p o')."""
    from saddleflow.models.uma_o3.nn.activation import ParityGateActivation

    lmax = mmax = 2
    gate = ParityGateActivation(lmax, mmax, h, hp, m_prime=True, logit_act=logit_act, scalar_act=scalar_act)
    x, t_e, t_p, t_o = _gate_inputs(lmax, mmax, h, hp, True)
    s = _bond_mirror_rows(lmax, mmax)
    sign = torch.cat((s.expand(-1, -1, h), -s.expand(-1, -1, hp)), -1)
    out = gate(_gate_logits(t_e, t_p, t_o), x)
    out_m = gate(_gate_logits(t_e, t_p, -t_o), sign * x)
    assert rel(out_m, sign * out) < 1e-12
    # t_o matters, and so does the pseudo part of the input for the ordinary output (the point of the gate)
    assert rel(gate(_gate_logits(t_e, t_p, 0 * t_o), x), out) > 1e-3
    x_no_p = x.clone()
    x_no_p[..., h:] = 0
    assert rel(gate(_gate_logits(t_e, t_p, t_o), x_no_p)[..., :h], out[..., :h]) > 1e-3


@pytest.mark.parametrize("logit_act", ["identity", "silu"])
@pytest.mark.parametrize("m_prime", [True, False], ids=["edge", "node"])
@pytest.mark.parametrize("h,hp", GATE_WIDTHS, ids=[f"{a}-{b}" for a, b in GATE_WIDTHS])
def test_parity_gate_without_odd_logits_is_the_current_gate(h, hp, m_prime, logit_act):
    """t_o = 0, scalar_act="odd": GateActivation(pseudo_channels=Hp) on the same (phi-activated) logits."""
    import torch.nn.functional as F

    from saddleflow.models.uma_o3.nn.activation import GateActivation, ParityGateActivation

    lmax = mmax = 2
    gate = ParityGateActivation(lmax, mmax, h, hp, m_prime=m_prime, logit_act=logit_act, scalar_act="odd")
    ref = GateActivation(lmax, mmax, h, m_prime=m_prime, pseudo_channels=hp)
    x, t_e, t_p, t_o = _gate_inputs(lmax, mmax, h, hp, m_prime)
    z_even = torch.cat((t_e, t_p), -1).reshape(x.shape[0], -1)
    phi = F.silu if logit_act == "silu" else (lambda z: z)
    assert rel(gate(_gate_logits(t_e, t_p, 0 * t_o), x), ref(phi(z_even), x)) < 1e-14


@pytest.mark.parametrize("logit_act", ["identity", "silu"])
@pytest.mark.parametrize("m_prime", [True, False], ids=["edge", "node"])
def test_parity_gate_is_the_stock_gate_on_both_mirror_images(m_prime, logit_act):
    """Hp = H, t_p = t_e, scalar_act="pair": e' = (G(e+o, t_e+t_o) + G(e-o, t_e-t_o)) / 2 and o' the half-difference,
    with G the stock GateActivation (fed phi of the logits)."""
    import torch.nn.functional as F

    from saddleflow.models.uma_o3.nn.activation import GateActivation, ParityGateActivation

    lmax = mmax = 2 if m_prime else 3          # node (feed-forward) layout: mmax = lmax
    h = 6
    gate = ParityGateActivation(lmax, mmax, h, h, m_prime=m_prime, logit_act=logit_act, scalar_act="pair")
    stock = GateActivation(lmax, mmax, h, m_prime=m_prime)
    x, t_e, _, t_o = _gate_inputs(lmax, mmax, h, h, m_prime)
    n = x.shape[0]
    phi = F.silu if logit_act == "silu" else (lambda z: z)
    e, o = x[..., :h], x[..., h:]
    gu = stock(phi((t_e + t_o).reshape(n, -1)), e + o)
    gw = stock(phi((t_e - t_o).reshape(n, -1)), e - o)
    out = gate(_gate_logits(t_e, t_e, t_o), x)
    assert rel(out[..., :h], 0.5 * (gu + gw)) < 1e-14
    assert rel(out[..., h:], 0.5 * (gu - gw)) < 1e-14


def test_parity_gate_checks_its_settings():
    from saddleflow.models.uma_o3.nn.activation import ParityGateActivation

    for kwargs in (dict(pseudo_channels=0), dict(pseudo_channels=7), dict(pseudo_channels=4, logit_act="relu"),
                   dict(pseudo_channels=4, scalar_act="silu")):
        with pytest.raises(ValueError):
            ParityGateActivation(2, 2, 6, **kwargs)
