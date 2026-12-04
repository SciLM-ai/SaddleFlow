"""Mirror symmetry of SaddleFlow's mirror-equivariant models, on a tiny random model.

Every variant must be rotation-, inversion- and mirror-equivariant: the velocity transforms as a vector, ordinary
features with (-1)^l under inversion and pseudo features with -(-1)^l. The stock model, which these replace, breaks
inversion (the control, so the tests can fail). And the symmetrised uma_o3 start must compute the mirror-averaged stock
model, from a full release or from a bare pretrained backbone.
"""

import numpy as np
import pytest
import torch

pytest.importorskip("fairchem.core")

from ase import Atoms  # noqa: E402
from fairchem.core.datasets.collaters.simple_collater import data_list_collater  # noqa: E402
from fairchem.core.models.uma.nn.so2_layers import SO2_m_Conv  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from test_pretrained import TINY  # noqa: E402

from saddleflow.data.transforms import transform_structure  # noqa: E402
from saddleflow.flow.matching import build_atomic_data  # noqa: E402
from saddleflow.models.uma_o3.from_stock import _rows, _weight, load_stock_state  # noqa: E402
from saddleflow.pretrained import SaddleFlow  # noqa: E402
from saddleflow.utils.parity import enforce_parity_even, parity_sign  # noqa: E402

ROT = Rotation.random(random_state=1).as_matrix()
MIRROR = np.diag([1.0, 1.0, -1.0])
INVERSION = -np.eye(3)
SWITCHES = {"pseudo_gate": "parity", "pseudo_scalar_act": "pair", "pseudo_norm": "pair"}
ODD_LOGITS = ("fc_m0_p_gate", "scalar_mlp_p", "gate_proj_odd")       # zero at init; random here, so they are tested


def o3(cp, top=None, **backbone):
    """TINY with a uma_o3 backbone of cp pseudo channels."""
    return {**TINY, "backbone": {**TINY["backbone"], "pseudo_channels": cp, **backbone}, **(top or {})}


VARIANTS = {
    "w2_zero": TINY,                                         # saddleflow.utils.parity, applied below
    "conv_layer_separation": {**TINY, "conv_layer_separation": True},
    "uma_o3": o3(8),
    "uma_o3_pseudo_experts": o3(8, pseudo_num_experts=3),
    "uma_o3_all_switches": o3(8, {"pseudo_film_l0": "none", "head_pseudo": True}, **SWITCHES),
    "uma_o3_parity_gate_only": o3(8, {"head_pseudo": True}, pseudo_gate="parity"),
    "uma_o3_all_switches_flag": o3(8, {"pseudo_film_l0": "none", "head_pseudo": True, "flag": True}, **SWITCHES),
}
FLAG = torch.tensor([1.0, 0.0, 1.0, 0.0])          # the per-atom flag input (FM2's recipe), on _cell's four atoms


def build(config, seed=0, randomise=True):
    """SaddleFlow(config); the zero-initialised layers (FiLM, odd gate logits) get random values so that they act."""
    torch.manual_seed(seed)
    m = SaddleFlow(config).eval()
    if randomise:
        with torch.no_grad():
            for n, p in m.named_parameters():
                if p.abs().sum() == 0:
                    p.normal_(0, 0.5 if any(f".{k}." in n for k in ODD_LOGITS) else 0.01)
    return m


def _cell():
    return Atoms("Cu3Ag", positions=[[1, 1, 1], [3.5, 1.2, 1.1], [1.1, 3.4, 1.3], [2.4, 2.3, 3.0]],
                 cell=[7.0, 7.0, 7.0], pbc=True)


def _cell8():
    """Eight atoms at random positions: no symmetry, so a chiral stock model's odd part is large."""
    pos = np.random.default_rng(0).uniform(0, 7, (8, 3))
    return Atoms("Cu5Ag3", positions=pos, cell=[7.0, 7.0, 7.0], pbc=True)


def run(model, atoms, t=0.3):
    """(ordinary features, pseudo features or None, velocity) from one network call."""
    rec = model._record(atoms, None)
    x = torch.as_tensor(atoms.positions, dtype=torch.float32)
    batch = data_list_collater([build_atomic_data(x, rec["Z"], rec["cell"], rec["task_name"], rec["charge"],
                                                  rec["spin"], rec["fixed"])], otf_graph=True)
    tt = torch.full((1,), t)
    flag = FLAG[: len(atoms)] if model.backbone.inject_flag else None
    with torch.no_grad():
        emb = model.backbone(batch, tt, batch.batch, flag=flag)
        p = emb.get("node_embedding_pseudo")
        return emb["node_embedding"], p, model.velocity_head(emb["node_embedding"], tt, batch.batch, x_pseudo=p)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def errors(model):
    """Relative errors: velocity under a rotation, inversion and a mirror, and the features' inversion parity
    (relative to the whole [ordinary | pseudo] embedding: the paired forms compute odd quantities as half-differences
    of O(1) numbers, so their float32 error is that of the ordinary features)."""
    at = _cell()
    h, p, v = run(model, at)
    _, _, v_r = run(model, transform_structure(at, ROT))
    h_i, p_i, v_i = run(model, transform_structure(at, INVERSION))
    _, _, v_m = run(model, transform_structure(at, MIRROR))
    sign = parity_sign(model.backbone.backbone.lmax)[None, :, None]
    if p is None:
        feat = rel(h_i, sign * h)
    else:
        assert p.norm() > 1e-3 * h.norm()            # pseudo features present, so the parity check sees them
        feat = (torch.cat((h_i - sign * h, p_i + sign * p), -1).norm() / torch.cat((h, p), -1).norm()).item()
    as_t = lambda R: torch.as_tensor(R, dtype=torch.float32)  # noqa: E731
    return {"rotation": rel(v_r, v @ as_t(ROT).T), "inversion": rel(v_i, -v), "mirror": rel(v_m, v @ as_t(MIRROR).T),
            "feature_parity": feat}


def test_stock_model_breaks_inversion():
    err = errors(build(TINY))
    assert err["rotation"] < 1e-4 and err["inversion"] > 1e-2 and err["feature_parity"] > 1e-2


@pytest.mark.parametrize("checkpointing", [True, False], ids=["checkpointing", "no-checkpointing"])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_mirror_equivariant(variant, checkpointing):
    m = build(VARIANTS[variant])
    if variant == "w2_zero":
        enforce_parity_even(m.backbone)
    if not checkpointing:
        for block in m.backbone.backbone.blocks:
            block.edge_wise.activation_checkpoint_chunk_size = None
    odd = [p for n, p in m.named_parameters() if any(f".{k}." in n for k in ODD_LOGITS)]
    assert all(p.abs().min() > 0 for p in odd)               # the odd gate logits act, so they are tested
    err = errors(m)
    assert all(e < 1e-4 for e in err.values()), err


# ---------------------------------------------------------------- the symmetrised start is the mirror average
def chiral_stock(randomise):
    """A stock model with a strong chiral part (W2, the only mirror-breaking weights, x6), so that its odd part is
    large. randomise=False leaves the FiLM at zero, as a bare pretrained backbone (base UMA-M) starts."""
    m = build(TINY, randomise=randomise)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, SO2_m_Conv):
                _rows(_weight(mod.fc), mod.out_channels_half, mod.out_channels_half).mul_(6.0)
    return m


@pytest.mark.parametrize("backbone_only", [False, True], ids=["from-release", "from-bare-backbone"])
def test_symmetrised_start_is_the_mirror_average(backbone_only):
    """e = (h(x) + D(I) h(I x)) / 2 and o = (h(x) - D(I) h(I x)) / 2 of the stock backbone h, in one pass. From a
    release the whole model is tied, so the velocity is also (v(x) - v(I x)) / 2; from a bare backbone the FiLM and
    head stay as built."""
    stock = chiral_stock(randomise=not backbone_only)
    at = _cell8()
    h, _, v = run(stock, at)
    h_i, _, v_i = run(stock, transform_structure(at, INVERSION))
    sign = parity_sign(stock.backbone.backbone.lmax)[None, :, None]
    e, o = 0.5 * (h + sign * h_i), 0.5 * (h - sign * h_i)
    assert o.norm() > 1e-1 * e.norm()                          # the odd part is not negligible, so this can fail

    c, hc = TINY["backbone"]["sphere_channels"], TINY["backbone"]["hidden_channels"]
    model = build(o3(c, {"pseudo_film_l0": "none", "head_pseudo": True}, pseudo_hidden_channels=hc, **SWITCHES),
                  seed=1, randomise=False)
    state = stock.state_dict()
    if backbone_only:
        state = {k: x for k, x in state.items() if k.startswith("backbone.backbone.")}
    load_stock_state(model, state, pseudo_start="symmetrised", backbone_only=backbone_only)
    h_s, p_s, v_s = run(model, at)
    assert rel(h_s, e) < 1e-5 and rel(p_s, o) < 1e-4
    if not backbone_only:
        assert rel(v_s, 0.5 * (v - v_i)) < 1e-5 and rel(v, 0.5 * (v - v_i)) > 1e-2
