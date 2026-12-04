"""Starting a uma_o3 model (pseudo channels on) from a stock state dict (saddleflow.models.uma_o3.from_stock).

Zero start: the loaded model must be the stock model with its ordinary-to-ordinary W2 removed. Separation start: it
must be the stock model with conv-layer separation (fairchem's own classes with apply_conv_layer_separation). Either
way the per-atom pseudo channels must be exactly zero and every writer must get a gradient on the first step.
"""

import copy
import json

import pytest
import torch

pytest.importorskip("fairchem.core")

from fairchem.core.models.uma.escn_moe import eSCNMDMoeBackbone as FairchemMoeBackbone  # noqa: E402
from fairchem.core.models.uma.nn.so2_layers import SO2_m_Conv as FairchemSO2mConv  # noqa: E402
from test_uma_o3 import (BACKBONE, _batch, _cell, _parity_sign, _randomise_zero_params, _transform,  # noqa: E402
                         INVERSION, MIRROR, rel)

from saddleflow.models.conv_layer_separation import apply_conv_layer_separation  # noqa: E402
from saddleflow.models.time_filmed_backbone import TimeFiLMBackbone  # noqa: E402
from saddleflow.models.uma_o3.escn_moe import eSCNMDMoeBackbone  # noqa: E402
from saddleflow.models.uma_o3.from_stock import _fc_blocks, _rows, _weight, load_stock_state  # noqa: E402
from saddleflow.models.uma_o3.nn.so2_layers import SO2_m_Conv  # noqa: E402
from saddleflow.models.velocity_head import VelocityHead  # noqa: E402

SEP = "conv_layer_separation"


class Model(torch.nn.Module):
    """The release layout (backbone. / velocity_head.) with the flag input, as in FM2."""

    def __init__(self, pseudo_channels=0, pseudo_hidden_channels=None, seed=0, fairchem=False, pseudo_num_experts=None,
                 film_l0="scale", head_pseudo=False, **switches):
        super().__init__()
        torch.manual_seed(seed)
        if fairchem:
            raw = FairchemMoeBackbone(**BACKBONE, activation_checkpointing=False)
        else:
            raw = eSCNMDMoeBackbone(**BACKBONE, activation_checkpointing=False, pseudo_channels=pseudo_channels,
                                    pseudo_hidden_channels=pseudo_hidden_channels,
                                    pseudo_num_experts=pseudo_num_experts, **switches)
        self.backbone = TimeFiLMBackbone(raw, inject_block_indices=[0, 1], inject_flag=True, pseudo_film_l0=film_l0)
        self.velocity_head = VelocityHead(sphere_channels=raw.sphere_channels, input_lmax=raw.lmax, depth=3,
                                          head_pseudo=head_pseudo,
                                          pseudo_channels=pseudo_channels if head_pseudo else 0,
                                          pseudo_scalar_act=switches.get("pseudo_scalar_act", "odd"))
        self.eval()

    def forward(self, atoms):
        batch = _batch(atoms)
        tt = torch.full((1,), 0.3)
        flag = torch.zeros(len(atoms), dtype=torch.bool)
        flag[1] = True
        emb = self.backbone(batch, tt, batch.batch, flag=flag)
        return emb, self.velocity_head(emb["node_embedding"], tt, batch.batch,
                                       x_pseudo=emb.get("node_embedding_pseudo"))


@torch.no_grad()
def _zero_stock_w2(model):
    for mod in model.modules():
        if isinstance(mod, SO2_m_Conv):
            _rows(_weight(mod.fc), mod.out_channels_half, mod.out_channels_half).zero_()


def _separated_reference(stock):
    """The stock weights in fairchem's own model, with conv-layer separation."""
    ref = Model(fairchem=True)
    ref.load_state_dict(stock.state_dict(), strict=True)
    apply_conv_layer_separation(ref.backbone.backbone)
    return ref


@pytest.fixture(scope="module")
def stock():
    m = Model()
    _randomise_zero_params(m)              # trained-like: FiLM and flag layers away from their zero init
    return m


@torch.no_grad()
def _randomise_writers(model):
    for n, p in model.named_parameters():
        if p.abs().sum() == 0:
            p.normal_(0, 0.05)
    for mod in model.modules():           # the zeroed writer blocks inside merged layers
        if isinstance(mod, SO2_m_Conv) and mod.pseudo_channels > 0:
            for block in _fc_blocks(mod).values():
                if block.abs().sum() == 0:
                    block.normal_(0, 0.05)


# ---------------------------------------------------------------- zero start: the stock model without W2
WIDTHS = [(8, 8), (16, 16), (8, 4)]       # (16, 16): pseudo widths equal the ordinary ones


@pytest.mark.parametrize("cp,hp", WIDTHS, ids=[f"{a}-{b}" for a, b in WIDTHS])
def test_loaded_model_is_stock_without_w2(stock, cp, hp):
    ref = copy.deepcopy(stock)
    _zero_stock_w2(ref)
    model = Model(cp, hp, seed=1)
    load_stock_state(model, stock.state_dict())
    at = _cell()
    with torch.no_grad():
        emb_ref, v_ref = ref(at)
        emb, v = model(at)
        _, v_stock = stock(at)
    assert rel(v, v_ref) < 1e-4 and rel(emb["node_embedding"], emb_ref["node_embedding"]) < 1e-4
    assert emb["node_embedding_pseudo"].abs().max().item() == 0
    assert rel(v_stock, v_ref) > 1e-3              # W2 matters, so the comparison above can fail


@pytest.mark.parametrize("k", [0, 3])
def test_pseudo_experts_zero_start_is_stock_without_w2(stock, k):
    """With pseudo experts of their own, the zero start still loads W1 into W1_oo (the stock experts) and zeroes the
    writers, so the start is the stock model without W2."""
    ref = copy.deepcopy(stock)
    _zero_stock_w2(ref)
    model = Model(8, 8, seed=1, pseudo_num_experts=k)
    report = load_stock_state(model, stock.state_dict())
    assert report["w2_dropped"] and report["zeroed_writers"]
    at = _cell()
    with torch.no_grad():
        emb_ref, v_ref = ref(at)
        emb, v = model(at)
    assert rel(v, v_ref) < 1e-4 and rel(emb["node_embedding"], emb_ref["node_embedding"]) < 1e-4
    assert emb["node_embedding_pseudo"].abs().max().item() == 0


def test_norm_compensation_is_what_makes_it_exact(stock):
    ref = copy.deepcopy(stock)
    _zero_stock_w2(ref)
    model = Model(16, 16, seed=1)
    load_stock_state(model, stock.state_dict(), norm_compensation=False)
    with torch.no_grad():
        _, v_ref = ref(_cell())
        _, v = model(_cell())
    assert rel(v, v_ref) > 1e-2


def test_stock_w2_is_not_loaded_anywhere_by_the_zero_start(stock):
    """With equal widths the stock W2 has the shape of the W2 -> pseudo blocks; the zero start must not put it there."""
    model = Model(16, 16, seed=1)
    load_stock_state(model, stock.state_dict(), zero_writers=False)
    new, old = dict(model.named_modules()), dict(stock.named_modules())
    for name, mod in new.items():
        if isinstance(mod, SO2_m_Conv):
            L, h, c = mod.num_coefficients, mod.m_output_channels, mod.sphere_channels
            w1, w2 = _weight(old[name].fc).split(L * h, dim=-2)
            b = mod.blocks(_weight(mod.fc))
            assert torch.equal(b["W1_oo"], w1.reshape(*w1.shape[:-2], L, h, L, c))
            w2 = w2.reshape(*w2.shape[:-2], L, h, L, c)
            assert not torch.allclose(b["W2_op"], w2) and not torch.allclose(b["W2_po"], w2)


def test_loaded_model_is_equivariant(stock):
    model = Model(8, 8, seed=1)
    load_stock_state(model, stock.state_dict())
    _randomise_writers(model)
    at = _cell()
    with torch.no_grad():
        _, v = model(at)
        _, v_i = model(_transform(at, INVERSION))
        _, v_m = model(_transform(at, MIRROR))
    assert rel(v_i, -v) < 1e-4
    assert rel(v_m, v @ torch.as_tensor(MIRROR, dtype=torch.float32).T) < 1e-4


def _writer_grad(mods, name):
    """The gradient of a zeroed writer block named "<m_conv>.fc[<block>]"."""
    m_name, kind = name.removesuffix("]").split(".fc[")
    mod = mods[m_name]
    return mod.blocks(_weight(mod.fc).grad)[kind]


def _check_writers_train(stock, pseudo_start, cp, hp):
    """The zeroed writers get a gradient at once; the readers of the per-atom pseudo channels get theirs after one
    step (block 0's first-convolution readers never do: its pseudo input is always zero). The exception is the last
    block's writers into pseudo: they write only the final pseudo channels, which the head does not read, and reach
    the loss only through the final norm's RMS, whose gradient is zero at zero pseudo."""
    model = Model(cp, hp, seed=1)
    report = load_stock_state(model, stock.state_dict(), pseudo_start=pseudo_start)
    model.train()
    model.backbone.backbone.eval()

    def backward():
        model.zero_grad()
        _, v = model(_cell())
        g = torch.Generator().manual_seed(2)
        (v * torch.randn(v.shape, generator=g)).sum().backward()

    backward()
    mods = dict(model.named_modules())
    last = f"backbone.backbone.blocks.{len(model.backbone.backbone.blocks) - 1}."
    checked = 0
    for name in report["zeroed_writers"]:
        g = _writer_grad(mods, name)
        if name.startswith(last) and not name.endswith("[W2_po]"):
            assert g.abs().sum() == 0, name
            continue
        assert g.abs().sum() > 0, name
        checked += 1
    assert checked > 0
    reader = model.backbone.backbone.blocks[1].edge_wise.so2_conv_1.so2_m_conv[0]
    assert reader.blocks(_weight(reader.fc).grad)["neg_W1_pp"].abs().sum() == 0
    with torch.no_grad():                         # one SGD step on everything
        for p in model.parameters():
            if p.grad is not None:
                p -= 0.1 * p.grad
    backward()
    assert reader.blocks(_weight(reader.fc).grad)["neg_W1_pp"].abs().sum() > 0


def test_writers_train_from_the_first_step(stock):
    _check_writers_train(stock, "zero", 8, 8)


# ---------------------------------------------------------------- separation start: the stock model with conv-layer separation
SEP_WIDTHS = [(16, 16), (8, 16), (4, 16)]   # pseudo hidden = hidden (16); per-atom pseudo free


@pytest.mark.parametrize("cp,hp", SEP_WIDTHS, ids=[f"{a}-{b}" for a, b in SEP_WIDTHS])
def test_separation_start_is_conv_layer_separation(stock, cp, hp):
    ref = _separated_reference(stock)
    no_w2 = copy.deepcopy(stock)
    _zero_stock_w2(no_w2)
    model = Model(cp, hp, seed=1)
    report = load_stock_state(model, stock.state_dict(), pseudo_start=SEP)
    assert not report["w2_dropped"] and report["w2_moved"]
    at = _cell()
    with torch.no_grad():
        emb_ref, v_ref = ref(at)
        emb, v = model(at)
        _, v_stock = stock(at)
        _, v_no_w2 = no_w2(at)
    assert rel(v, v_ref) < 1e-4 and rel(emb["node_embedding"], emb_ref["node_embedding"]) < 1e-4
    assert emb["node_embedding_pseudo"].abs().max().item() == 0
    assert rel(v_stock, v_ref) > 1e-3 and rel(v_no_w2, v_ref) > 1e-3   # neither stock nor stock without W2


def test_separation_start_needs_full_pseudo_hidden_width(stock):
    with pytest.raises(ValueError, match="pseudo_hidden_channels"):
        load_stock_state(Model(8, 8, seed=1), stock.state_dict(), pseudo_start=SEP)


def test_separation_start_needs_the_stock_experts(stock):
    with pytest.raises(ValueError, match="pseudo_num_experts"):
        load_stock_state(Model(8, 16, seed=1, pseudo_num_experts=4), stock.state_dict(), pseudo_start=SEP)


def test_separation_start_is_equivariant(stock):
    model = Model(8, 16, seed=1)
    load_stock_state(model, stock.state_dict(), pseudo_start=SEP)
    _randomise_writers(model)
    at = _cell()
    with torch.no_grad():
        emb, v = model(at)
        _, v_i = model(_transform(at, INVERSION))
        _, v_m = model(_transform(at, MIRROR))
    assert emb["node_embedding_pseudo"].abs().max().item() > 0
    assert rel(v_i, -v) < 1e-4
    assert rel(v_m, v @ torch.as_tensor(MIRROR, dtype=torch.float32).T) < 1e-4


def test_separation_start_writers_train_from_the_first_step(stock):
    _check_writers_train(stock, SEP, 8, 16)


# ---------------------------------------------------------------- releases
def _save_release(model, path, cp, hp, state=None, pseudo_num_experts=None, switches=None, top=None):
    from safetensors.torch import save_file

    state = state if state is not None else {k: v.contiguous() for k, v in model.state_dict().items()
                                             if not k.startswith("backbone.film.")}
    save_file(state, str(path / "model.safetensors"))
    backbone_cfg = {k: v for k, v in BACKBONE.items()
                    if k not in ("always_use_pbc", "otf_graph", "radius_pbc_version", "use_quaternion_wigner")}
    backbone_cfg = {**backbone_cfg, "pseudo_channels": cp, "pseudo_hidden_channels": hp, **(switches or {})}
    if pseudo_num_experts is not None:
        backbone_cfg["pseudo_num_experts"] = pseudo_num_experts
    cfg = {"backbone": backbone_cfg, "film_blocks": [0, 1], "head_depth": 3, "flag": True, **(top or {})}
    (path / "config.json").write_text(json.dumps(cfg))
    return state


def test_release_round_trip(stock, tmp_path):
    """A release with pseudo channels in its backbone config loads through SaddleFlow.from_pretrained."""
    from saddleflow.pretrained import SaddleFlow

    model = Model(8, 8, seed=1)
    load_stock_state(model, stock.state_dict())
    _randomise_writers(model)
    state = _save_release(model, tmp_path, 8, 8)
    loaded = SaddleFlow.from_pretrained(str(tmp_path), device="cpu")
    assert loaded.backbone.backbone.pseudo_channels == 8
    for k, v in loaded.state_dict().items():
        if not k.startswith("backbone.film."):
            assert torch.equal(v, state[k]), k


@pytest.mark.parametrize("k", [0, 3])
def test_pseudo_experts_release_round_trip(stock, tmp_path, k):
    """A release with pseudo_num_experts in its backbone config loads through SaddleFlow.from_pretrained."""
    from saddleflow.pretrained import SaddleFlow

    model = Model(8, 8, seed=1, pseudo_num_experts=k)
    load_stock_state(model, stock.state_dict())
    _randomise_writers(model)
    state = _save_release(model, tmp_path, 8, 8, pseudo_num_experts=k)
    loaded = SaddleFlow.from_pretrained(str(tmp_path), device="cpu")
    assert loaded.backbone.backbone.pseudo_num_experts == k
    for key, v in loaded.state_dict().items():
        if not key.startswith("backbone.film."):
            assert torch.equal(v, state[key]), key


def _to_split_layout(model, state):
    """The inverse of saddleflow.models.uma_o3.layout.from_split_layout, written out separately: the merged `fc`
    blocks back into `fc` [W1_oo | W2_op] and `fc_p` [W1_pp | W2_po] with per-kind layouts, and the radial rows back
    into [m0 o, m0 p, m1 o, m1 p, ...]."""
    import torch.nn as nn

    from saddleflow.models.uma_o3.nn.so2_layers import SO2_Convolution

    state = dict(state)
    for name, conv in model.named_modules():
        if not isinstance(conv, SO2_Convolution) or conv.pseudo_channels == 0:
            continue
        c, cp, h, hp = conv.sphere_channels, conv.pseudo_channels, conv.m_output_channels, conv.m_output_pseudo_channels
        for i, m_conv in enumerate(conv.so2_m_conv):
            L = m_conv.num_coefficients
            key = f"{name}.so2_m_conv.{i}.fc.weights"
            b = m_conv.blocks(state[key])
            K = state[key].shape[0]
            state[key] = torch.cat((b["W1_oo"].reshape(K, L * h, L * c), b["W2_op"].reshape(K, L * hp, L * c)), 1)
            state[f"{name}.so2_m_conv.{i}.fc_p.weights"] = torch.cat(
                (-b["neg_W1_pp"].reshape(K, L * hp, L * cp), b["W2_po"].reshape(K, L * h, L * cp)), 1)
        if conv.rad_func is not None:
            last = [n for n, m in conv.rad_func.named_modules() if isinstance(m, nn.Linear)][-1]
            for suffix in ("weight", "bias"):
                key = f"{name}.rad_func.{last}.{suffix}"
                parts = list(state[key].split(conv.edge_split_sizes, dim=0))
                out = parts[:2]
                for j, m_conv in enumerate(conv.so2_m_conv):
                    L = m_conv.num_coefficients
                    t = parts[2 + j].reshape(L, c + cp, *parts[2 + j].shape[1:])
                    out += [t[:, :c].reshape(L * c, *t.shape[2:]), t[:, c:].reshape(L * cp, *t.shape[2:])]
                state[key] = torch.cat(out, 0)
    return {k: v.contiguous() for k, v in state.items()}


def test_split_layout_release_loads(stock, tmp_path):
    """A release saved before the merged layout (fc and fc_p per order) loads into the merged model unchanged."""
    from saddleflow.pretrained import SaddleFlow

    model = Model(8, 4, seed=1)
    load_stock_state(model, stock.state_dict())
    _randomise_writers(model)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.film.")}
    split = _to_split_layout(model, state)
    assert any(".fc_p." in k for k in split)
    _save_release(model, tmp_path, 8, 4, state=split)
    loaded = SaddleFlow.from_pretrained(str(tmp_path), device="cpu")
    for k, v in loaded.state_dict().items():
        if not k.startswith("backbone.film."):
            assert torch.equal(v, state[k]), k


# ---------------------------------------------------------------- the trainable set of the training scripts
def test_settings_and_pseudo_router_trainable():
    """o3_backbone_config adds the pseudo settings to a stock one; unfreeze_pseudo_router makes the pseudo experts' own
    router (new, random, outside the blocks, which are all the training scripts unfreeze) trainable, and is a no-op
    when the pseudo weights share the ordinary experts or have one shared weight (no router)."""
    from saddleflow.models.uma_o3.from_stock import o3_backbone_config, unfreeze_pseudo_router

    cfg = o3_backbone_config(BACKBONE, 8)
    assert cfg["pseudo_channels"] == 8 and cfg["pseudo_hidden_channels"] == 8 and "pseudo_num_experts" not in cfg
    assert o3_backbone_config(BACKBONE, 8, 4, 2)["pseudo_num_experts"] == 2
    with pytest.raises(ValueError):
        o3_backbone_config(BACKBONE, 0)
    for k, has_router in ((None, False), (0, False), (2, True)):
        raw = eSCNMDMoeBackbone(**BACKBONE, activation_checkpointing=False, pseudo_channels=8, pseudo_num_experts=k)
        for p in raw.parameters():
            p.requires_grad_(False)
        names = unfreeze_pseudo_router(raw)
        assert bool(names) == has_router
        if has_router:
            assert all(p.requires_grad for p in raw.routing_mlp_pseudo.parameters())
            assert not any(p.requires_grad for n, p in raw.named_parameters() if not n.startswith("routing_mlp_pseudo"))


# ---------------------------------------------------------------- the symmetrised start: the mirror-averaged stock model
SYM = dict(pseudo_gate="parity", pseudo_scalar_act="pair", pseudo_norm="pair")


def _cell8():
    """Eight atoms at random (fixed) positions: no symmetry, so the stock model's odd part is large."""
    import numpy as np
    from ase import Atoms

    pos = np.random.default_rng(0).uniform(0, 7, (8, 3))
    return Atoms("Cu5Ag3", positions=pos, cell=[7.0, 7.0, 7.0], pbc=True)


@pytest.fixture(scope="module")
def chiral_stock():
    """A trained-like stock model with a strong chiral part (W2, the only mirror-breaking weights, x6): the odd part
    of its features is ~0.2 of the even part on _cell8. The controls below are second order in that fraction (they
    are differences of even functions), so on a nearly mirror-symmetric model they would be too small to see."""
    m = Model()
    _randomise_zero_params(m)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (FairchemSO2mConv, SO2_m_Conv)):     # Model() is uma_o3's copy with no pseudo channels
                _rows(_weight(mod.fc), mod.out_channels_half, mod.out_channels_half).mul_(6.0)
    return m


def _sym_reference(stock, at):
    """(h(x) + D(I) h(I x)) / 2 and (h(x) - D(I) h(I x)) / 2 per atom, and the velocity (v(x) - v(I x)) / 2."""
    with torch.no_grad():
        h, v = stock(at)
        h_i, v_i = stock(_transform(at, INVERSION))
    sign = _parity_sign(stock.backbone.backbone.lmax)
    a, b = h["node_embedding"], sign * h_i["node_embedding"]
    return 0.5 * (a + b), 0.5 * (a - b), 0.5 * (v - v_i)


def _symmetrised(stock, head_pseudo=True):
    model = Model(16, 16, seed=1, film_l0="none", head_pseudo=head_pseudo, **SYM)
    report = load_stock_state(model, stock.state_dict(), pseudo_start="symmetrised")
    assert report["tied"] and not report["zeroed_writers"]
    return model


def test_symmetrised_start_is_the_mirror_average_of_stock(chiral_stock):
    """The claim: with C_p = C, H_p = H, shared experts and the parity switches, the symmetrised start computes the
    mirror-averaged stock backbone in one pass, ordinary part and pseudo part, and with the parity head its velocity."""
    at = _cell8()
    e_ref, o_ref, v_sym = _sym_reference(chiral_stock, at)
    assert o_ref.norm() > 1e-1 * e_ref.norm()            # the odd part is not negligible, so this can fail
    with torch.no_grad():
        emb, v = _symmetrised(chiral_stock)(at)
        _, v_stock = chiral_stock(at)
    assert rel(emb["node_embedding"], e_ref) < 1e-5
    assert rel(emb["node_embedding_pseudo"], o_ref) < 1e-4
    assert rel(v, v_sym) < 1e-5
    assert rel(v_stock, v_sym) > 1e-2                    # stock is not mirror-consistent, so this can fail


def test_symmetrised_start_on_the_default_cell(stock):
    """The same on the module's 4-atom cell and the unmodified stock model (odd part ~1 % of the even part)."""
    at = _cell()
    e_ref, o_ref, v_sym = _sym_reference(stock, at)
    with torch.no_grad():
        emb, v = _symmetrised(stock)(at)
    assert rel(emb["node_embedding"], e_ref) < 1e-5 and rel(emb["node_embedding_pseudo"], o_ref) < 1e-4
    assert rel(v, v_sym) < 1e-5


def test_without_the_pseudoscalar_gate_the_mirror_average_is_not_reproduced(chiral_stock):
    """The control: removing only the odd gate logits breaks the match by two orders of magnitude more than the
    match's own error."""
    from saddleflow.models.uma_o3.escn_md_block import zero_parity_gate_

    at = _cell8()
    e_ref, _, _ = _sym_reference(chiral_stock, at)
    model = _symmetrised(chiral_stock)
    with torch.no_grad():
        exact = rel(model(at)[0]["node_embedding"], e_ref)
        zero_parity_gate_(model)
        without = rel(model(at)[0]["node_embedding"], e_ref)
    assert without > 1e-4 and without > 100 * exact, (without, exact)


def test_without_the_parity_head_the_velocity_is_not_the_mirror_average(chiral_stock):
    """The head is nonlinear: reading only the ordinary part, it does not give the mirror-averaged velocity."""
    at = _cell8()
    _, _, v_sym = _sym_reference(chiral_stock, at)
    with torch.no_grad():
        exact = rel(_symmetrised(chiral_stock)(at)[1], v_sym)
        without = rel(_symmetrised(chiral_stock, head_pseudo=False)(at)[1], v_sym)
    assert without > 1e-4 and without > 100 * exact, (without, exact)


def test_symmetrised_start_is_equivariant_and_trains(chiral_stock):
    """Started symmetrised, the model is inversion- and mirror-equivariant, and every weight of the odd gate logits
    gets a gradient on the first step except block 0's conv1 one (its pseudo input is always zero)."""
    model = _symmetrised(chiral_stock)
    at = _cell8()
    with torch.no_grad():
        _, v_i = model(_transform(at, INVERSION))
        _, v_m = model(_transform(at, MIRROR))
    model.train()
    model.backbone.backbone.eval()
    _, v = model(at)
    assert rel(v_i, -v.detach()) < 1e-4
    assert rel(v_m, v.detach() @ torch.as_tensor(MIRROR, dtype=torch.float32).T) < 1e-4
    (v * torch.randn(v.shape, generator=torch.Generator().manual_seed(2))).sum().backward()
    dead = {n for n, p in model.named_parameters()
            if any(f".{k}." in n for k in ("fc_m0_p_gate", "scalar_mlp_p", "gate_proj_odd")) and p.grad.abs().sum() == 0}
    assert dead == {"backbone.backbone.blocks.0.edge_wise.so2_conv_1.fc_m0_p_gate.weights"}


@pytest.mark.parametrize("bad", [dict(hp=8), dict(pseudo_norm="joint"), dict(pseudo_scalar_act="odd"),
                                 dict(film_l0="scale"), dict(pseudo_num_experts=0), dict(head_act="odd")],
                         ids=["hidden-width", "norm", "act", "film", "experts", "head"])
def test_symmetrised_start_checks_its_settings(stock, bad):
    sw = {**SYM, **{k: v for k, v in bad.items() if k.startswith("pseudo_") and k != "pseudo_num_experts"}}
    model = Model(16, bad.get("hp", 16), seed=1, film_l0=bad.get("film_l0", "none"), pseudo_num_experts=bad.get("pseudo_num_experts"),
                  head_pseudo=True, **sw)
    if "head_act" in bad:
        for layer in model.velocity_head.layers:
            if hasattr(layer, "act"):
                layer.act.scalar_act = bad["head_act"]
    with pytest.raises(ValueError, match="symmetrised"):
        load_stock_state(model, stock.state_dict(), pseudo_start="symmetrised")


def _project_pseudo(model, cp):
    """Forward hooks that zero the per-atom pseudo channels cp.. ([C | C] layout) after every layer that writes them:
    the norms, the edge-wise and feed-forward outputs, the blocks and the head's layers."""
    from saddleflow.models.uma_o3.escn_md_block import Edgewise, SpectralAtomwise, eSCNMD_Block
    from saddleflow.models.uma_o3.nn.layer_norm import EquivariantRMSNormArraySphericalHarmonicsV2 as Norm

    c = model.backbone.backbone.sphere_channels

    def zero(_m, _i, out):
        assert out.shape[-1] == 2 * c
        out = out.clone()
        out[..., c + cp:] = 0
        return out

    kinds = (Norm, Edgewise, SpectralAtomwise, eSCNMD_Block)
    mods = [m for m in model.backbone.modules() if isinstance(m, kinds) and getattr(m, "pseudo_channels", 1) > 0]
    return [m.register_forward_hook(zero) for m in mods + list(model.velocity_head.layers)]


def test_truncated_symmetrised_start_is_the_exact_one_projected(chiral_stock):
    """With Cp < C the symmetrised start is the exact one (Cp = C) with the pseudo channels Cp.. zeroed after every
    layer: each pseudo weight is the right slice of its twin. Without the projection the two differ (the control), and
    the truncated model is still inversion-equivariant."""
    at, cp = _cell8(), 8
    exact = _symmetrised(chiral_stock)
    trunc = Model(cp, 16, seed=1, film_l0="none", head_pseudo=True, **SYM)
    report = load_stock_state(trunc, chiral_stock.state_dict(), pseudo_start="symmetrised")
    assert report["tied"] and not report["zeroed_writers"]
    with torch.no_grad():
        emb, v = trunc(at)
        _, v_free = exact(at)
        hooks = _project_pseudo(exact, cp)
        emb_x, v_x = exact(at)
        for h in hooks:
            h.remove()
        _, v_i = trunc(_transform(at, INVERSION))
    assert rel(emb["node_embedding"], emb_x["node_embedding"]) < 1e-5
    assert rel(emb["node_embedding_pseudo"], emb_x["node_embedding_pseudo"][..., :cp]) < 1e-5
    assert emb_x["node_embedding_pseudo"][..., cp:].abs().max() == 0
    assert rel(v, v_x) < 1e-5
    assert rel(v, v_free) > 1e-3                         # truncation changes the model, so this can fail
    assert rel(v_i, -v) < 1e-4


# ---------------------------------------------------------------- the zero and separation starts with the new switches
@pytest.mark.parametrize("start", ["zero", SEP])
def test_paired_starts_are_exact_without_compensation(stock, start):
    """With the paired norm and zero per-atom pseudo channels every switch reduces to the stock form, so the zero and
    separation starts are exact with no norm compensation (and the odd gate weights get no gradient at step 0: they
    read the per-atom pseudo channels, zero until the writers move)."""
    ref = copy.deepcopy(stock)
    if start == "zero":
        _zero_stock_w2(ref)
    else:
        ref = _separated_reference(stock)
    model = Model(8, 16, seed=1, film_l0="none", head_pseudo=True, **SYM)
    report = load_stock_state(model, stock.state_dict(), pseudo_start=start)
    assert not [k for k in report["ordinary_rows"] if "affine_weight (x" in k]       # nothing compensated
    at = _cell()
    with torch.no_grad():
        emb_ref, v_ref = ref(at)
    model.train()
    model.backbone.backbone.eval()
    emb, v = model(at)
    assert rel(v.detach(), v_ref) < 1e-4 and rel(emb["node_embedding"].detach(), emb_ref["node_embedding"]) < 1e-4
    assert emb["node_embedding_pseudo"].abs().max().item() == 0
    (v * torch.randn(v.shape, generator=torch.Generator().manual_seed(2))).sum().backward()
    gate = [p.grad for n, p in model.named_parameters() if any(f".{k}." in n for k in ("fc_m0_p_gate", "scalar_mlp_p"))]
    assert gate and all(g is None or g.abs().sum() == 0 for g in gate)


# ---------------------------------------------------------------- releases with the switches
def test_switches_release_round_trip(chiral_stock, tmp_path):
    """A release with every switch on (backbone: pseudo_gate, pseudo_scalar_act, pseudo_norm; top level:
    pseudo_film_l0, head_pseudo) rebuilds them through SaddleFlow.from_pretrained and reproduces the output."""
    from saddleflow.pretrained import SaddleFlow

    model = _symmetrised(chiral_stock)
    state = _save_release(model, tmp_path, 16, 16, switches=SYM, top={"pseudo_film_l0": "none", "head_pseudo": True})
    loaded = SaddleFlow.from_pretrained(str(tmp_path), device="cpu")
    raw = loaded.backbone.backbone
    assert (raw.pseudo_gate, raw.pseudo_scalar_act, raw.pseudo_norm) == ("parity", "pair", "pair")
    assert loaded.backbone.films[0].pseudo_l0 == "none" and loaded.velocity_head.head_pseudo
    for k, v in loaded.state_dict().items():
        if not k.startswith("backbone.film."):
            assert torch.equal(v, state[k]), k
    at = _cell8()
    with torch.no_grad():
        _, v_ref = model(at)
        _, v = Model.forward(loaded, at)
    assert rel(v, v_ref) < 1e-5


def test_add_parity_gate_to_a_release(stock, tmp_path):
    """A uma_o3 release without the pseudoscalar gate loads with add_parity_gate=True: only the gate's keys are
    missing, they stay at zero, and the model computes what the release does. Without the flag the release loads as
    saved; a stock release is refused."""
    from saddleflow.pretrained import SaddleFlow

    model = Model(8, 8, seed=1)
    load_stock_state(model, stock.state_dict())
    _randomise_writers(model)
    _save_release(model, tmp_path, 8, 8)
    plain = SaddleFlow.from_pretrained(str(tmp_path), device="cpu")
    gated = SaddleFlow.from_pretrained(str(tmp_path), device="cpu", add_parity_gate=True)
    assert plain.backbone.backbone.pseudo_gate == "ordinary" and gated.backbone.backbone.pseudo_gate == "parity"
    new = [n for n, p in gated.named_parameters() if ".fc_m0_p_gate." in n or ".scalar_mlp_p." in n]
    assert new and all(dict(gated.named_parameters())[n].abs().max() == 0 for n in new)
    at = _cell()
    with torch.no_grad():
        emb_p, v_p = Model.forward(plain, at)
        emb_g, v_g = Model.forward(gated, at)
    assert emb_p["node_embedding_pseudo"].abs().max() > 0
    assert rel(v_g, v_p) < 1e-5 and rel(emb_g["node_embedding_pseudo"], emb_p["node_embedding_pseudo"]) < 1e-5
    _save_release(stock, tmp_path, 0, 0)
    with pytest.raises(ValueError, match="add_parity_gate"):
        SaddleFlow.from_pretrained(str(tmp_path), device="cpu", add_parity_gate=True)
