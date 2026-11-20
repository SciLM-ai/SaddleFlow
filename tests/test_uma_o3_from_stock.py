"""Starting a uma_o3 model (pseudo channels on) from a stock state dict (saddleflow.models.uma_o3.from_stock).

The loaded model must be the stock model with its ordinary-to-ordinary W2 removed, with the per-atom pseudo
channels exactly zero (the writers start at zero), and every writer must get a gradient on the first step.
"""

import copy
import json

import pytest
import torch

pytest.importorskip("fairchem.core")

from test_uma_o3 import BACKBONE, _batch, _cell, _randomise_zero_params, _transform, INVERSION, MIRROR, rel  # noqa: E402

from saddleflow.models.time_filmed_backbone import TimeFiLMBackbone  # noqa: E402
from saddleflow.models.uma_o3.escn_moe import eSCNMDMoeBackbone  # noqa: E402
from saddleflow.models.uma_o3.from_stock import _rows, _weight, load_stock_state  # noqa: E402
from saddleflow.models.uma_o3.nn.so2_layers import SO2_m_Conv  # noqa: E402
from saddleflow.models.velocity_head import VelocityHead  # noqa: E402


class Model(torch.nn.Module):
    """The release layout (backbone. / velocity_head.) with the flag input, as in FM2."""

    def __init__(self, pseudo_channels=0, pseudo_hidden_channels=None, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        raw = eSCNMDMoeBackbone(**BACKBONE, activation_checkpointing=False, pseudo_channels=pseudo_channels,
                                pseudo_hidden_channels=pseudo_hidden_channels)
        self.backbone = TimeFiLMBackbone(raw, inject_block_indices=[0, 1], inject_flag=True)
        self.velocity_head = VelocityHead(sphere_channels=raw.sphere_channels, input_lmax=raw.lmax, depth=3)
        self.eval()

    def forward(self, atoms):
        batch = _batch(atoms)
        tt = torch.full((1,), 0.3)
        flag = torch.zeros(len(atoms), dtype=torch.bool)
        flag[1] = True
        emb = self.backbone(batch, tt, batch.batch, flag=flag)
        return emb, self.velocity_head(emb["node_embedding"], tt, batch.batch)


@torch.no_grad()
def _zero_stock_w2(model):
    for mod in model.modules():
        if isinstance(mod, SO2_m_Conv):
            _rows(_weight(mod.fc), mod.out_channels_half, mod.out_channels_half).zero_()


@pytest.fixture(scope="module")
def stock():
    m = Model()
    _randomise_zero_params(m)              # trained-like: FiLM and flag layers away from their zero init
    return m


WIDTHS = [(8, 8), (16, 16), (8, 4)]       # (16, 16): pseudo widths equal the ordinary ones, so the stock fc fits by shape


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


def test_norm_compensation_is_what_makes_it_exact(stock):
    ref = copy.deepcopy(stock)
    _zero_stock_w2(ref)
    model = Model(16, 16, seed=1)
    load_stock_state(model, stock.state_dict(), norm_compensation=False)
    with torch.no_grad():
        _, v_ref = ref(_cell())
        _, v = model(_cell())
    assert rel(v, v_ref) > 1e-2


def test_stock_w2_is_not_loaded_anywhere(stock):
    """With equal widths the stock fc fits the new one by shape; its W2 half must not land in the W2 -> pseudo rows."""
    model = Model(16, 16, seed=1)
    load_stock_state(model, stock.state_dict(), zero_writers=False)
    new, old = dict(model.named_modules()), dict(stock.named_modules())
    for name, mod in new.items():
        if isinstance(mod, SO2_m_Conv):
            half = mod.out_channels_half
            w_new, w_old = _weight(mod.fc), _weight(old[name].fc)
            assert torch.equal(_rows(w_new, 0, half), _rows(w_old, 0, half))
            assert not torch.allclose(_rows(w_new, half, half), _rows(w_old, half, half))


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


@torch.no_grad()
def _randomise_writers(model):
    for n, p in model.named_parameters():
        if p.abs().sum() == 0:
            p.normal_(0, 0.05)


def test_writers_train_from_the_first_step(stock):
    """LoRA-style start: the zeroed writers get a gradient at once; the readers of the per-atom pseudo channels
    get theirs after one step (block 0's first-convolution readers never do: its pseudo input is always zero).
    The exception is the last block's W2 rows into pseudo: they write only the final pseudo channels, which the head
    does not read, and reach the loss only through the final norm's RMS, whose gradient is zero at zero pseudo."""
    model = Model(8, 8, seed=1)
    report = load_stock_state(model, stock.state_dict())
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
    for name in report["zeroed_writers"]:
        if name.endswith("[W2 rows]") and name.startswith(last):
            continue
        if name.endswith("[W2 rows]"):
            mod = mods[name.removesuffix(".fc[W2 rows]")]
            grad = _rows(_weight(mod.fc).grad, mod.out_channels_half, mod.out_pseudo_half)
        else:
            grad = _weight(mods[name]).grad
        assert grad is not None and grad.abs().sum() > 0, name
    reader = model.backbone.backbone.blocks[1].edge_wise.so2_conv_1.so2_m_conv[0].fc_p
    assert _weight(reader).grad.abs().sum() == 0
    with torch.no_grad():                         # one SGD step on everything
        for p in model.parameters():
            if p.grad is not None:
                p -= 0.1 * p.grad
    backward()
    assert _weight(reader).grad.abs().sum() > 0


def test_release_round_trip(stock, tmp_path):
    """A release with pseudo channels in its backbone config loads through SaddleFlow.from_pretrained."""
    from safetensors.torch import save_file

    from saddleflow.pretrained import SaddleFlow

    model = Model(8, 8, seed=1)
    load_stock_state(model, stock.state_dict())
    _randomise_writers(model)
    state = {k: v.contiguous() for k, v in model.state_dict().items() if not k.startswith("backbone.film.")}
    save_file(state, str(tmp_path / "model.safetensors"))
    backbone_cfg = {k: v for k, v in BACKBONE.items()
                    if k not in ("always_use_pbc", "otf_graph", "radius_pbc_version", "use_quaternion_wigner")}
    cfg = {"backbone": {**backbone_cfg, "pseudo_channels": 8, "pseudo_hidden_channels": 8}, "film_blocks": [0, 1],
           "head_depth": 3, "flag": True}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    loaded = SaddleFlow.from_pretrained(str(tmp_path), device="cpu")
    assert loaded.backbone.backbone.pseudo_channels == 8
    for k, v in loaded.state_dict().items():
        if not k.startswith("backbone.film."):
            assert torch.equal(v, state[k]), k
