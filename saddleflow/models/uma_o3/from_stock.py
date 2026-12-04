"""Start a model whose backbone is uma_o3 with pseudo channels from a stock state dict (such as FM2's release).

The stock m > 0 convolutions are (W1 + i W2) on one set of channels. W1 keeps the kind and is copied into the
ordinary-to-ordinary block W1_oo of every merged `fc` (SO2_m_Conv). W2, the quarter-turn, must switch the kind under
the parity design, so the stock ordinary-to-ordinary W2 has no place as it is. Two starts:

pseudo_start="zero" (LoRA-style). Stock W2 is dropped: the ordinary stream starts as the stock model with W2 = 0. The
    new pseudo weights keep their random initialisation, except the writers (`zero_pseudo_writers`), which start at
    zero so that nothing pseudo reaches the ordinary stream or the per-atom pseudo channels until training moves them.

pseudo_start="conv_layer_separation". Stock W2 is routed through the hidden pseudo channels: conv1's W2 goes into
    W2_op (ordinary -> hidden pseudo, i W2 z) and conv2's W2 into W2_po (hidden pseudo -> ordinary), and the hidden
    pseudo channels get conv1's stock gates. Each edge message is then V1 g W1 z + i V2 g i W2 z = [V1 g W1 - V2 g W2] z,
    the message of conv-layer separation (saddleflow.models.conv_layer_separation), so the model starts as the stock
    model with conv-layer separation. Only the writers into the per-atom pseudo channels start at zero (conv2's
    W2_op and W1_pp). Needs the pseudo hidden width equal to the hidden width, which W2 fills.

pseudo_start="symmetrised". The model computes the mirror-symmetrised stock model exactly: node_embedding =
    (h(x) + D(I) h(I x)) / 2 and node_embedding_pseudo = (h(x) - D(I) h(I x)) / 2, with h the stock backbone (and its
    time-FiLM), I the inversion and D(I) = (-1)^l per degree; with the parity head (head_pseudo) the velocity is
    (v(x) - v(I x)) / 2. Writing u for a stock feature on x and w for D(I) times it on I x, e = (u + w)/2 and
    o = (u - w)/2, the stock conv (W1 + i W2) on u is (W1 - i W2) on w, so e' = W1 e + i W2 o and o' = W1 o + i W2 e:
    every pseudo weight is its ordinary twin (W1_pp = W1_oo = W1, W2_op = W2_po = W2, fc_m0_p = the m = 0 rows of
    fc_m0, the odd gate logits = the gate rows, weight_p = weight, affine_weight_p = affine_weight, scale_p = scale),
    and the nonlinearities are the paired ones. Needs pseudo_hidden_channels equal to hidden_channels, shared experts,
    pseudo_gate="parity", pseudo_scalar_act="pair", pseudo_norm="pair" and FiLM pseudo_l0="none". Nothing is zeroed.
    Exact with pseudo_channels equal to sphere_channels. With fewer (truncated, Cp < C), pseudo channel k stays the
    twin of ordinary channel k for k < Cp and the odd parts of channels Cp.. are dropped: every pseudo weight is the
    slice of its twin on the kept channels, so the model is the exact one with the per-atom pseudo channels Cp..
    set to zero after every layer (the residual stream, the norms, the edge-wise and feed-forward outputs, the head).
    All experts are kept; FM2's odd part on Al is spread evenly over channels (the first 64 of 128 hold ~50 %).

The zero and separation starts leave the per-atom pseudo channels exactly at zero. Tensors are matched by name and by
the module they belong to, never by shape.

backbone_only=True: the stock is a pretrained backbone with no SaddleFlow layers (base UMA-M, as FM1 started), its
tensors under the model's backbone names. Every start applies to the backbone alone; the time-FiLM and the velocity
head keep their initialisation, as in a plain run from that backbone (the FiLM is zero, so the identity, and the head
is new). The symmetrised start then makes the backbone compute the mirror-averaged stock backbone (exact at
C_p = C, truncated below) and leaves the head, parity head included, untied.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..time_film import TimeFiLM
from ..velocity_head import ParityUMAGate, VelocityHead
from .escn_md import eSCNMDBackbone
from .escn_md_block import Edgewise, SpectralAtomwise, eSCNMD_Block
from .nn.layer_norm import EquivariantRMSNormArraySphericalHarmonicsV2
from .nn.pseudo_experts import ParityMOLE
from .nn.so2_layers import SO2_Convolution, SO2_m_Conv

PSEUDO_STARTS = ("zero", "conv_layer_separation", "symmetrised")


def _weight(layer: nn.Module) -> torch.Tensor:
    """The weight of a Linear (out, in) or of a MOLE (experts, out, in)."""
    return layer.weights if hasattr(layer, "weights") else layer.weight


def _rows(t: torch.Tensor, start: int, length: int) -> torch.Tensor:
    """Output rows of a weight ((..., out, in)) or of a bias ((out,))."""
    return t.narrow(t.dim() - 2 if t.dim() >= 2 else 0, start, length)


def _fc_blocks(m_conv: SO2_m_Conv) -> dict[str, torch.Tensor]:
    """The four blocks of a merged m > 0 weight, whether one tensor (MOLE or Linear) or pseudo experts (ParityMOLE)."""
    if isinstance(m_conv.fc, ParityMOLE):
        return m_conv.fc.blocks()
    return m_conv.blocks(_weight(m_conv.fc))


def _gate_rows(lmax: int, c: int, cp: int) -> list[tuple[int, int, int]]:
    """(new start, stock start, length) of the ordinary gates: gates are laid out (lmax, C [+ Cp])."""
    return [(l * (c + cp), l * c, c) for l in range(lmax)]


def _stock_w1_w2(m_conv: SO2_m_Conv, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock `fc` weight ((..., 2 L H, L C), rows [W1 | W2]) as W1, W2, each (..., L, H, L, C)."""
    L, h, c = m_conv.num_coefficients, m_conv.m_output_channels, m_conv.sphere_channels
    w1, w2 = w.split((L * h, L * h), dim=-2)
    lead = w.shape[:-2]
    return w1.reshape(*lead, L, h, L, c), w2.reshape(*lead, L, h, L, c)


def o3_backbone_config(stock: dict, pseudo_channels: int, pseudo_hidden_channels: int | None = None,
                       pseudo_num_experts: int | None = None) -> dict:
    """The uma_o3 backbone settings: a stock backbone's (a release config.json's `backbone`) plus the pseudo ones."""
    if pseudo_channels <= 0:
        raise ValueError("a uma_o3 backbone needs pseudo_channels > 0")
    cfg = {**stock, "pseudo_channels": int(pseudo_channels),
           "pseudo_hidden_channels": int(pseudo_hidden_channels or pseudo_channels)}
    if pseudo_num_experts is not None:
        cfg["pseudo_num_experts"] = int(pseudo_num_experts)
    return cfg


def unfreeze_pseudo_router(backbone: nn.Module) -> list[str]:
    """Make the pseudo experts' own router trainable (it exists with pseudo_num_experts > 0).

    Training scripts unfreeze the backbone's blocks only, which leaves the stock router frozen as in stock training.
    The pseudo router is new and starts random, so it must train too, or the pseudo experts' mixing stays random.
    Apart from the final norm's `affine_weight_p` (read by the parity head, head_pseudo, and frozen with the rest of
    the final norm, as its ordinary weights are), it is the only new tensor outside the blocks that the model's output
    depends on. Returns the names made trainable; call it wherever the training
    model is rebuilt (training, evaluation, export), so the trainable set and the EMA order agree."""
    router = getattr(backbone, "routing_mlp_pseudo", None)
    if router is None:
        return []
    for p in router.parameters():
        p.requires_grad_(True)
    return [f"routing_mlp_pseudo.{n}" for n, _ in router.named_parameters()]


@torch.no_grad()
def zero_pseudo_writers(module: nn.Module, pseudo_start: str = "zero") -> list[str]:
    """Zero the "writers": the pseudo weights whose output goes into the per-atom pseudo channels, and with the zero
    start also into the ordinary stream from the hidden pseudo channels. Those are in each block's second SO(2)
    convolution: W2_op (ordinary hidden -> pseudo) and W1_pp (pseudo hidden -> pseudo), and with the zero start W2_po
    (pseudo hidden -> ordinary). With them at zero the per-atom pseudo channels stay zero, so the readers of those
    channels (both convolutions' `fc_m0_p`, conv1's W2_po and W1_pp, the feed-forward `weight_p`s) see a zero input,
    change nothing at the start and keep their random values. As with LoRA's B = 0, A random, the writers get a
    gradient on the first step and the readers once the writers have moved. Returns the zeroed blocks' names."""
    if pseudo_start not in PSEUDO_STARTS[:2]:
        raise ValueError(f"pseudo_start {pseudo_start!r}: the writers are zeroed by the {PSEUDO_STARTS[:2]} starts")
    kinds = ("W2_op", "neg_W1_pp") + (("W2_po",) if pseudo_start == "zero" else ())
    zeroed = []
    for name, block in module.named_modules():
        if not isinstance(block, eSCNMD_Block) or getattr(block, "pseudo_channels", 0) == 0:
            continue
        for i, m_conv in enumerate(block.edge_wise.so2_conv_2.so2_m_conv):
            b = _fc_blocks(m_conv)
            for kind in kinds:
                b[kind].zero_()
                zeroed.append(f"{name}.edge_wise.so2_conv_2.so2_m_conv.{i}.fc[{kind}]")
    if not zeroed:
        raise ValueError("no uma_o3 block with pseudo channels found")
    return zeroed


@torch.no_grad()
def load_stock_state(model: nn.Module, stock: dict[str, torch.Tensor], *, pseudo_start: str = "zero",
                     norm_compensation: bool = True, zero_writers: bool = True,
                     backbone_only: bool = False) -> dict[str, list[str]]:
    """Load the stock state dict `stock` (same key names as `model` with pseudo_channels = 0) into `model`.

    pseudo_start: "zero", "conv_layer_separation" or "symmetrised" (module docstring).
    norm_compensation: the RMS statistic of every joint norm (pseudo_norm="joint") runs over ordinary and pseudo
        channels, so with zero pseudo channels it is smaller than the stock one by C / (C + Cp); scaling the ordinary
        norm weights by sqrt(C / (C + Cp)) makes the loaded model start exactly as described above. Paired norms
        (pseudo_norm="pair") already use the stock statistic and are never compensated. Ignored by "symmetrised".
    zero_writers: zero the pseudo writers (zero_pseudo_writers) after loading. Ignored by "symmetrised".
    backbone_only: `stock` is a backbone only (module docstring): the time-FiLM and velocity head keep their
        initialisation and are never tied.

    Returns what was done, by kind: copied, ordinary rows of a grown tensor, W2 dropped, W2 moved into the pseudo
    blocks, new (left at their initialisation, at least in part), zeroed writers.
    """
    if pseudo_start not in PSEUDO_STARTS:
        raise ValueError(f"pseudo_start {pseudo_start!r}, expected one of {PSEUDO_STARTS}")
    symmetrised = pseudo_start == "symmetrised"
    if symmetrised:              # the separation mapping (stock W2 in W2_op / W2_po, stock gates on pseudo), then ties
        _check_symmetrised(model, backbone_only)
        norm_compensation, zero_writers = False, False
    separated = pseudo_start in ("conv_layer_separation", "symmetrised")
    target = model.state_dict(keep_vars=True)      # every name of every saved tensor (shared ones repeat)
    report = {"copied": [], "ordinary_rows": [], "w2_dropped": [], "w2_moved": [], "new": [], "zeroed_writers": []}
    done: set[int] = set()             # id() of target tensors already written (shared tensors have several names)
    consumed: set[str] = set()         # stock keys used under another name (W1 of a ParityMOLE)
    partial: set[int] = set()          # id() of target tensors only partly written (the rest keeps its init)

    def stock_tensor(key, like):
        if key not in stock:
            raise KeyError(f"{key} is not in the stock state dict")
        return stock[key].to(like.device, like.dtype)

    def copy_rows(key, pairs):
        dst, src = target[key], stock_tensor(key, target[key])
        for dst_start, src_start, length in pairs:
            _rows(dst, dst_start, length).copy_(_rows(src, src_start, length))
        done.add(id(dst))
        partial.add(id(dst))
        report["ordinary_rows"].append(key)

    conv_role = {}                     # id(SO2_Convolution) -> 1 or 2, its place in its Edgewise
    for mod in model.modules():
        if isinstance(mod, Edgewise) and getattr(mod.so2_conv_1, "pseudo_channels", 0) > 0:
            conv_role[id(mod.so2_conv_1)], conv_role[id(mod.so2_conv_2)] = 1, 2
            if separated and any(isinstance(m.fc, ParityMOLE) for c in (mod.so2_conv_1, mod.so2_conv_2)
                                 for m in c.so2_m_conv):
                raise ValueError(f"pseudo_start={pseudo_start!r} moves the stock W2 experts into the pseudo "
                                 "blocks, which needs them to share the stock experts (pseudo_num_experts None)")
            if separated and mod.so2_conv_1.m_output_pseudo_channels != mod.so2_conv_1.m_output_channels:
                raise ValueError(f"pseudo_start={pseudo_start!r} needs pseudo_hidden_channels = hidden_channels"
                                 f" ({mod.so2_conv_1.m_output_channels}), got "
                                 f"{mod.so2_conv_1.m_output_pseudo_channels}")

    for name, mod in model.named_modules():
        pre = f"{name}." if name else ""
        if isinstance(mod, SO2_Convolution) and mod.pseudo_channels > 0:
            role = conv_role.get(id(mod))
            if role is None:
                raise ValueError(f"{name}: a pseudo SO2_Convolution outside an Edgewise")
            h, hp = mod.m_output_channels, mod.m_output_pseudo_channels
            # m > 0: W1 -> W1_oo; W2 dropped, or moved into W2_op (conv1) / W2_po (conv2)
            for i, m_conv in enumerate(mod.so2_m_conv):
                if isinstance(m_conv.fc, ParityMOLE):       # pseudo experts: only W1_oo has the stock experts
                    key = f"{pre}so2_m_conv.{i}.fc.weights"
                    dst = m_conv.fc.W1_oo
                    w1, _ = _stock_w1_w2(m_conv, stock_tensor(key, dst))
                    dst.copy_(w1)
                    done.add(id(dst))
                    consumed.add(key)
                    report["w2_dropped"].append(key)
                    continue
                for suffix in ("weights", "weight"):
                    key = f"{pre}so2_m_conv.{i}.fc.{suffix}"
                    if key not in target:
                        continue
                    dst = target[key]
                    w1, w2 = _stock_w1_w2(m_conv, stock_tensor(key, dst))
                    b = m_conv.blocks(dst)
                    b["W1_oo"].copy_(w1)
                    if separated:
                        b["W2_op" if role == 1 else "W2_po"].copy_(w2)
                        report["w2_moved"].append(f"{key} -> {'W2_op' if role == 1 else 'W2_po'}")
                    else:
                        report["w2_dropped"].append(key)
                    done.add(id(dst))
                    partial.add(id(dst))
            # m = 0 and the gates: [gates (lmax, H + Hp) | m = 0 outputs]; with the separated start the pseudo
            # gates are the stock gates of the same channels
            extra_new = mod.extra_m0_output_channels or 0
            if extra_new:
                lmax = mod.lmax
                if extra_new != lmax * (h + hp):
                    raise ValueError(f"{name}: {extra_new} gates, expected lmax * (H + Hp) = {lmax * (h + hp)}")
                m0_out = mod.fc_m0.out_features - extra_new
                pairs = _gate_rows(lmax, h, hp) + [(extra_new, lmax * h, m0_out)]
                if separated:
                    pairs += [(l * (h + hp) + h, l * h, h) for l in range(lmax)]
                for suffix in ("weights", "weight", "bias"):
                    if f"{pre}fc_m0.{suffix}" in target:
                        copy_rows(f"{pre}fc_m0.{suffix}", pairs)
            # radial weights: new [m0 o, m0 p, m1, m2, ...] (m > 0 per coefficient [o | p]); stock [m0, m1, m2, ...]
            if mod.rad_func is not None:
                last = [n for n, m in mod.rad_func.named_modules() if isinstance(m, nn.Linear)][-1]
                c, cp = mod.sphere_channels, mod.pseudo_channels
                pairs = [(0, 0, mod.fc_m0.in_features)]
                new_start = mod.fc_m0.in_features + mod.fc_m0_p.in_features
                stock_start = mod.fc_m0.in_features
                for m_conv in mod.so2_m_conv:
                    L = m_conv.num_coefficients
                    pairs += [(new_start + l * (c + cp), stock_start + l * c, c) for l in range(L)]
                    new_start, stock_start = new_start + L * (c + cp), stock_start + L * c
                for suffix in ("weight", "bias"):
                    copy_rows(f"{pre}rad_func.{last}.{suffix}", pairs)
        elif isinstance(mod, SpectralAtomwise) and mod.pseudo_channels > 0:
            pairs = _gate_rows(mod.lmax, mod.hidden_channels, mod.pseudo_hidden_channels)
            for suffix in ("weight", "bias"):
                copy_rows(f"{pre}scalar_mlp.0.{suffix}", pairs)
        elif isinstance(mod, TimeFiLM) and mod.pseudo_channels > 0 and not backbone_only:
            last = len(mod.mlp) - 1                                       # rows [bias C | scale C | scale_p Cp]
            for suffix in ("weight", "bias"):
                copy_rows(f"{pre}mlp.{last}.{suffix}", [(0, 0, 2 * mod.channels)])
        elif isinstance(mod, EquivariantRMSNormArraySphericalHarmonicsV2) and mod.pseudo_channels > 0:
            if norm_compensation and mod.affine and mod.pseudo_norm == "joint":
                key = f"{pre}affine_weight"
                factor = math.sqrt(mod.num_channels / (mod.num_channels + mod.pseudo_channels))
                target[key].copy_(stock_tensor(key, target[key]) * factor)
                done.add(id(target[key]))
                report["ordinary_rows"].append(f"{key} (x {factor:.4f})")

    for key, dst in target.items():
        if id(dst) in done:
            continue
        if key in stock:
            src = stock[key]
            if src.shape != dst.shape:
                raise ValueError(f"{key}: stock {tuple(src.shape)} vs new {tuple(dst.shape)} and no rule maps it")
            dst.copy_(src.to(dst))
            done.add(id(dst))
            report["copied"].append(key)
    for key, dst in target.items():
        if id(dst) not in done or id(dst) in partial:
            report["new"].append(key)
    unused = [k for k in stock if k not in consumed and (k not in target or id(target[k]) not in done)]
    if unused:
        raise KeyError(f"stock tensors with no place in the new model: {unused[:5]} ({len(unused)} in all)")
    if zero_writers:
        report["zeroed_writers"] = zero_pseudo_writers(model, pseudo_start)
    if backbone_only:
        outside = [k for k in report["copied"] + report["ordinary_rows"] if not _in_backbone(model, k)]
        if outside:
            raise KeyError(f"backbone_only: stock tensors outside the backbone: {outside[:5]}")
    if symmetrised:
        report["tied"] = _tie_pseudo_to_ordinary(model, backbone_only)
    return report


def _in_backbone(model: nn.Module, key: str) -> bool:
    """Whether state-dict key `key` of `model` belongs to a uma_o3 eSCNMDBackbone (its blocks, norms, embeddings)."""
    prefixes = [f"{n}." if n else "" for n, m in model.named_modules() if isinstance(m, eSCNMDBackbone)]
    return any(key.startswith(p) for p in prefixes)


def _check_symmetrised(model: nn.Module, backbone_only: bool = False) -> None:
    """The settings pseudo_start="symmetrised" needs (module docstring), with a clear error for each. With
    backbone_only the FiLM and head are not tied, so their settings are free."""
    backbones = [m for m in model.modules() if isinstance(m, eSCNMDBackbone) and m.pseudo_channels > 0]
    if not backbones:
        raise ValueError("pseudo_start='symmetrised' needs a uma_o3 backbone with pseudo channels")
    for b in backbones:
        if b.pseudo_channels > b.sphere_channels:
            raise ValueError(f"pseudo_start='symmetrised' needs pseudo_channels <= sphere_channels "
                             f"({b.sphere_channels}), got {b.pseudo_channels}")
        need = {"pseudo_hidden_channels": (b.pseudo_hidden_channels, b.hidden_channels),
                "pseudo_num_experts": (getattr(b, "pseudo_num_experts", None), None),
                "pseudo_gate": (b.pseudo_gate, "parity"), "pseudo_scalar_act": (b.pseudo_scalar_act, "pair"),
                "pseudo_norm": (b.pseudo_norm, "pair")}
        bad = {k: v for k, (v, want) in need.items() if v != want}
        if bad:
            raise ValueError(f"pseudo_start='symmetrised' needs the pseudo hidden width equal to the ordinary one, shared "
                             f"experts and the parity nonlinearities: {', '.join(f'{k}={need[k][1]!r} (got {v!r})' for k, v in bad.items())}")
    if backbone_only:
        return
    for name, mod in model.named_modules():
        if isinstance(mod, TimeFiLM) and mod.pseudo_channels > 0 and mod.pseudo_l0 != "none":
            raise ValueError(f"pseudo_start='symmetrised' needs the stock FiLM form (pseudo_l0='none'): {name}")
        if isinstance(mod, ParityUMAGate) and mod.act.scalar_act != "pair":
            raise ValueError(f"pseudo_start='symmetrised' needs the head's pseudo_scalar_act='pair': {name}")


@torch.no_grad()
def _tie_pseudo_to_ordinary(model: nn.Module, backbone_only: bool = False) -> list[str]:
    """pseudo_start="symmetrised", after the separation mapping: set every pseudo tensor to its ordinary twin (module
    docstring). Every source is a tensor of the loaded model, so experts (MOLE `weights`) are tied expert by expert.
    With truncated pseudo channels (Cp < C) each pseudo weight is the leading slice of its twin. Returns the names of
    the tied modules."""
    tied = []

    def copy_rows(dst, src, pairs):            # (dst start, src start, length) along the output rows
        for d, s_, n in pairs:
            _rows(dst, d, n).copy_(_rows(src, s_, n))

    def copy_m0(dst, src, n_l, rows, cols):    # (..., n_l out, n_l in) l-major: src's rows / cols per coefficient
        o, i = src.shape[-2] // n_l, src.shape[-1] // n_l
        src = src.reshape(*src.shape[:-2], n_l, o, n_l, i).index_select(-3, rows).index_select(-1, cols)
        dst.view(*dst.shape[:-2], n_l, len(rows), n_l, len(cols)).copy_(src)

    for name, mod in model.named_modules():
        if isinstance(mod, Edgewise) and mod.pseudo_channels > 0:
            for role, conv in ((1, mod.so2_conv_1), (2, mod.so2_conv_2)):
                # m > 0: the separation start filled W2_op (conv1) or W2_po (conv2); the other gets the same W2
                c, cp = conv.sphere_channels, conv.pseudo_channels                  # inputs
                h, hp = conv.m_output_channels, conv.m_output_pseudo_channels     # outputs
                dev = _weight(conv.fc_m0).device
                # the ordinary twin of every pseudo input and output channel. conv1's inputs are the edge message
                # [O_src, O_dst | P_src, P_dst] (2C | 2Cp), so with Cp < C its twins are 0..Cp and C..C + Cp
                if role == 1:
                    half, half_p = c // 2, cp // 2
                    twin_in = torch.cat((torch.arange(half_p), half + torch.arange(half_p))).to(dev)
                else:
                    twin_in = torch.arange(cp, device=dev)
                twin_out = torch.arange(hp, device=dev)
                for m_conv in conv.so2_m_conv:
                    b = _fc_blocks(m_conv)             # each (..., L, out, L, in)
                    if role == 1:                      # W2_po (H x 2Cp): W2 (held in W2_op, Hp = H rows) on the twins
                        b["W2_po"].copy_(b["W2_op"].index_select(-1, twin_in))
                    else:                              # W2_op (Cp x H): W2 (held in W2_po, Hp = H columns) on the twins
                        b["W2_op"].copy_(b["W2_po"].index_select(-3, twin_out))
                    b["neg_W1_pp"].copy_(-b["W1_oo"].index_select(-3, twin_out).index_select(-1, twin_in))
                # m = 0: fc_m0_p = the m = 0 output rows of fc_m0 (no bias), after the gate rows in conv1
                w = _weight(conv.fc_m0)
                extra = conv.extra_m0_output_channels or 0
                n0 = conv.lmax + 1                                                  # m = 0 coefficients
                copy_m0(_weight(conv.fc_m0_p), _rows(w, extra, w.shape[-2] - extra), n0, twin_out, twin_in)
                if role == 1:
                    lmax = conv.lmax
                    # odd gate logits = the ordinary gate rows (no bias) on the twins of the pseudo inputs; rows
                    # (lmax, H) from (lmax, H + Hp), columns (n0, 2Cp) from (n0, 2C)
                    gates = torch.cat([_rows(w, l * (h + hp), h) for l in range(lmax)], dim=-2)
                    g = _weight(conv.fc_m0_p_gate)
                    g.view(*g.shape[:-1], n0, cp).copy_(
                        gates.reshape(*gates.shape[:-1], n0, c).index_select(-1, twin_in))
                    # radial weights of the pseudo inputs = those of their twins: rows [m0 O (n0 2C), m0 P (n0 2Cp),
                    # then per m > 0 coefficient [O 2C | P 2Cp]]
                    last = [m for m in conv.rad_func.modules() if isinstance(m, nn.Linear)][-1]
                    dst_rows = [conv.fc_m0.in_features + l * cp + torch.arange(cp, device=dev) for l in range(n0)]
                    src_rows = [l * c + twin_in for l in range(n0)]
                    start = conv.fc_m0.in_features + conv.fc_m0_p.in_features
                    for m_conv in conv.so2_m_conv:
                        for l in range(m_conv.num_coefficients):
                            dst_rows.append(start + c + torch.arange(cp, device=dev))
                            src_rows.append(start + twin_in)
                            start += c + cp
                    dst_rows, src_rows = torch.cat(dst_rows), torch.cat(src_rows)
                    for t in (last.weight, last.bias):
                        t[dst_rows] = t[src_rows]
            tied.append(f"{name} (conv1, conv2)")
        elif isinstance(mod, SpectralAtomwise) and mod.pseudo_channels > 0:
            lmax, h, hp = mod.lmax, mod.hidden_channels, mod.pseudo_hidden_channels
            lin = mod.scalar_mlp[0]
            for t in (lin.weight, lin.bias):          # each pseudo channel's own gate = its twin's
                copy_rows(t, t, [(l * (h + hp) + h, l * (h + hp), h) for l in range(lmax)])
            cp = mod.pseudo_channels
            gates = torch.cat([_rows(lin.weight, l * (h + hp), h) for l in range(lmax)], dim=-2)
            mod.scalar_mlp_p.weight.copy_(gates[:, :cp])
            for so3 in (mod.so3_linear_1, mod.so3_linear_2):         # (lmax + 1, out, in): the leading slice
                so3.weight_p.copy_(so3.weight[:, :so3.weight_p.shape[1], :so3.weight_p.shape[2]])
            tied.append(name)
        elif isinstance(mod, EquivariantRMSNormArraySphericalHarmonicsV2) and mod.pseudo_channels > 0 and mod.affine:
            mod.affine_weight_p.copy_(mod.affine_weight[:, :mod.pseudo_channels])
            tied.append(name)
        elif isinstance(mod, TimeFiLM) and mod.pseudo_channels > 0 and not backbone_only:
            last = mod.mlp[-1]                         # rows [bias C | scale C | scale_p Cp]
            for t in (last.weight, last.bias):
                copy_rows(t, t, [(2 * mod.channels, mod.channels, mod.pseudo_channels)])
            tied.append(name)
        elif isinstance(mod, VelocityHead) and mod.head_pseudo and not backbone_only:
            c, cp = mod.sphere_channels, mod.pseudo_channels
            mod.time_scale_p[0].load_state_dict(mod.time_mlp[0].state_dict())
            for t, src in ((mod.time_scale_p[-1].weight, mod.time_mlp[-1].weight),
                           (mod.time_scale_p[-1].bias, mod.time_mlp[-1].bias)):
                copy_rows(t, src, [(0, c, cp)])        # the scale rows of time_mlp
            for layer in mod.layers:
                if isinstance(layer, ParityUMAGate):
                    layer.gate_proj_own_p.weight.copy_(layer.gate_proj.weight[:cp])
                    layer.gate_proj_own_p.bias.copy_(layer.gate_proj.bias[:cp])
                    layer.gate_proj_odd.weight.copy_(layer.gate_proj.weight[:, :cp])
                else:
                    layer.weight_p.copy_(layer.weight[:, :cp, :cp])
            tied.append(name)
    return tied
