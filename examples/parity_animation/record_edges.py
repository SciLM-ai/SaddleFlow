"""Record the real edge-frame tensors of one SaddleFlow network on the Al(100) + adatom slab, for the parity animation.

Input: the Al minimum (examples/Al_adatom/al_triplets.traj, frame 0) with 0.3 A Gaussian noise (fixed seed) on the mobile
atoms within 4 A of the adatom, those atoms flagged, t = 0 (one inference start, as sample.py's ball mode), and its
mirror image (x -> -x, same cell). For blocks 0 and 1, and every edge between the adatom and its four nearest atoms (both
directions and the edges among the four), it saves:

    x_full      node features entering the block's Edgewise (after the norm), for the five atoms
    wigner      the rotation into each edge's frame (bond along z); wigner_inv_env the rotation back times the envelope
    x_msg       the edge-frame message entering conv1 ([src | dst] channels; uma_o3: [O_src, O_dst | P_src, P_dst])
    conv1       conv1's output split by where it comes from:
                  stock / conv_layer_separation: W1 (o, with conv1's m = 0 output) and the quarter-turn i W2 (p)
                  uma_o3: oo, op, po, pp (input kind -> output kind; the m = 0 bias is in oo)
    gating      the gate pre-activations; gated: the gated hidden message (stock / separation: per stream)
    conv2       conv2's output split the same way (stock / separation: V1 and i V2 applied to each gated stream)
    out2        the edge-frame message the network actually uses; lab: rotated back (times the envelope)
    aggregate   the block's Edgewise output for the five atoms (every incoming edge summed)

plus the velocity of every atom (one network evaluation at t = 0) on both structures. Every split is checked against
the network's own output: the parts must add up to it (printed as max |difference|).

    python examples/parity_animation/record_edges.py --model <release dir> --out <file.pt>

Run it from the repository root with the repository on PYTHONPATH (run_record.sh does this). Set
SADDLEFLOW_FUSE_PARITY=0 so the uma_o3 parity copies run eagerly (no torch.compile).
"""

from __future__ import annotations

import argparse
import json
import time
import types
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from fairchem.core.datasets.collaters.simple_collater import data_list_collater
from saddleflow.data.transforms import wrap_positions
from saddleflow.flow.matching import apply_output_projections, build_atomic_data
from saddleflow.models.conv_layer_separation import _m_terms, conv1_split, gate_pair, separated_message
from saddleflow.pretrained import SaddleFlow, _no_tf32

TRAJ = str(Path(__file__).resolve().parents[1] / "Al_adatom" / "al_triplets.traj")
SIGMA, RADIUS, SEED, BLOCKS = 0.3, 4.0, 0, (0, 1)


def mic(d, cell):
    f = d @ np.linalg.inv(cell)
    return (f - np.round(f)) @ cell


def build_structures():
    R = read(TRAJ, 0)
    pos, cell = R.get_positions(), np.asarray(R.cell)
    fixed = np.zeros(len(R), bool)
    fixed[R.constraints[0].index] = True
    ad = int(np.argmax(pos[:, 2]))
    moved = ~fixed & (np.linalg.norm(mic(pos - pos[ad], cell), axis=1) <= RADIUS)
    noise = torch.randn(pos.shape, generator=torch.Generator().manual_seed(SEED)).double().numpy()
    x = wrap_positions(torch.as_tensor(pos + SIGMA * noise * moved[:, None]), torch.as_tensor(cell)).numpy()
    # mirror x -> -x; the cell's lattice must map onto itself
    M = np.diag([-1.0, 1.0, 1.0])
    coeff = (cell @ M) @ np.linalg.inv(cell)
    if not np.allclose(coeff, np.round(coeff), atol=1e-8):
        raise SystemExit(f"the cell's lattice is not invariant under x -> -x:\n{cell}")
    xm = wrap_positions(torch.as_tensor(x @ M), torch.as_tensor(cell)).numpy()
    d = np.linalg.norm(mic(x - x[ad], cell), axis=1)
    d[ad] = np.inf
    five = [ad] + [int(i) for i in np.argsort(d)[:4]]
    return R, cell, fixed, moved, ad, five, x, xm, M


def zeros_bias(fc, n_in, like):
    return fc(like.new_zeros(like.shape[0], n_in))


def conv2_terms(conv, y, bias: bool):
    """fairchem conv2 on y split into V1 y (m = 0 output in it) and i V2 y; without `bias` the m = 0 bias is removed."""
    E = y.shape[0]
    ys = y.split(conv.m_split_sizes, dim=1)
    y0 = ys[0].reshape(E, -1)
    m0 = conv.fc_m0(y0)
    if not bias:
        m0 = m0 - zeros_bias(conv.fc_m0, y0.shape[1], y0)
    v1, iv2 = [m0.reshape(E, -1, conv.m_output_channels)], []
    iv2.append(torch.zeros_like(v1[0]))
    for m in range(1, conv.mmax + 1):
        w1a, w2a, w1b, w2b = _m_terms(conv.so2_m_conv[m - 1], ys[m].reshape(E, 2, -1))
        v1 += [w1a, w1b]
        iv2 += [-w2b, w2a]
    return torch.cat(v1, 1), torch.cat(iv2, 1)


def diff(a, b):
    return float((a - b).abs().max())


def make_recorder(kind, store, five, checks):
    five_t = None

    def forward_chunk(self, x_full, x_original_shape, x_edge, edge_index, wigner, wigner_inv_envelope,
                      node_offset=0, ac_mole_start_idx=0):
        nonlocal five_t
        result = type(self).forward_chunk(self, x_full, x_original_shape, x_edge, edge_index, wigner,
                                          wigner_inv_envelope, node_offset, ac_mole_start_idx)
        if five_t is None:
            five_t = torch.as_tensor(five, device=edge_index.device)
        sel = torch.isin(edge_index[0], five_t) & torch.isin(edge_index[1], five_t)
        sel = torch.nonzero(sel).flatten()
        rec = {"edge_index": edge_index[:, sel], "wigner": wigner[sel], "wigner_inv_env": wigner_inv_envelope[sel],
               "x_full": x_full[five_t], "aggregate": result[five_t]}
        c1, c2, act = self.so2_conv_1, self.so2_conv_2, self.act
        if kind in ("stock", "separation"):
            x_msg = self.backend.node_to_edge_wigner_permute(x_full, edge_index, wigner)
            o, p, gating = conv1_split(c1, x_msg, x_edge)
            go, gp = gate_pair(act, gating, o, p)
            v1o, iv2o = conv2_terms(c2, go, bias=True)
            v1p, iv2p = conv2_terms(c2, gp, bias=False)
            if kind == "stock":
                out1, g1 = c1(x_msg, x_edge)
                out2 = c2(act(g1, out1))
                checks.append(("conv1 o + p", diff(o + p, out1)))
                checks.append(("gate", diff(go + gp, act(g1, out1))))
                checks.append(("conv2 four terms", diff(v1o + iv2o + v1p + iv2p, out2)))
            else:
                out2 = separated_message(self, x_msg, x_edge)
                checks.append(("conv2 V1 o + i V2 p", diff(v1o + iv2p, out2)))
            rec.update(x_msg=x_msg[sel], conv1={"W1": o[sel], "iW2": p[sel]}, gating=gating[sel],
                       gated={"W1": go[sel], "iW2": gp[sel]},
                       conv2={"V1_on_W1": v1o[sel], "iV2_on_W1": iv2o[sel], "V1_on_iW2": v1p[sel],
                              "iV2_on_iW2": iv2p[sel]})
        else:  # uma_o3
            from saddleflow.models.uma_o3.escn_md_block import _gather_parity_message
            x_msg = torch.bmm(wigner, _gather_parity_message.eager(x_full, edge_index, self.sphere_channels))
            ci, h = c1.sphere_channels, c1.m_output_channels
            out1, g1 = c1(x_msg, x_edge)
            fo = c1(torch.cat((x_msg[..., :ci], torch.zeros_like(x_msg[..., ci:])), -1), x_edge)[0]
            fp = c1(torch.cat((torch.zeros_like(x_msg[..., :ci]), x_msg[..., ci:]), -1), x_edge)[0]
            f0 = c1(torch.zeros_like(x_msg), x_edge)[0]
            conv1 = {"oo": fo[..., :h], "op": fo[..., h:], "po": (fp - f0)[..., :h], "pp": (fp - f0)[..., h:]}
            checks.append(("conv1 ordinary parts", diff(conv1["oo"] + conv1["po"], out1[..., :h])))
            checks.append(("conv1 pseudo parts", diff(conv1["op"] + conv1["pp"], out1[..., h:])))
            gated = act(g1, out1)
            ci2, h2 = c2.sphere_channels, c2.m_output_channels
            out2 = c2(gated)
            fo = c2(torch.cat((gated[..., :ci2], torch.zeros_like(gated[..., ci2:])), -1))
            fp = c2(torch.cat((torch.zeros_like(gated[..., :ci2]), gated[..., ci2:]), -1))
            f0 = c2(torch.zeros_like(gated))
            conv2 = {"oo": fo[..., :h2], "op": fo[..., h2:], "po": (fp - f0)[..., :h2], "pp": (fp - f0)[..., h2:]}
            checks.append(("conv2 ordinary parts", diff(conv2["oo"] + conv2["po"], out2[..., :h2])))
            checks.append(("conv2 pseudo parts", diff(conv2["op"] + conv2["pp"], out2[..., h2:])))
            rec.update(x_msg=x_msg[sel], conv1={k: v[sel] for k, v in conv1.items()}, gating=g1[sel],
                       gated=gated[sel], conv2={k: v[sel] for k, v in conv2.items()})
        rec["out2"] = out2[sel]
        lab = torch.bmm(wigner_inv_envelope[sel], out2[sel])
        rec["lab"] = lab
        # the selected edges' rotated-back messages must be what the network scatters to the five atoms
        full_lab = torch.bmm(wigner_inv_envelope, out2)
        agg = torch.zeros_like(result).index_add_(0, edge_index[1] - node_offset, full_lab)
        checks.append(("aggregate from recorded messages", diff(agg[five_t], result[five_t])))
        store.append(rec)
        return result

    return forward_chunk


def to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu(v) for v in obj]
    return obj


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t0 = time.time()
    R, cell, fixed, moved, ad, five, x, xm, M = build_structures()
    model = SaddleFlow.from_pretrained(a.model, device="cuda")
    raw = model.backbone.backbone
    kind = "uma_o3" if getattr(raw, "pseudo_channels", 0) > 0 else (
        "separation" if model.mode == "conv_layer_separation" else "stock")
    print(f"[record] {kind}: {a.model}  loaded in {time.time() - t0:.0f} s; adatom {ad}, five atoms {five}, "
          f"{int(moved.sum())} atoms noised and flagged", flush=True)

    results, checks = {}, []
    for name, xs in (("original", x), ("mirror", xm)):
        stores = {b: [] for b in BLOCKS}
        for b in BLOCKS:
            ew = raw.blocks[b].edge_wise
            ew.activation_checkpoint_chunk_size = None
            ew.forward_chunk = types.MethodType(make_recorder(kind, stores[b], five, checks), ew)
        at = R.copy()
        at.set_positions(xs, apply_constraint=False)
        rec = model._record(at, "oc20")
        flag = torch.as_tensor(moved).float().cuda()
        data = [build_atomic_data(torch.as_tensor(xs, dtype=torch.float32), rec["Z"], rec["cell"], rec["task_name"],
                                  rec["charge"], rec["spin"], rec["fixed"])]
        with torch.no_grad(), _no_tf32():
            batch = data_list_collater(data, otf_graph=True).cuda()
            t = torch.zeros(1, device="cuda")
            emb = model.backbone(batch, t, batch.batch, flag=flag)
            v = model.velocity_head(emb["node_embedding"], t, batch.batch, x_pseudo=emb.get("node_embedding_pseudo"))
            v = apply_output_projections(v, rec["fixed"].cuda(), batch.batch, 1)
        for b in BLOCKS:
            del raw.blocks[b].edge_wise.forward_chunk
        results[name] = {"positions": torch.as_tensor(xs), "velocity": v.cpu(),
                         "blocks": {b: to_cpu(stores[b][0]) for b in BLOCKS}}
        if "node_embedding_pseudo" in emb:
            results[name]["pseudo_node_embedding_five"] = emb["node_embedding_pseudo"][five].cpu()

    v, vm = results["original"]["velocity"].double(), results["mirror"]["velocity"].double()
    mob = torch.as_tensor(~fixed)
    err = float((vm[mob] - v[mob] @ torch.as_tensor(M)).norm() / v[mob].norm())
    worst = max(c[1] for c in checks)
    print(f"[record] splits add up: largest |difference| {worst:.2e} over {len(checks)} checks "
          f"({', '.join(sorted({c[0] for c in checks}))})")
    print(f"[record] mirror test: |v(mirror) - mirror(v)| / |v| = {err:.2e} over the mobile atoms")
    torch.save({"kind": kind, "model": a.model, "traj": TRAJ, "sigma": SIGMA, "radius": RADIUS, "seed": SEED,
                "cell": torch.as_tensor(cell), "numbers": torch.as_tensor(R.numbers), "fixed": torch.as_tensor(fixed),
                "flag": torch.as_tensor(moved), "adatom": ad, "five": five, "mirror": torch.as_tensor(M),
                "mirror_error": err, "split_checks": checks, "results": results}, a.out)
    print(f"[record] wrote {a.out}  ({time.time() - t0:.0f} s)")
    print(json.dumps({"kind": kind, "mirror_error": err, "largest_split_difference": worst}))


if __name__ == "__main__":
    main()
