"""The parity animation as one continuous panel, from record_edges.py's three files (stock, v1 conv_layer_separation,
v2 uma_o3), block 0, edge 356 -> 384 (neighbour -> adatom):

    slab -> zoom onto the edge's two atoms -> their l = 0 value and l = 1 arrow (one channel) -> rotate until the bond
    is vertical -> look down the bond -> split into stock | v1 | v2 -> conv1: the W1 arrow, then the W2 arrow (seen
    turning its quarter); stock adds them, v1 keeps two streams, v2 puts the turned one in a pseudo channel -> the gate
    (lengths only) -> conv2: stock transforms the gated sum, v1 drops the one-turn paths and v2 builds ordinary
    and pseudo outputs ->
    mirror test on the five atoms' velocities.

Feature arrows show recorded contributions after the weights act on the inputs. The shared
opening shows stock (the three networks' block-0 inputs agree in 120 of 128 channels). Each network's bond frame has its
own arbitrary roll about the bond (UMA's choice per run); every 2D view is turned back to stock's roll, which every step
commutes with.

    python examples/parity_animation/render_panel.py --data-dir <dir with edges_*.pt> [--fps 20]

Writes <data-dir>/render/parity_panel.{mp4,gif}, two PDF stills (after conv2, end) and panel_checks.txt. FFMPEG: the
ffmpeg binary. Uses render_parity.py's loading, channel choice and self-checks.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_parity as rp  # noqa: E402

A, B, M0 = rp.A_L1, rp.B_L1, rp.M0_L1
W, H, DPI = 19.2, 10.8, 100
NAMES = {"stock": "stock UMA", "separation": "v1: conv_layer_separation", "uma_o3": "v2: uma_o3"}
C_IN, C_W1, C_W2, C_TWO, C_PS, C_OUT, C_MIR = "#2ca02c", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#111111", "#ff7f0e"
C_ADATOM, C_NEIGH, C_SLAB = "#d62728", "#1f77b4", "#9a9a9a"
SLOTS = [[0.005 + 0.333 * i, 0.02, 0.323, 0.9] for i in range(3)]
SINGLE = [0.2, 0.02, 0.6, 0.90]

# Timeline (seconds): each stage starts where the previous ends.
STAGES = [("slab", 3.5), ("zoom", 3.5), ("features", 3.0), ("rotate", 4.0), ("look_down", 2.5), ("split", 2.5),
          ("conv1", 24.0), ("gate", 3.0), ("conv2", 48.0), ("mirror", 11.0)]
END_HOLDS = {"look_down": 2.0, "conv2": 2.0}


def rot2(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


QUARTER = rot2(np.pi / 2)


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def seg(p, a, b):
    """Progress 0..1 within [a, b] of a stage's own 0..1 progress."""
    return ease((p - a) / (b - a))


def arrow(ax, xy0, v, color, lw=3.0, alpha=1.0, ls="-", label=None, offset=(5, 5), head=22):
    length = np.linalg.norm(v)
    if length < 1e-9 or alpha <= 0:
        return
    # In the small calculation circles a fixed-size annotation head can hide
    # the whole shaft. Size the head in data coordinates and land at the true tip.
    if head <= 14 and label is None:
        ax.arrow(*xy0, *v, width=min(0.027, 0.15 * length), head_width=min(0.087, 0.42 * length),
                 head_length=min(0.105, 0.43 * length), length_includes_head=True, lw=0,
                 color=color, alpha=alpha, zorder=3)
        return
    ax.annotate("", xy=(xy0[0] + v[0], xy0[1] + v[1]), xytext=tuple(xy0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, alpha=float(alpha), mutation_scale=head))
    if label:
        ax.annotate(label, xy=np.asarray(xy0) + v, xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] >= 0 else "right", va="bottom" if offset[1] >= 0 else "top",
                    color=color, fontsize=15, alpha=float(alpha))


def arrow3(ax, p, v, color, lw=3.0, alpha=1.0):
    if np.linalg.norm(v) > 1e-9 and alpha > 0:
        ax.quiver(*p, *v, color=color, lw=lw, alpha=float(alpha), arrow_length_ratio=0.2)


def lab_axes(ax, rotation, middle, half, zoom):
    """A corner triad with the same projected directions as the lab axes in the scene."""
    points = np.vstack([middle, middle + half * rotation.T])
    x, y, _ = proj3d.proj_transform(*points.T, ax.get_proj())
    directions = np.column_stack((x[1:] - x[0], y[1:] - y[0]))
    directions *= (0.12 - 0.05 * zoom) / np.linalg.norm(directions, axis=1).max()
    origin = np.array([0.02, 0.18])
    for name, delta in zip("xyz", directions):
        tip = origin + delta
        ax.annotate("", xy=tip, xytext=origin, xycoords=ax.transAxes,
                    arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.7, mutation_scale=12, shrinkA=0, shrinkB=0))
        ax.text2D(*(tip + 0.013 * delta / max(np.linalg.norm(delta), 1e-6)), name, transform=ax.transAxes,
                  ha="center", va="center", color="#444", fontsize=15 - 2 * zoom)


def ring(ax, c, r, alpha=1.0):
    ax.add_patch(plt.Circle(c, r, fill=False, color="#cfcfcf", lw=1.2, alpha=alpha))


def equation(ax, lines, alpha=1.0, fontsize=21, y=0):
    ax.text(0, y, "\n".join(lines), ha="center", va="center", fontsize=fontsize,
            linespacing=1.25, color=C_OUT, alpha=float(alpha), zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=1, pad=2))


def deliver_sum(ax, sources, destination, parts, result, progress, label, color=C_OUT, head=22):
    """Carry copies from their calculation circles, lay them tip-to-tail, then trace their sum."""
    tail = np.zeros(2)
    for j, ((v, col), source) in enumerate(zip(parts, sources)):
        move = seg(progress, 0.22 * j, 0.32 + 0.22 * j)
        if move > 0:
            start = np.asarray(source)
            at = start + move * (destination + tail - start)
            arrow(ax, at, v, col, alpha=1 - seg(progress, 0.89, 1), head=head)
        tail += v
    trace = seg(progress, 0.62, 0.89)
    arrow(ax, destination, result * trace, color, lw=4, alpha=trace, label=label, head=head)


def scale_text(ax, s, alpha=1.0, three_d=False):
    if alpha <= 0:
        return
    kw = dict(transform=ax.transAxes, fontsize=11, color="#888", ha="right", va="bottom", alpha=float(alpha))
    (ax.text2D if three_d else ax.text)(0.98, 0.01, f"arrows x{s:.3g}", **kw)


class Panel:
    """Per-network values in the shared drawing frame (stock's bond frame: x = a, y = b, z = along the bond)."""

    def __init__(self, n, ctx, R0):
        self.n, self.kind = n, n.kind
        e, c, c1, c2 = n.e, n.ch_in, n.ch1[0], n.ch2[0]
        self.c, self.c1, self.c2 = c, c1, c2
        R = ctx["R"][n.kind]
        Rz = R @ R0.T                                   # this network's roll relative to stock's, about the bond
        assert np.abs(Rz[2] - [0, 0, 1]).max() < 1e-5, "networks' bond frames differ by more than a roll"
        self.roll = np.arctan2(Rz[1, 0], Rz[0, 0])
        unroll = rot2(-self.roll)
        f2 = lambda x, ch: unroll @ rp.ab(x, e, ch)    # an m = 1, l = 1 arrow in stock's roll
        xm = n.blk["x_msg"]
        self.inp = [f2(xm, c), f2(xm, 128 + c)]         # source and target atom's channel c
        w1, w2 = rp.conv1_parts(n, e)
        self.w1, self.w2 = f2(w1, c1), f2(w2, c1)       # w2 is the W2 part after its quarter-turn
        g = n.blk["gated"]
        g1, g2 = (g[..., :128], g[..., 128:]) if n.o3 else (g["W1"], g["iW2"])
        self.g1, self.g2 = f2(g1, c1), f2(g2, c1)
        # Each arrow carries its own equation term, colour, and number of Conv2 quarter-turns.
        t = {nm: f2(x, c2) for nm, x, keep in rp.conv2_terms(n) if keep}
        self.ps_out = None
        if n.o3:
            self.terms = [(t["oo"], C_W1, 0, r"V_1^{o\to o}(W_1x)"),
                          (t["po"], C_TWO, 1, r"iV_2^{p\to o}(iW_2x)")]
            op, pp = n.blk["conv2"]["op"], n.blk["conv2"]["pp"]
            ps = op + pp
            self.cp = int(np.argmax([np.linalg.norm(rp.ab(ps, e, k)) for k in range(ps.shape[2])]))
            self.ps_out = f2(ps, self.cp)
            self.ps_parts = [(f2(op, self.cp), C_W2, 1, r"iV_2^{o\to p}(W_1x)"),
                             (f2(pp, self.cp), C_PS, 0, r"V_1^{p\to p}(iW_2x)")]
            assert np.allclose(sum(v for v, *_ in self.ps_parts), self.ps_out, atol=1e-6)
        elif self.kind == "stock":
            # Conv2 acts on one gated hidden tensor. Recover its two branches by linearity
            # from the recorder's four diagnostic terms (the panel shows only m = 1).
            self.terms = [(t["V1_on_W1"] + t["V1_on_iW2"], C_W1, 0, r"V_1(W_1+iW_2)x"),
                          (t["iV2_on_W1"] + t["iV2_on_iW2"], C_W2, 1, r"iV_2(W_1+iW_2)x")]
        else:
            self.terms = [(t["V1_on_W1"], C_W1, 0, r"V_1(W_1x)"),
                          (t["iV2_on_iW2"], C_TWO, 1, r"iV_2(iW_2x)")]
        self.out2 = f2(n.blk["out2"], c2)
        o3d = n.blk["out2"][e][[A, B, M0], c2]
        self.out3 = np.r_[unroll @ o3d[:2], o3d[2]]     # stock-roll drawing frame (a, b, along bond)
        self.env = ctx["env"][n.kind]
        self.agg = n.blk["aggregate"][n.five.index(n.dst), rp.L1_LAB, c2]
        self.lab_this = n.blk["lab"][e, rp.L1_LAB, c2]
        # self-checks: the unrolled pieces still add up; rotating back gives the recorded lab message
        kept = sum(a for a, *_ in self.terms)
        rp.log(f"[panel] {n.kind}: roll {np.degrees(self.roll):+.1f} deg; conv2 kept terms vs out2 (ch {c2}) "
               f"{np.abs(kept - self.out2).max() / np.linalg.norm(self.out2):.1e}; env R0^T out2 vs lab "
               f"{np.abs(self.env * R0.T @ self.out3 - self.lab_this).max() / np.linalg.norm(self.lab_this):.1e}")
        assert np.abs(kept - self.out2).max() < 1e-4 * np.linalg.norm(self.out2)
        assert np.abs(self.env * R0.T @ self.out3 - self.lab_this).max() < 1e-4 * np.linalg.norm(self.lab_this)
        # mirror test
        M = n.d["mirror"].double().numpy()
        assert np.allclose(M, np.diag([-1.0, 1, 1]))
        v = n.r["original"]["velocity"].double().numpy()[n.five]
        vm = n.r["mirror"]["velocity"].double().numpy()[n.five]
        pm = n.r["mirror"]["positions"].double().numpy()
        self.rel5 = rp.mic(n.pos[n.five] - n.pos[n.adatom], n.cell)
        self.rel5m = rp.mic(pm[n.five] - pm[n.adatom], n.cell)
        self.v, self.vm, self.mirror_error = v, vm, n.d["mirror_error"]


def build(data_dir, out, fps, ffmpeg):
    nets, ctx = rp.load(data_dir)
    n0 = nets[0]
    R0 = ctx["R"][n0.kind]
    P = [Panel(n, ctx, R0) for n in nets]
    e, src, dst, c = n0.e, n0.src, n0.dst, n0.ch_in
    rel = rp.mic(n0.pos - n0.pos[dst], n0.cell)       # the slab, centred on the adatom
    slab_mid = 0.5 * (rel.min(axis=0) + rel.max(axis=0))
    fixed = n0.d["fixed"].numpy().astype(bool)
    k_src, k_dst = n0.five.index(src), n0.five.index(dst)
    xf = n0.blk["x_full"]
    l0 = {src: xf[k_src, 0, c], dst: xf[k_dst, 0, c]}
    l1 = {src: xf[k_src, rp.L1_LAB, c], dst: xf[k_dst, rp.L1_LAB, c]}
    rp.log(f"[panel] opening (stock), channel {c}: l=0 {src} {l0[src]:+.3f}, {dst} {l0[dst]:+.3f}; "
           f"l=1 {src} {np.round(l1[src], 3)}, {dst} {np.round(l1[dst], 3)}")
    s_feat = 1.4 / max(np.linalg.norm(v) for v in l1.values())
    s_in = 0.9 / max(np.linalg.norm(v) for p in P for v in p.inp)
    s_c1 = 0.9 / max(max(np.linalg.norm(p.w1), np.linalg.norm(p.w2), np.linalg.norm(p.w1 + p.w2)) for p in P)
    s_c2 = 0.9 / max(max([np.linalg.norm(a) for a, _, _, _ in p.terms] + [np.linalg.norm(p.out2)]) for p in P)
    s_ps = 0.9 / max(np.linalg.norm(p.ps_out) for p in P if p.ps_out is not None)
    s_vel = 1.5 / max(np.abs(p.v).max() for p in P)
    rp.log(f"[panel] scales: features {s_feat:.3g}, inputs {s_in:.3g}, conv1 and gate {s_c1:.3g}, conv2 {s_c2:.3g}, "
           f"v2 pseudo out {s_ps:.3g}, velocity {s_vel:.3g}")
    for p in P:
        rp.log(f"[panel] {p.kind}: conv1 ch {p.c1}: W1 {np.round(p.w1, 3)}, W2 (turned) {np.round(p.w2, 3)}; gated "
               f"{np.round(p.g1, 3)}, {np.round(p.g2, 3)}; conv2 ch {p.c2}: terms "
               + ", ".join(f"{term} {np.round(a, 3)}" for a, _, _, term in p.terms)
               + f"; out2 {np.round(p.out2, 3)}; adatom update {np.round(p.agg, 3)}; mirror error {p.mirror_error:.2e}")

    fig = plt.figure(figsize=(W, H))
    heading = fig.text(0.5, 0.983, "", fontsize=23, weight="bold", ha="center", va="top")
    headings = {
        "slab": "Viewing the entire Al structure",
        "zoom": f"Zooming in on atoms {src} and {dst}",
        "features": f"Channel {c} features · ℓ = 0 scalars and ℓ = 1 vectors",
        "rotate": "Aligning the bond with the local z axis",
        "look_down": "Looking down the bond axis",
        "split": "Viewing the bond-frame input x for each network",
        "conv1": "SO(2) Conv1 · Mixing the input features",
        "gate": "The gate rescales each Conv1 channel",
        "conv2": "SO(2) Conv2 · Edge message",
        "mirror": "Comparing velocities under reflection",
    }
    ax_open = fig.add_axes(SINGLE, projection="3d")
    ax2 = [fig.add_axes(s) for s in SLOTS]
    ax_open.set_axis_off()
    slerp_open = Slerp([0, 1], Rotation.from_matrix([np.eye(3), R0]))
    starts, t0 = {}, 0.0
    for name, dur in STAGES:
        starts[name] = (t0, dur)
        t0 += dur + END_HOLDS.get(name, 0.0)
    n_frames = int(round(t0 * fps))
    still_frames = {int(round(starts["mirror"][0] * fps)) - 1: out / "parity_panel_conv2.pdf",
                    n_frames - 1: out / "parity_panel_end.pdf"}

    def show(which):
        ax_open.set_visible(which == "open")
        for a in ax2:
            a.set_visible(which == "2d")

    def setup2(ax, lim=(-1.5, 1.5, -2.55, 2.55)):
        ax.clear()
        ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect("equal"); ax.axis("off")

    def title(ax, p, alpha=1.0):
        ax.set_title(NAMES[p.kind], fontsize=17, alpha=float(alpha), pad=2)

    # ---------------------------------------------------------------- opening: one network, 3D
    def opening(stage, q):
        show("open")
        ax = ax_open
        ax.clear(); ax.set_axis_off()
        R = slerp_open(seg(q, 0, 1) if stage == "rotate" else (1.0 if stage == "look_down" else 0.0)).as_matrix()
        zoom = {"slab": 0.0, "zoom": seg(q, 0, 1)}.get(stage, 1.0)
        fade = 1 - zoom
        others = np.ones(len(rel), bool); others[[src, dst]] = False
        if fade > 0.02:
            pts = rel[others] @ R.T
            ax.scatter(*pts[~fixed[others]].T, s=60, c=C_SLAB, alpha=0.45 * fade, depthshade=False)
            ax.scatter(*pts[fixed[others]].T, s=40, c=C_SLAB, alpha=0.18 * fade, depthshade=False)
        pr = {a: R @ rel[a] for a in (src, dst)}
        ax.plot(*np.array([pr[src], pr[dst]]).T, color="#777", lw=4, alpha=zoom)
        for a, col in ((src, C_NEIGH), (dst, C_ADATOM)):
            ax.scatter(*pr[a], s=180 + 520 * zoom, c=col, depthshade=False, edgecolors="k")
        mid = (1 - zoom) * slab_mid + zoom * (pr[src] + pr[dst]) / 2
        half = 11 * (1 - zoom) + 2.4 * zoom
        ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half)
        ax.set_zlim(mid[2] - half * 0.75, mid[2] + half * 0.75)
        if stage in ("features", "rotate", "look_down"):
            g = seg(q, 0, 0.6) if stage == "features" else 1.0
            for a in (src, dst):
                arrow3(ax, pr[a], R @ l1[a] * s_feat * g, C_IN, lw=4)
            scale_text(ax, s_feat, alpha=g, three_d=True)
        if stage == "slab":
            ax.view_init(elev=28, azim=-60 + 25 * q)
        elif stage == "zoom":
            ax.view_init(elev=28 - 6 * zoom, azim=-35)
        elif stage == "look_down":                     # ends looking straight down the bond: x = a right, y = b up
            k = seg(q, 0, 1)
            ax.view_init(elev=22 + 68 * k, azim=-35 - 55 * k)
        else:
            ax.view_init(elev=22, azim=-35)
        lab_axes(ax, R, mid, half, zoom)
        if stage in ("features", "rotate", "look_down"):
            for a, side in ((src, -1), (dst, 1)):
                x, y, _ = proj3d.proj_transform(*pr[a], ax.get_proj())
                ax.annotate(f"{l0[a]:+.3f}", (x, y), xytext=(side * 22, 11), textcoords="offset points",
                            ha="right" if side < 0 else "left", fontsize=16, alpha=g)

    # ---------------------------------------------------------------- down the bond: 2D, the split
    def inputs(ax, p, alpha, centre=(0, 0)):
        ring(ax, centre, 1.0, alpha)
        for v, a in zip(p.inp, (1.0, 0.55)):
            arrow(ax, centre, v * s_in, C_IN, alpha=alpha * a)

    def split(q):
        show("2d")
        k = seg(q, 0, 1)
        for i, (ax, p) in enumerate(zip(ax2, P)):
            if i == 0:
                pos = [a + (b - a) * k for a, b in zip(SINGLE, SLOTS[0])]
                ax.set_position(pos)
            setup2(ax)
            if i == 0 or k > 0:
                inputs(ax, p, 1.0 if i == 0 else k)
                title(ax, p, k)
        scale_text(ax2[2], s_in, alpha=k)

    TOP, BOT = (0, 1.3), (0, -1.3)

    def columns(stage_progress):
        """Only the active model advances. Earlier outputs and later inputs stay on screen."""
        cursor = stage_progress * len(P)
        active = min(int(cursor), len(P) - 1)
        for j, (ax, p) in enumerate(zip(ax2, P)):
            ax.set_position(SLOTS[j])
            setup2(ax)
            title(ax, p)
            ax.title.set_fontweight("bold" if j == active else "normal")
            yield ax, p, float(np.clip(cursor - j, 0, 1))

    def conv1(stage_progress):
        show("2d")
        for ax, p, q in columns(stage_progress):
            top = (0, TOP[1] * seg(q, 0, 0.10))
            inputs(ax, p, 1 - seg(q, 0.10, 0.36), top)
            if q == 0:
                continue
            stock = p.kind == "stock"
            ring(ax, top, 1.0, seg(q, 0.10, 0.36))
            merge = np.clip((q - 0.61) / 0.35, 0, 1) if stock else 0.0
            branches = 1 - seg(merge, 0.89, 1.0)
            ring(ax, BOT, 1.0, seg(q, 0.30, 0.42) * branches)
            w1, w2 = p.w1 * s_c1, p.w2 * s_c1
            turn = seg(q, 0.43, 0.60)
            w2_now = rot2(np.pi / 2 * turn) @ QUARTER.T @ w2
            second_color = C_PS if p.n.o3 else C_W2
            arrow(ax, top, w1 * seg(q, 0.10, 0.28), C_W1, alpha=branches, label=r"$W_1x$", offset=(5, -8))
            second_label = r"$iW_2x$" if turn == 1 else r"$W_2x$"
            arrow(ax, BOT, w2_now, second_color, alpha=seg(q, 0.30, 0.42) * branches, label=second_label)
            lines = [r"$W_1x,\qquad iW_2x$"]
            if stock and q >= 0.61:
                deliver_sum(ax, (TOP, BOT), np.asarray(TOP), [(w1, C_W1), (w2, C_W2)],
                            (p.w1 + p.w2) * s_c1, merge, "Conv1 output")
                lines = [r"$W_1x+iW_2x=(W_1+iW_2)x$"]
            equation(ax, lines, seg(q, 0.10, 0.20))
            scale_text(ax, s_c1)

    def stream_arrows(ax, p, k_gate, alpha=1.0):
        """conv1's output arrows, gated by k_gate (0: before the gate, 1: after)."""
        if p.kind == "stock":
            v = (p.w1 + p.w2) * (1 - k_gate) + (p.g1 + p.g2) * k_gate
            ring(ax, TOP, 1.0, alpha)
            arrow(ax, TOP, v * s_c1, C_OUT, lw=4, alpha=alpha, label="Conv1 output")
        else:
            ring(ax, TOP, 1.0, alpha); ring(ax, BOT, 1.0, alpha)
            arrow(ax, TOP, (p.w1 * (1 - k_gate) + p.g1 * k_gate) * s_c1, C_W1, alpha=alpha,
                  label=r"$W_1x$", offset=(5, -8))
            arrow(ax, BOT, (p.w2 * (1 - k_gate) + p.g2 * k_gate) * s_c1, C_PS if p.kind == "uma_o3" else C_W2,
                  alpha=alpha, label=r"$iW_2x$ (pseudo)" if p.n.o3 else r"$iW_2x$")

    def gate(q):
        show("2d")
        k = seg(q, 0.1, 0.8)
        for ax, p in zip(ax2, P):
            setup2(ax); title(ax, p)
            stream_arrows(ax, p, k)
        scale_text(ax2[2], s_c1)

    # During Conv2, keep the gated sources at left, individual weights' results in
    # the middle, and their sums at right. Every connector carries a real network term.
    radius = 0.48
    source_x, output_x = -1.10, 1.10
    gated_vectors = [v for p in P for v in ((p.g1 + p.g2,) if p.kind == "stock" else (p.g1, p.g2))]
    # Centre each finished arrow across the diameter. All models share the
    # same ordinary scale, including while copies assemble tip-to-tail.
    source_scale = 1.8 * radius / max(np.linalg.norm(v) for v in gated_vectors)
    ordinary_scale = 2 * radius * s_c2
    pseudo_scale = 2 * radius * s_ps

    def circle_label(ax, at, text, alpha, color=C_OUT, r=radius, inset=0.0):
        ax.text(at[0], at[1] - r - 0.035 + inset, text, ha="center", va="top",
                fontsize=15, alpha=alpha, color=color, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=alpha, pad=0.8))

    def connect(ax, start, end, progress, color):
        # Thin lines stop at the circle rims, separate from the measured feature arrows.
        direction = (end - start) / np.linalg.norm(end - start)
        a, b = start + radius * direction, end - radius * direction
        tip = a + progress * (b - a)
        ax.plot([a[0], tip[0]], [a[1], tip[1]], color=color, alpha=0.48, lw=1.5, zorder=0)

    def output_sum(ax, sources, work, destination, terms, result, scale, q, name, color):
        if q <= 0:
            return
        for j, ((v, col, turns, term), source, at) in enumerate(zip(terms, sources, work)):
            start = 0.19 * j
            connect(ax, source, at, seg(q, start, start + 0.085), col)
            visible = seg(q, start + 0.025, start + 0.11)
            ring(ax, at, radius, visible)
            mix = seg(q, start + 0.085, start + 0.18)
            turn = seg(q, start + 0.18, start + 0.27)
            now = rot2(-np.pi / 2 * turns * (1 - turn)) @ v
            vector = now * mix * scale
            arrow(ax, at - vector / 2, vector, col, lw=2.5, head=13)
            # Give the two v2 equations room below the inner upper circle.
            inset = 0.20 if color == C_PS and j == 0 else 0.0
            circle_label(ax, at, "$" + term + "$", visible, col, inset=inset)
        join = np.clip((q - 0.48) / 0.44, 0, 1)
        if join > 0:
            ring(ax, destination, radius, seg(join, 0, 0.16))
            for j, at in enumerate(work):
                connect(ax, at, destination, seg(join, 0.22 * j, 0.32 + 0.22 * j), terms[j][1])
            parts = [(v * scale, col) for v, col, _, _ in terms]
            tails = [at - v / 2 for at, (v, _) in zip(work, parts)]
            deliver_sum(ax, tails, destination - result * scale / 2, parts, result * scale, join, None, color, head=14)
            output_label = "$" + name + "$"
            if color == C_PS:
                output_label += "\nto pseudo channels"
            circle_label(ax, destination, output_label, seg(join, 0.6, 0.88), color)
        return "$" + name + "=" + "+".join(term for _, _, _, term in terms) + "$"

    def conv2(stage_progress):
        show("2d")
        for ax, p, q in columns(stage_progress):
            if q == 0:
                stream_arrows(ax, p, 1.0)
                continue
            ax.set_xlim(-1.61, 1.61)
            shrink = seg(q, 0, 0.10)
            r = 1 - (1 - radius) * shrink
            for x, text in [(source_x, "Gated input"), (0, "Conv2 terms"), (output_x, "Sum")]:
                ax.text(x, 2.46, text, ha="center", va="center", fontsize=15, color="#555", alpha=shrink)
            stock = p.kind == "stock"
            hidden = ([(TOP, p.g1 + p.g2, C_OUT, r"$(W_1+iW_2)x$")] if stock else
                      [(TOP, p.g1, C_W1, r"$W_1x$"), (BOT, p.g2, C_PS if p.n.o3 else C_W2, r"$iW_2x$")])
            sources = []
            for pos, v, col, text in hidden:
                at = np.array([source_x * shrink, pos[1]])
                sources.append(at)
                ring(ax, at, r)
                vector = v * ((1 - shrink) * s_c1 + shrink * source_scale)
                arrow(ax, at - shrink * vector / 2, vector, col,
                      lw=2.5, head=13 + 9 * (1 - shrink))
                if shrink > 0:
                    caption = text
                    if p.n.o3:
                        caption = ("Ordinary (o)" if pos == TOP else "Pseudo (p)") + "\n" + text
                    circle_label(ax, at, caption, shrink, col, r)
            if shrink < 1:
                continue
            if stock:
                sources = sources * 2
            elapsed = (q - 0.10) / 0.90
            ordinary_q = min(elapsed * 2, 1) if p.n.o3 else elapsed
            # In v2 both weights reading the top input sit on the top row, and
            # both reading the bottom input on the bottom row.
            dy = 0.58 if p.n.o3 else 0.0
            work = np.array([[0, TOP[1] + dy], [0, BOT[1] + dy]])
            name = r"y_{\rm vec}" if p.n.o3 else "y"
            ordinary = output_sum(ax, sources, work, np.array([output_x, TOP[1]]), p.terms, p.out2,
                                  ordinary_scale, ordinary_q, name, C_OUT)
            if ordinary:
                alpha = 1 - 0.5 * seg(ordinary_q, 0.92, 1.0) if p.n.o3 else 1.0
                equation(ax, [ordinary], alpha, fontsize=18, y=0.115 if p.n.o3 else 0)
            if p.n.o3 and elapsed > 0.50:
                work = np.array([[0, TOP[1] - dy], [0, BOT[1] - dy]])
                pseudo = output_sum(ax, sources, work, np.array([output_x, BOT[1]]), p.ps_parts, p.ps_out,
                                    pseudo_scale, 2 * elapsed - 1, r"y_{\rm pseudo}", C_PS)
                equation(ax, [pseudo], fontsize=18, y=-0.115)
            scales = f"input ×{source_scale:.3g}    ordinary ×{ordinary_scale:.3g}"
            if p.n.o3 and elapsed > 0.50:
                scales += f"    pseudo ×{pseudo_scale:.3g}"
            ax.text(0.5, 0.0, scales,
                    transform=ax.transAxes, ha="center", va="top", fontsize=11, color="#888")

    # ---------------------------------------------------------------- mirror test
    def mirror(q):
        show("2d")
        k_v = seg(q, 0.0, 0.12)
        k_m = seg(q, 0.15, 0.27)
        k_flip = seg(q, 0.32, 0.62)
        k_err = seg(q, 0.68, 0.8)
        flip = np.array([1 - 2 * k_flip, 1, 1])
        for ax, p in zip(ax2, P):
            setup2(ax, (-4.0, 4.0, -6.2, 6.2))
            title(ax, p)
            ax.axvline(0, color="#ddd", lw=1, ls="--", alpha=k_m)
            for i, a in enumerate(p.n.five):
                big = a == p.n.adatom
                ax.scatter(*p.rel5[i, :2], s=420 if big else 300, c=C_ADATOM if big else C_NEIGH, edgecolors="k",
                           zorder=3, alpha=0.85)
                arrow(ax, p.rel5[i, :2], p.v[i, :2] * s_vel * k_v, C_W1, lw=3.5)
                if k_m > 0:
                    pm = p.rel5m[i] * flip
                    ax.scatter(*pm[:2], s=420 if big else 300, facecolors="none", edgecolors=C_MIR, lw=2.5, zorder=4,
                               alpha=k_m)
                    arrow(ax, pm[:2], (p.vm[i] * flip)[:2] * s_vel, C_MIR, lw=3, ls="--", alpha=k_m)
            if k_err > 0:
                ok = p.mirror_error < 1e-3
                ax.text(0, -5.4, f"{p.mirror_error:.1e}", ha="center", fontsize=30, weight="bold",
                        color="#1a7f1a" if ok else "#c00000", alpha=k_err)
        scale_text(ax2[2], s_vel)

    def update(f):
        t = f / fps
        name = next(nm for nm in reversed(starts) if t >= starts[nm][0])
        start, duration = starts[name]
        q = min((t - start) / duration, 1.0)
        heading.set_text(headings[name])
        if name in ("slab", "zoom", "features", "rotate", "look_down"):
            opening(name, q)
        elif name == "split":
            split(q)
        elif name == "conv1":
            conv1(q)
        elif name == "gate":
            gate(q)
        elif name == "conv2":
            conv2(q)
        else:
            mirror(q)

    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart"])
    mp4, gif = out / "parity_panel.mp4", out / "parity_panel.gif"
    tmp_mp4, tmp_gif = out / "parity_panel.part.mp4", out / "parity_panel.part.gif"
    with writer.saving(fig, str(tmp_mp4), dpi=DPI):
        for f in range(n_frames):
            update(f)
            writer.grab_frame()
            if f in still_frames:
                fig.savefig(still_frames[f], dpi=DPI)
                rp.log(f"[wrote] {still_frames[f]}")
    filt = "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(tmp_mp4), "-vf", filt, str(tmp_gif)], check=True)
    os.replace(tmp_mp4, mp4)
    os.replace(tmp_gif, gif)
    rp.log(f"[wrote] {mp4}, {gif} ({n_frames} frames at {fps} fps, {t0:.0f} s)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default=None, help="default: <data-dir>/render")
    p.add_argument("--fps", type=int, default=20)
    a = p.parse_args()
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
    plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    out = Path(a.out_dir or Path(a.data_dir) / "render")
    out.mkdir(parents=True, exist_ok=True)
    build(a.data_dir, out, a.fps, ffmpeg)
    (out / "panel_checks.txt").write_text("\n".join(rp.CHECKS) + "\n")


if __name__ == "__main__":
    main()
