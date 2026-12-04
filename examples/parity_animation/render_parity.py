"""Render the parity animation from record_edges.py's files: one message-passing step of stock UMA, v1
(conv_layer_separation) and v2 (uma_o3) on the same Al(100) + adatom input, scene by scene.

    python examples/parity_animation/render_parity.py --data-dir <dir with edges_{stock,separation,uma_o3}.pt>
        [--scenes 0,1,2,3,4,5,6,7] [--fps 20]

Writes <data-dir>/render/scene<k>_<name>.{mp4,gif}, PDF stills of the end of scenes 5 and 7, and checks.txt (the
self-checks and every number the frames show). FFMPEG: the ffmpeg binary (default: ffmpeg on PATH).

Scenes (every frame says "real model values" except scene 0, which is schematic):
    0 idea         W1 scales an (a, b) arrow, W2 turns it a quarter; under a mirror (a, b) -> (a, -b) the turned arrow
                   lands opposite its mirror image
    1 input        the slab, the five atoms, the noised and flagged atoms, and the mirror image
    2 encoding     l = 0 and l = 1 of one feature channel on the edge's two atoms (l >= 2 left out)
    3 bond frame   the edge rotated until the bond lies along z, then seen down the bond
    4 down bond    x_msg in the bond frame: m = 0 bars and the m = 1 (a, b) arrow; a turn about the bond turns every
                   arrow, and W1 and W2 turn with it
    5 W1 and W2    conv1, gates, conv2 for stock | v1 | v2
    6 back, sum    out2 rotated back to the lab frame and summed into the adatom's update
    7 mirror test  velocities on the five atoms, original against the mirror image mapped back
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

NETS = (("stock", "stock UMA", "al_fm2_ft_plain"),
        ("separation", "v1: conv_layer_separation", "al_fm2_ft_conv_layer_separation"),
        ("uma_o3", "v2: uma_o3 16/128", "al_pseudo16_from_separation"))
BLOCK = 0
L1_LAB = slice(1, 4)        # lab-frame l = 1 coefficients; record order checked to be (x, y, z) in check_frames
M0_L = [0, 1, 2, 3, 4]      # bond frame m = 0, l = 0..4
A_L1, B_L1, M0_L1 = 5, 9, 1  # bond frame l = 1: the m = 1 a and b halves, and m = 0
N_SHOW = 3                   # channels shown per network
W, H, DPI = 19.2, 10.8, 100  # 1080p
COL = {"W1": "#1f77b4", "W2": "#d62728", "sum": "#222222", "pseudo": "#9467bd", "mirror": "#ff7f0e"}
CHECKS: list[str] = []


def log(msg):
    CHECKS.append(msg)
    print(msg, flush=True)


# ---------------------------------------------------------------- data
class Net:
    def __init__(self, path, kind, label, weights):
        self.d = torch.load(path, map_location="cpu", weights_only=False)
        assert self.d["kind"] == kind, (path, self.d["kind"])
        self.kind, self.label, self.weights = kind, label, weights
        self.o3 = kind == "uma_o3"
        self.r = {s: self.d["results"][s] for s in ("original", "mirror")}
        self.b = {s: {k: _np(v) for k, v in self.r[s]["blocks"][BLOCK].items()} for s in self.r}
        self.blk = self.b["original"]
        self.cell = self.d["cell"].double().numpy()
        self.pos = self.r["original"]["positions"].double().numpy()
        self.five = list(self.d["five"])
        self.adatom = int(self.d["adatom"])


def _np(v):
    if isinstance(v, dict):
        return {k: _np(x) for k, x in v.items()}
    return v.detach().double().numpy() if torch.is_tensor(v) else v


def mic(v, cell):
    f = v @ np.linalg.inv(cell)
    return (f - np.round(f)) @ cell


def ab(x, e, c):
    """The m = 1, l = 1 (a, b) arrow of channel c on edge e of a bond-frame tensor (E, 19, C)."""
    return np.array([x[e, A_L1, c], x[e, B_L1, c]])


def conv1_parts(n, e):
    """Per hidden channel: the W1 arrow and the W2 arrow of conv1 on edge e (v2: ordinary oo, pseudo op)."""
    c1 = n.blk["conv1"]
    return (c1["oo"], c1["op"]) if n.o3 else (c1["W1"], c1["iW2"])


def conv2_terms(n):
    """conv2's terms, each with whether the network keeps it and the hidden->output kind (for labels)."""
    c2 = n.blk["conv2"]
    if n.o3:
        return [("oo", c2["oo"], True), ("po", c2["po"], True)]
    keep_all = n.kind == "stock"
    return [("V1_on_W1", c2["V1_on_W1"], True), ("iV2_on_W1", c2["iV2_on_W1"], keep_all),
            ("V1_on_iW2", c2["V1_on_iW2"], keep_all), ("iV2_on_iW2", c2["iV2_on_iW2"], True)]


# ---------------------------------------------------------------- choices and self-checks
def choose(nets):
    """The edge (neighbour -> adatom with the largest conv1 W2 part at m > 0 in block 0) and the channels per network."""
    ei = nets[0].blk["edge_index"]
    for n in nets:
        assert np.array_equal(n.blk["edge_index"], ei), "edge lists differ between files"
        assert n.five == nets[0].five and n.adatom == nets[0].adatom
    into = [e for e in range(ei.shape[1]) if ei[1, e] == nets[0].adatom]
    picks = {}
    for n in nets:
        w2 = conv1_parts(n, 0)[1]
        picks[n.kind] = max(into, key=lambda e: np.linalg.norm(w2[e, 5:]))
        log(f"[edge] {n.kind}: conv1 W2 norm (m > 0) per edge into the adatom: "
            + ", ".join(f"{int(ei[0, e])}->{int(ei[1, e])} {np.linalg.norm(w2[e, 5:]):.3f}" for e in into))
    e = picks["stock"]
    agree = all(p == e for p in picks.values())
    log(f"[edge] chosen {int(ei[0, e])} -> {int(ei[1, e])} (edge {e}); all three networks agree: {agree}")
    # The networks are fine-tunes of the same FM2 weights, so channel c is the same feature in all three (block-0
    # input features: per-channel cosine ~1 apart from a handful of channels). Show the same channel indices in every
    # column, picked by the score summed over the three networks.
    src, dst = int(ei[0, e]), int(ei[1, e])
    k_src = nets[0].five.index(src)
    s1 = sum(np.linalg.norm(conv1_parts(n, e)[1][e][[A_L1, B_L1]], axis=0) for n in nets)
    s2 = sum(np.linalg.norm(n.blk["out2"][e][[A_L1, B_L1], :128], axis=0) for n in nets)
    s0 = sum(np.linalg.norm(n.blk["x_full"][k_src, L1_LAB, :128], axis=0) for n in nets)
    # A few channels changed direction during fine-tuning (e.g. 37: its l = 1 points the other way in v1). For the
    # encoding scenes take the largest among the channels whose l = 1 features (five atoms) agree in all three.
    l1 = [n.blk["x_full"][:, L1_LAB, :128].reshape(-1, 128) for n in nets]
    cos = lambda a, b: (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-30)
    agree = np.minimum.reduce([cos(l1[i], l1[j]) for i in range(3) for j in range(i + 1, 3)]) > 0.9
    log(f"[channels] l=1 input features agree (pairwise cosine > 0.9) in {int(agree.sum())}/128 channels; differ in "
        f"{list(map(int, np.flatnonzero(~agree)))}")
    s0 = np.where(agree, s0, -1)
    ch1 = list(map(int, np.argsort(-s1)[:N_SHOW]))
    ch2 = list(map(int, np.argsort(-s2)[:N_SHOW]))
    ch_in = int(np.argmax(s0))
    for n in nets:
        n.e, n.src, n.dst, n.h_out = e, src, dst, 128
        n.ch1, n.ch2, n.ch_in = ch1, ch2, ch_in
    xs = [n.blk["x_full"][k_src, L1_LAB, ch_in] for n in nets]
    log(f"[channels] all networks: input {ch_in} (largest l=1 on atom {src}, summed over the three, among the channels "
        f"that agree); conv1 hidden "
        f"{ch1} (largest m=1, l=1 W2 arrow, summed); conv2 out {ch2} (largest m=1, l=1 out2 arrow, summed)")
    log(f"[channels] input channel {ch_in} l=1 on atom {src}: " + ", ".join(
        f"{n.kind} {np.round(x, 4)}" for n, x in zip(nets, xs)))
    return e


def bond_rotation(n):
    """3x3 lab -> drawing rotation: the bond frame (m0, a, b) drawn as (x=a, y=b, z=m0), so the bond lies along z.
    Checks that the l = 1 block of wigner is a rotation and that it sends the edge vector onto the bond axis."""
    B = n.blk["wigner"][n.e][[M0_L1, A_L1, B_L1]][:, L1_LAB]
    u = mic(n.pos[n.src] - n.pos[n.dst], n.cell)
    u /= np.linalg.norm(u)
    orth = np.abs(B @ B.T - np.eye(3)).max()
    hit = np.abs(B @ u - [1, 0, 0]).max()
    Q = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    R = Q @ B
    log(f"[rotation] {n.kind}: l=1 wigner block |B B^T - I| {orth:.1e}, det {np.linalg.det(B):+.6f}; "
        f"|B (src - dst)/|..| - bond axis| {hit:.1e}; drawing rotation sends the bond to z: {np.round(R @ u, 6)}")
    assert orth < 1e-4 and hit < 1e-4 and np.linalg.det(R) > 0, "l = 1 order or bond axis not as assumed"
    return R, B


def envelope(n):
    """The cutoff envelope of the chosen edge: wigner_inv_env's l = 1 block over the plain inverse rotation."""
    B = n.blk["wigner"][n.e][[M0_L1, A_L1, B_L1]][:, L1_LAB]
    Wi = n.blk["wigner_inv_env"][n.e][L1_LAB][:, [M0_L1, A_L1, B_L1]]
    env = np.trace(Wi @ B) / 3
    log(f"[envelope] {n.kind}: {env:.4f}; |wigner_inv_env(l=1) - env B^T| {np.abs(Wi - env * B.T).max():.1e}")
    return env


def check_sums(n):
    """The shown parts add up to out2, lab is wigner_inv_env @ out2, for the shown channels (relative to max |out2|)."""
    e, out = n.e, n.blk["out2"]
    scale = np.abs(out[e]).max()
    total = sum(t for _, t, keep in conv2_terms(n) if keep)
    if n.o3:
        total = np.concatenate((total, n.blk["conv2"]["op"] + n.blk["conv2"]["pp"]), -1)
    d = np.abs(total[e][:, n.ch2] - out[e][:, n.ch2]).max() / scale
    lab = n.blk["wigner_inv_env"][e] @ out[e]
    dl = np.abs(lab - n.blk["lab"][e]).max() / np.abs(n.blk["lab"][e]).max()
    log(f"[sums] {n.kind}: kept conv2 terms vs out2 on the shown channels {d:.1e} of max|out2|; "
        f"wigner_inv_env @ out2 vs lab {dl:.1e}")
    assert d < 1e-5 and dl < 1e-5


# ---------------------------------------------------------------- drawing helpers
def header(fig, lines, schematic=False):
    tag = "SCHEMATIC (not model values)" if schematic else "real model values"
    fig.text(0.01, 0.985, "   |   ".join(lines), fontsize=12, va="top", ha="left")
    fig.text(0.99, 0.985, tag, fontsize=12, va="top", ha="right", weight="bold",
             color="#b00" if schematic else "#060")


def net_header(n, extra=""):
    return f"{n.label}  (weights {n.weights})" + (f"  {extra}" if extra else "")


def common_lines(nets, e_txt, ch_txt):
    return [f"block {BLOCK}", f"edge {e_txt}", ch_txt]


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def phase(f, n_frames, a, b):
    """Progress 0..1 of frame f within the fraction [a, b] of the clip."""
    return ease((f / max(n_frames - 1, 1) - a) / (b - a))


def arrow2d(ax, xy0, vec, color, lw=2.5, ls="-", alpha=1.0, label=None):
    if np.linalg.norm(vec) < 1e-12:
        return
    ax.annotate("", xy=(xy0[0] + vec[0], xy0[1] + vec[1]), xytext=xy0,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, alpha=alpha, mutation_scale=15))
    if label:
        ax.text(xy0[0] + vec[0] * 1.08, xy0[1] + vec[1] * 1.08, label, color=color, fontsize=9, alpha=alpha)


def compass(ax, centre, r):
    ax.add_patch(plt.Circle(centre, r, fill=False, color="#ccc", lw=0.8))
    ax.plot([centre[0] - r, centre[0] + r], [centre[1]] * 2, color="#ddd", lw=0.6)
    ax.plot([centre[0]] * 2, [centre[1] - r, centre[1] + r], color="#ddd", lw=0.6)


def arrow3d(ax, p, v, color, lw=2, alpha=1.0):
    if np.linalg.norm(v) > 1e-12:
        ax.quiver(*p, *v, color=color, lw=lw, alpha=alpha, arrow_length_ratio=0.18)


def save_clip(path, fig, update, n_frames, fps, ffmpeg):
    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart"])
    mp4, gif = str(path) + ".mp4", str(path) + ".gif"
    tmp_mp4, tmp_gif = str(path) + ".part.mp4", str(path) + ".part.gif"
    with writer.saving(fig, tmp_mp4, dpi=DPI):
        for f in range(n_frames):
            update(f)
            writer.grab_frame()
    filt = f"fps={min(fps, 12)},scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", tmp_mp4, "-vf", filt, tmp_gif], check=True)
    os.replace(tmp_mp4, mp4)
    os.replace(tmp_gif, gif)
    log(f"[wrote] {path}.mp4, {path}.gif ({n_frames} frames at {fps} fps)")


# ---------------------------------------------------------------- scenes
def scene0(nets, ctx, out, fps, ffmpeg):
    """Schematic: W1 scales, W2 turns a quarter; a mirror (a, b) -> (a, -b) flips the turned arrow."""
    fig, axs = plt.subplots(1, 2, figsize=(W, H))
    v, s = np.array([1.0, 0.45]), 1.35
    mir = np.array([1.0, -1.0])
    n_frames = 14 * fps

    def update(f):
        for ax, side in zip(axs, ("original", "mirror image (a, b) -> (a, -b)")):
            ax.clear()
            ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_aspect("equal"); ax.axis("off")
            ax.axhline(0, color="#999", lw=0.8, ls="--")
            ax.text(-2.1, 0.05, "mirror plane contains the bond (b -> -b)", fontsize=10, color="#777")
            ax.set_title(side, fontsize=15)
        fig.texts.clear()
        header(fig, ["the idea: one channel, the plane perpendicular to the bond, (a, b) = the m = 1 pair"],
               schematic=True)
        p1, p2, p3, p4 = (phase(f, n_frames, a, b) for a, b in ((0, .12), (.12, .3), (.3, .5), (.55, .75)))
        p5 = phase(f, n_frames, .78, .92)
        for ax, x in ((axs[0], v), (axs[1], v * mir)):
            if ax is axs[1] and p4 <= 0:
                continue
            k = 1 if ax is axs[0] else p4
            arrow2d(ax, (0, 0), x * (p1 if ax is axs[0] else k), "#555", label="input")
            arrow2d(ax, (0, 0), x * (1 + (s - 1) * p2) * (p2 > 0) * k, COL["W1"], label="W1: scaled")
            ang = np.pi / 2 * p3
            rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
            arrow2d(ax, (0, 0), s * rot @ x * (p3 > 0) * k, COL["W2"], label="W2: quarter-turn")
        if p5 > 0:
            w1m = s * v * mir
            w2m = s * np.array([-v[1], v[0]]) * mir
            arrow2d(axs[1], (0, 0), w1m, COL["W1"], ls="--", alpha=0.5 * p5)
            arrow2d(axs[1], (0, 0), w2m, COL["W2"], ls="--", alpha=0.6 * p5, label="mirror of the original W2 output")
            axs[1].text(-2.1, -1.7, "dashed: mirror image of the original outputs\n"
                        "W1 output matches its mirror image (ordinary)\n"
                        "W2 output points opposite: an extra minus sign (pseudo)",
                        fontsize=13, alpha=p5)
    update(n_frames - 1)
    save_clip(out / "scene0_idea", fig, update, n_frames, fps, ffmpeg)
    plt.close(fig)


def scene1(nets, ctx, out, fps, ffmpeg):
    """The input slab and its mirror image."""
    n = nets[0]
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_subplot(1, 2, i + 1, projection="3d") for i in range(2)]
    fixed = n.d["fixed"].numpy().astype(bool)
    flag = n.d["flag"].numpy().astype(bool)
    n_frames = 12 * fps
    data = []
    for s in ("original", "mirror"):
        p = n.r[s]["positions"].double().numpy()
        rel = mic(p - p[n.adatom], n.cell)       # centred on the adatom
        data.append(rel)
    log(f"[input] {int(flag.sum())} noised and flagged atoms {list(np.flatnonzero(flag))}; "
        f"{int(fixed.sum())} fixed; five atoms {n.five}")

    def update(f):
        fig.texts.clear()
        header(fig, ["Al(100) + adatom minimum, 0.3 A noise (seed 0) on the flagged atoms within 4 A of the adatom, t = 0",
                     f"five atoms {n.five} (adatom {n.adatom})"])
        for ax, rel, title in zip(axs, data, ("original", "mirror image  x -> -x  (same cell)")):
            ax.clear()
            far = np.ones(len(rel), bool); far[n.five] = False
            ax.scatter(*rel[far & ~fixed].T, s=18, c="#bbb", alpha=0.35, depthshade=False)
            ax.scatter(*rel[fixed].T, s=10, c="#ddd", alpha=0.25, depthshade=False)
            ax.scatter(*rel[n.five].T, s=220, c=["#d62728"] + ["#1f77b4"] * 4, depthshade=False, edgecolors="k")
            ax.scatter(*rel[flag].T, s=520, facecolors="none", edgecolors=COL["mirror"], lw=2, depthshade=False)
            for k in n.five:
                ax.text(*(rel[k] + [0, 0, 0.6]), str(k), fontsize=11)
            lim = 9
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-8, 3)
            ax.set_title(title, fontsize=15)
            ax.view_init(elev=28, azim=-60 + 40 * f / n_frames)
            ax.set_xlabel("x (A)"); ax.set_ylabel("y (A)"); ax.set_zlabel("z (A)")
        fig.text(0.5, 0.04, "red: adatom   blue: its four nearest atoms   orange rings: noised and flagged atoms   "
                 "grey: rest of the slab (faint: fixed)", ha="center", fontsize=12)
    save_clip(out / "scene1_input", fig, update, n_frames, fps, ffmpeg)
    plt.close(fig)


def _glyphs(n):
    """l = 0 and l = 1 of the chosen input channel on the edge's two atoms (x_full, lab l = 1 order x, y, z)."""
    xf = n.blk["x_full"]
    g = {}
    for a in (n.src, n.dst):
        k = n.five.index(a)
        g[a] = (xf[k, 0, n.ch_in], xf[k, L1_LAB, n.ch_in])
    return g


def scene2(nets, ctx, out, fps, ffmpeg):
    """Encoding: glyphs of one channel on the two edge atoms."""
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    n_frames = 12 * fps
    gl = {n.kind: _glyphs(n) for n in nets}
    vmax = max(np.linalg.norm(v[1]) for g in gl.values() for v in g.values())
    scale = 2.0 / vmax
    for n in nets:
        for a, (s0, v1) in gl[n.kind].items():
            log(f"[encoding] {n.kind} atom {a} channel {n.ch_in}: l=0 {s0:+.4f}, l=1 {np.round(v1, 4)} "
                f"(|l=1| {np.linalg.norm(v1):.4f})")
        if n.o3:
            log(f"[encoding] uma_o3 pseudo slot into block 0: max |x_full[..., 128:]| "
                f"{np.abs(n.blk['x_full'][..., 128:]).max():.1e}")

    def update(f):
        fig.texts.clear()
        header(fig, [f"block {BLOCK}", f"edge {nets[0].src} -> {nets[0].dst} (adatom)",
                     f"channel {nets[0].ch_in} in all three (largest l = 1 on atom {nets[0].src} among the channels "
                     "whose features agree across the three networks)"])
        p = phase(f, n_frames, 0.05, 0.6)
        for ax, n in zip(axs, nets):
            ax.clear()
            rel = {a: mic(n.pos[a] - n.pos[n.dst], n.cell) for a in (n.src, n.dst)}
            ax.plot(*np.array([rel[n.src], rel[n.dst]]).T, color="#888", lw=3)
            for a, (s0, v1) in gl[n.kind].items():
                ax.scatter(*rel[a], s=400, c="#d62728" if a == n.dst else "#1f77b4", alpha=0.8, depthshade=False,
                           edgecolors="k")
                arrow3d(ax, rel[a], v1 * scale * p, "#2ca02c", lw=3)
                ax.text(*(rel[a] + [0, 0, -0.9]), f"atom {a}\nl=0 {s0:+.3f}", fontsize=10)
            ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(-3, 3)
            ax.view_init(elev=20, azim=-60 + 30 * f / n_frames)
            ax.set_title(net_header(n) + f"\ninput channel {n.ch_in}", fontsize=11)
            if n.o3:
                ax.text2D(0.02, 0.02, "pseudo slot (16 channels): exactly zero going into block 0", transform=ax.transAxes,
                          fontsize=11, color=COL["pseudo"])
        fig.text(0.5, 0.05, f"red: adatom {nets[0].dst}   blue: neighbour {nets[0].src}   l = 0: printed value   "
                 f"l = 1: green arrow (x {scale:.1f}, same factor in all panels and in scene 3)   l = 2, 3, 4: left out",
                 ha="center", fontsize=12)
    save_clip(out / "scene2_encoding", fig, update, n_frames, fps, ffmpeg)
    plt.close(fig)


def scene3(nets, ctx, out, fps, ffmpeg):
    """Rotate the edge until the bond lies along z, then look down the bond."""
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    n_frames = 14 * fps
    gl = {n.kind: _glyphs(n) for n in nets}
    vmax = max(np.linalg.norm(v[1]) for g in gl.values() for v in g.values())
    scale = 2.0 / vmax
    slerps = {n.kind: Slerp([0, 1], Rotation.from_matrix([np.eye(3), ctx["R"][n.kind]])) for n in nets}

    def update(f):
        fig.texts.clear()
        header(fig, [f"block {BLOCK}", f"edge {nets[0].src} -> {nets[0].dst} (adatom)",
                     "rotation: UMA's own Wigner matrix for this edge (l = 1 block)"])
        p = phase(f, n_frames, 0.08, 0.6)
        q = phase(f, n_frames, 0.65, 0.85)
        for ax, n in zip(axs, nets):
            ax.clear()
            R = slerps[n.kind](p).as_matrix()
            rel = {a: R @ mic(n.pos[a] - n.pos[n.dst], n.cell) for a in (n.src, n.dst)}
            ax.plot(*np.array([rel[n.src], rel[n.dst]]).T, color="#888", lw=3)
            for a, (s0, v1) in gl[n.kind].items():
                ax.scatter(*rel[a], s=400, c="#d62728" if a == n.dst else "#1f77b4", depthshade=False, edgecolors="k")
                arrow3d(ax, rel[a], R @ v1 * scale, "#2ca02c", lw=3)
            for k, c, name in ((0, "#aaa", "x"), (1, "#aaa", "y"), (2, "#000", "z (bond)")):
                arrow3d(ax, np.zeros(3), np.eye(3)[k] * 1.2, c, lw=1)
                ax.text(*(np.eye(3)[k] * 1.35), name, fontsize=9)
            ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(-1, 4)
            ax.view_init(elev=20 + 70 * q, azim=-60 * (1 - q) - 90 * q)
            ax.set_title(net_header(n) + f"\ninput channel {n.ch_in}", fontsize=11)
        fig.text(0.5, 0.05, ("rotating into the bond frame" if p < 1 else "bond along z")
                 + ("   ->   camera now looks straight down the bond" if q > 0 else ""), ha="center", fontsize=13)
    save_clip(out / "scene3_bond_frame", fig, update, n_frames, fps, ffmpeg)
    plt.close(fig)


def scene4(nets, ctx, out, fps, ffmpeg):
    """Down the bond: m = 0 bars and the m = 1 (a, b) arrow of x_msg; a turn about the bond turns every arrow."""
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 2.2], hspace=0.35)
    bars = [fig.add_subplot(gs[0, i]) for i in range(3)]
    arrs = [fig.add_subplot(gs[1, i]) for i in range(3)]
    n_frames = 14 * fps
    vals = {}
    for n in nets:
        xm = n.blk["x_msg"]
        x_in = ab(xm, n.e, n.ch_in)
        w1, w2 = conv1_parts(n, n.e)
        c = n.ch1[0]
        vals[n.kind] = (xm[n.e, M0_L, n.ch_in], x_in, ab(w1, n.e, c), ab(w2, n.e, c), c)
        log(f"[down bond] {n.kind}: x_msg source channel {n.ch_in}: m=0 {np.round(xm[n.e, M0_L, n.ch_in], 4)}, "
            f"(a, b) {np.round(x_in, 4)}; conv1 hidden {c}: W1 {np.round(vals[n.kind][2], 3)}, "
            f"W2 {np.round(vals[n.kind][3], 3)}")
    mx_in = max(np.linalg.norm(v[1]) for v in vals.values())
    mx_out = max(max(np.linalg.norm(v[2]), np.linalg.norm(v[3])) for v in vals.values())

    def update(f):
        fig.texts.clear()
        header(fig, [f"block {BLOCK}", f"edge {nets[0].src} -> {nets[0].dst} (adatom)",
                     "x_msg: source atom's channel of scene 2;  W1/W2: conv1 hidden channel with the largest W2 arrow"])
        phi = 2 * np.pi * phase(f, n_frames, 0.45, 0.95)
        rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        for bx, axx, n in zip(bars, arrs, nets):
            m0, x_in, a1, a2, c = vals[n.kind]
            bx.clear(); axx.clear()
            bx.bar([f"l={l}" for l in range(5)], m0, color="#777")
            bx.axhline(0, color="k", lw=0.6)
            bx.set_title(net_header(n) + f"\nm = 0 parts of x_msg (channel {n.ch_in})", fontsize=10)
            axx.set_xlim(-1.3, 1.3); axx.set_ylim(-1.3, 1.3); axx.set_aspect("equal"); axx.axis("off")
            compass(axx, (0, 0), 1.0)
            arrow2d(axx, (0, 0), rot @ x_in / mx_in * 0.9, "#555", label="x_msg (a, b)")
            arrow2d(axx, (0, 0), rot @ a1 / mx_out * 0.9, COL["W1"], label=f"W1 part, ch {c}")
            arrow2d(axx, (0, 0), rot @ a2 / mx_out * 0.9, COL["W2"], label=f"W2 part, ch {c}")
            axx.text(-1.25, -1.28, "looking down the bond: a right, b up (m = 1, l = 1)", fontsize=9)
        msg = ("turning the frame about the bond by %3.0f deg: every arrow turns by the same angle;\n"
               "W1 and W2 act per (a, b) pair as scale and quarter-turn, so both commute with the turn "
               "(arrows: recorded values, turned)" % np.degrees(phi)) if phi > 0 else \
            "m = 1 pair (a, b) of the l = 1 coefficient: a 2D arrow in the plane perpendicular to the bond"
        fig.text(0.5, 0.03, msg, ha="center", fontsize=12)
    save_clip(out / "scene4_down_bond", fig, update, n_frames, fps, ffmpeg)
    plt.close(fig)


def _row_arrows(ax, items, mx, p, title):
    """items: per channel a list of (vector, colour, label, alpha, crossed). Compasses side by side."""
    ax.clear()
    ax.set_xlim(-0.7, 0.7 + 1.5 * (N_SHOW - 1)); ax.set_ylim(-0.85, 0.75); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(textwrap.fill(title, 52), fontsize=9.5, loc="left")
    for i, (ch, arrows) in enumerate(items):
        c = (1.5 * i, 0)
        compass(ax, c, 0.6)
        ax.text(c[0], -0.78, f"ch {ch}", ha="center", fontsize=9)
        for vec, colr, lab, alpha, crossed, ls in arrows:
            v = vec / mx * 0.6 * p
            arrow2d(ax, c, v, colr, alpha=alpha, ls=ls, lw=2)
            if crossed and p > 0 and np.linalg.norm(v) > 0:
                m = (c[0] + v[0] / 2, c[1] + v[1] / 2)
                ax.plot(m[0], m[1], marker="x", ms=14, mew=3, color="k", alpha=0.8)


def _bars(ax, names, norms, colours, alphas, title):
    ax.clear()
    ax.barh(range(len(names)), norms, color=colours, alpha=None)
    for i, a in enumerate(alphas):
        ax.patches[i].set_alpha(a)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.invert_yaxis()
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title(title, fontsize=8)


def scene5(nets, ctx, out, fps, ffmpeg, still=None):
    """conv1 -> gates -> conv2, three columns."""
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(3, 6, width_ratios=[3, 1.1, 3, 1.1, 3, 1.1], hspace=0.55, wspace=0.55,
                          left=0.02, right=0.99, top=0.86, bottom=0.08)
    cells = [[fig.add_subplot(gs[r, 2 * i]) for r in range(3)] for i in range(3)]
    bcells = [[fig.add_subplot(gs[r, 2 * i + 1]) for r in range(3)] for i in range(3)]
    n_frames = 18 * fps
    rows = {}
    for n in nets:
        e = n.e
        w1, w2 = conv1_parts(n, e)
        if n.o3:
            g = n.blk["gated"]; g1, g2 = g[..., :128], g[..., 128:]
        else:
            g1, g2 = n.blk["gated"]["W1"], n.blk["gated"]["iW2"]
        terms = conv2_terms(n)
        r1 = [(c, ab(w1, e, c), ab(w2, e, c)) for c in n.ch1]
        r2 = [(c, ab(g1, e, c), ab(g2, e, c)) for c in n.ch1]
        r3 = [(c, [(name, ab(t, e, c), keep) for name, t, keep in terms], ab(n.blk["out2"], e, c)) for c in n.ch2]
        norms1 = [np.linalg.norm(w1[e]), np.linalg.norm(w2[e])]
        norms3 = [np.linalg.norm(t[e]) for _, t, _ in terms]
        if n.o3:
            norms3 += [np.linalg.norm(n.blk["conv2"]["op"][e]), np.linalg.norm(n.blk["conv2"]["pp"][e])]
            norms1 += [np.linalg.norm(n.blk["conv1"]["po"][e]), np.linalg.norm(n.blk["conv1"]["pp"][e])]
        rows[n.kind] = (r1, r2, r3, norms1, [np.linalg.norm(g1[e]), np.linalg.norm(g2[e])], norms3)
        for c, a1, a2 in r1:
            log(f"[W1 W2] {n.kind} conv1 ch {c}: W1 {np.round(a1, 3)} |{np.linalg.norm(a1):.3f}|, "
                f"W2 {np.round(a2, 3)} |{np.linalg.norm(a2):.3f}|")
        for c, ts, o in r3:
            log(f"[W1 W2] {n.kind} conv2 out ch {c}: " + ", ".join(
                f"{nm}{'' if k else ' (dropped)'} {np.round(v, 3)}" for nm, v, k in ts) + f"; out2 {np.round(o, 3)}")
        log(f"[W1 W2] {n.kind} norms over all channels on the edge: conv1 {np.round(norms1, 3)}, "
            f"conv2 {np.round(norms3, 3)}")
    mx = [max(np.abs(np.concatenate([np.concatenate([x[1], x[2]]) for x in rows[k][0]])).max() for k in rows),
          max(np.abs(np.concatenate([np.concatenate([x[1], x[2]]) for x in rows[k][1]])).max() for k in rows),
          max(max(max(np.linalg.norm(v) for _, v, _ in ts) for _, ts, _ in rows[k][2]) for k in rows)]
    mx = [m * 1.05 for m in mx]
    order = ["V1_on_W1", "iV2_on_W1", "V1_on_iW2", "iV2_on_iW2", "oo", "po"]
    tcol = {"V1_on_W1": COL["W1"], "iV2_on_W1": "#ff9896", "V1_on_iW2": "#c5b0d5", "iV2_on_iW2": "#2ca02c",
            "oo": COL["W1"], "po": COL["pseudo"]}

    def update(f):
        fig.texts.clear()
        header(fig, [f"block {BLOCK}", f"edge {nets[0].src} -> {nets[0].dst} (adatom)",
                     f"same channels in all columns: conv1/gates the {N_SHOW} with the largest m=1, l=1 W2 arrow, "
                     f"conv2 the {N_SHOW} with the largest out2 arrow (summed over the three);  bars: all channels"])
        p1a, p1b, p1c = (phase(f, n_frames, a, b) for a, b in ((0.02, 0.1), (0.1, 0.18), (0.2, 0.28)))
        p2 = phase(f, n_frames, 0.3, 0.42)
        p3 = [phase(f, n_frames, 0.45 + 0.09 * k, 0.53 + 0.09 * k) for k in range(4)]
        p4 = phase(f, n_frames, 0.85, 0.93)
        for i, n in enumerate(nets):
            r1, r2, r3, norms1, normsg, norms3 = rows[n.kind]
            ax1, ax2, ax3 = cells[i]
            # conv1
            items = []
            for c, a1, a2 in r1:
                arr = [(a1 * p1a, COL["W1"], "W1", 1, False, "-"), (a2 * p1b, COL["W2"], "W2", 1, False, "-")]
                if n.kind == "stock" and p1c > 0:
                    arr.append(((a1 + a2) * p1c, COL["sum"], "sum", 1, False, "-"))
                items.append((c, arr))
            t1 = {"stock": "conv1: W1 and W2 parts are ADDED into one hidden channel (black)",
                  "separation": "conv1: W1 and W2 parts kept as TWO streams",
                  "uma_o3": "conv1: W1 -> ordinary hidden (oo), W2 -> pseudo hidden (op)"}[n.kind]
            _row_arrows(ax1, items, mx[0], 1, t1)
            x0, x1 = ax1.get_position().x0, bcells[i][0].get_position().x1
            fig.text((x0 + x1) / 2, 0.925, net_header(n).replace("  (", "\n("), ha="center", fontsize=12, weight="bold")
            names1 = ["W1" if not n.o3 else "oo", "iW2" if not n.o3 else "op"] + (["po", "pp"] if n.o3 else [])
            _bars(bcells[i][0], names1, norms1, [COL["W1"], COL["W2"]] + [COL["pseudo"]] * (2 if n.o3 else 0),
                  [1] * len(names1), "conv1 norms")
            # gates
            items = [(c, [(g1 * p2, COL["W1"], "", 1, False, "-"), (g2 * p2, COL["W2"], "", 1, False, "-")])
                     for c, g1, g2 in r2]
            t2 = {"stock": "gates: (one stream; both parts shown after the shared gate)",
                  "separation": "gates: each stream gated by the same invariant gate",
                  "uma_o3": "gates: ordinary (blue) and pseudo (red) hidden channels"}[n.kind]
            _row_arrows(ax2, items, mx[1], 1, t2)
            _bars(bcells[i][1], ["stream W1" if not n.o3 else "ordinary", "stream iW2" if not n.o3 else "pseudo"],
                  normsg, [COL["W1"], COL["W2"]], [1, 1], "gated norms")
            # conv2
            items = []
            for c, ts, o in r3:
                arr = []
                for k, (nm, v, keep) in enumerate(sorted(ts, key=lambda t: order.index(t[0]))):
                    pk = p3[min(k, 3)]
                    arr.append((v * pk, tcol[nm], nm, 1 if keep else 0.3, (not keep) and pk > 0.5, "-" if keep else ":"))
                arr.append((o * p4, COL["sum"], "out2", 1, False, "-"))
                items.append((c, arr))
            t3 = {"stock": "conv2: all four terms summed (V1 W1, iV2 W1, V1 iW2, iV2 iW2)",
                  "separation": "conv2: keeps V1 W1 + iV2 iW2; drops iV2 W1 and V1 iW2 (faded, crossed): the "
                                "mirror-breaking terms",
                  "uma_o3": "conv2 into ordinary out: oo (blue) + po (purple, matches v1's iV2 iW2); "
                            "op/pp write the 16 pseudo out channels (bars)"}[n.kind]
            _row_arrows(ax3, items, mx[2], 1, t3)
            names3 = [nm for nm, _, _ in conv2_terms(n)] + (["op", "pp"] if n.o3 else [])
            keeps = [k for _, _, k in conv2_terms(n)] + ([True, True] if n.o3 else [])
            _bars(bcells[i][2], names3, norms3, [tcol.get(nm, COL["pseudo"]) for nm in names3],
                  [1 if k else 0.3 for k in keeps], "conv2 norms (faded: dropped)")
            if n.kind == "separation" and p3[3] > 0:
                ax3.text(-0.6, -1.05, "green iV2 on iW2: two quarter-turns = a half-turn", fontsize=9, color="#2ca02c",
                         alpha=p3[3])
        fig.text(0.5, 0.02, f"arrow scale per row, same in all three columns (largest arrow in the row = compass "
                 f"radius); black in conv2 = out2, the message the network uses", ha="center", fontsize=11)
    if still is not None:
        update(n_frames - 1)
        fig.savefig(still, dpi=DPI)
        log(f"[wrote] {still}")
    save_clip(out / "scene5_W1_W2", fig, update, n_frames, fps, ffmpeg)
    plt.close(fig)


def scene6(nets, ctx, out, fps, ffmpeg):
    """out2 rotated back to the lab frame (times the envelope), then summed into the adatom's update."""
    fig = plt.figure(figsize=(W, H))
    axs = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    n_frames = 16 * fps
    data = {}
    for n in nets:
        c = n.ch2[0]
        ei = n.blk["edge_index"]
        into = [e for e in range(ei.shape[1]) if ei[1, e] == n.dst]
        Rd = ctx["R"][n.kind]
        bond_vec = n.blk["out2"][n.e][[A_L1, B_L1, M0_L1], c]     # drawing frame (a, b, m0)
        labs = {int(ei[0, e]): n.blk["lab"][e, L1_LAB, c] for e in into}
        k = n.five.index(n.dst)
        agg = n.blk["aggregate"][k, L1_LAB, c]
        rest = agg - sum(labs.values())
        pseudo = None
        if n.o3:
            cp = int(np.argmax(np.linalg.norm(n.blk["aggregate"][k, L1_LAB, 128:], axis=0)))
            pseudo = (cp, n.blk["aggregate"][k, L1_LAB, 128 + cp], n.blk["lab"][n.e, L1_LAB, 128 + cp])
        env = ctx["env"][n.kind]
        back = env * Rd.T @ bond_vec
        log(f"[back] {n.kind} out ch {c}: out2 l=1 drawing frame {np.round(bond_vec, 3)} -> lab "
            f"{np.round(n.blk['lab'][n.e, L1_LAB, c], 3)} (env {env:.3f}; env R^T out2 {np.round(back, 3)}); "
            f"recorded incoming {', '.join(f'{s}: {np.round(v, 3)}' for s, v in labs.items())}; "
            f"other edges {np.round(rest, 3)}; aggregate {np.round(agg, 3)}")
        if pseudo:
            log(f"[back] uma_o3 adatom pseudo ch {pseudo[0]}: aggregate l=1 {np.round(pseudo[1], 4)}, from this edge "
                f"{np.round(pseudo[2], 4)}")
        data[n.kind] = (c, bond_vec, labs, rest, agg, pseudo, Slerp([0, 1], Rotation.from_matrix([np.eye(3), Rd.T])), env)
    mx = max(max(np.linalg.norm(v) for v in d[2].values()) for d in data.values())
    mx = max(mx, max(np.linalg.norm(d[4]) for d in data.values()))
    scale = 2.5 / mx

    def update(f):
        fig.texts.clear()
        header(fig, [f"block {BLOCK}", f"edge {nets[0].src} -> {nets[0].dst} (adatom)",
                     "channel: the conv2 output channel with the largest out2 arrow;  l = 1 part only"])
        p1 = phase(f, n_frames, 0.03, 0.3)
        p2 = phase(f, n_frames, 0.35, 0.55)
        p3 = phase(f, n_frames, 0.6, 0.75)
        p4 = phase(f, n_frames, 0.8, 0.92)
        for ax, n in zip(axs, nets):
            c, bond_vec, labs, rest, agg, pseudo, sl, env = data[n.kind]
            ax.clear()
            for a in labs:
                p = mic(n.pos[a] - n.pos[n.dst], n.cell)
                ax.scatter(*p, s=200, c="#1f77b4", depthshade=False, edgecolors="k")
                ax.text(*(p + [0, 0, 0.4]), str(a), fontsize=9)
            ax.scatter(0, 0, 0, s=320, c="#d62728", depthshade=False, edgecolors="k")
            # the chosen edge's message, rotated back (and scaled by the envelope)
            R = sl(p1).as_matrix()
            v = R @ bond_vec * (1 + (env - 1) * p1)
            src = mic(n.pos[n.src] - n.pos[n.dst], n.cell)
            arrow3d(ax, src * (1 - p2), v * scale, COL["W2"], lw=3)
            for a, lv in labs.items():
                if a != n.src and p3 > 0:
                    arrow3d(ax, np.zeros(3), lv * scale * p3, "#7f7f7f", lw=2, alpha=0.7)
            if p3 > 0:
                arrow3d(ax, np.zeros(3), rest * scale * p3, "#bcbd22", lw=2, alpha=0.8)
            if p4 > 0:
                arrow3d(ax, np.zeros(3), agg * scale * p4, COL["sum"], lw=4)
                if pseudo:
                    arrow3d(ax, np.zeros(3), pseudo[1] * scale * p4, COL["pseudo"], lw=4)
            ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_zlim(-3, 3)
            ax.view_init(elev=22, azim=-60)
            t = net_header(n) + f"\nout channel {c}"
            if pseudo:
                t += f";  pseudo channel {pseudo[0]} (purple, at real size)"
            ax.set_title(t, fontsize=10)
        fig.text(0.5, 0.04, "red: this edge's l = 1 message, rotated back to the lab frame (times the cutoff envelope)"
                 " and carried to the adatom;  grey: the other recorded neighbours;  olive: edges from atoms outside "
                 f"the five;  black: the adatom's total update (aggregate);  arrows x {scale:.2f}",
                 ha="center", fontsize=11)
    save_clip(out / "scene6_back_sum", fig, update, n_frames, fps, ffmpeg)
    plt.close(fig)


def scene7(nets, ctx, out, fps, ffmpeg, still=None):
    """Mirror test: velocities on the five atoms, original against the mirror image's mapped back with M."""
    fig, axs = plt.subplots(1, 3, figsize=(W, H))
    n_frames = 14 * fps
    data = {}
    for n in nets:
        M = n.d["mirror"].double().numpy()
        assert np.allclose(M, np.diag([-1.0, 1, 1])), "scene 7 draws the mirror as x -> -x"
        v = n.r["original"]["velocity"].double().numpy()
        vm = n.r["mirror"]["velocity"].double().numpy()
        pm = n.r["mirror"]["positions"].double().numpy()
        rel = mic(n.pos[n.five] - n.pos[n.adatom], n.cell)
        relm = mic(pm[n.five] - pm[n.adatom], n.cell)
        back = vm[n.five] @ M
        per = np.linalg.norm(back - v[n.five], axis=1) / np.linalg.norm(v[n.five], axis=1)
        log(f"[mirror] {n.kind}: mirror_error {n.d['mirror_error']:.2e} (all mobile atoms); five atoms: "
            + ", ".join(f"{a} |v| {np.linalg.norm(v[a]):.3f} rel diff {d:.1e}" for a, d in zip(n.five, per)))
        log(f"[mirror] {n.kind}: mirror positions mapped back match the original to "
            f"{np.abs(relm @ M - rel).max():.1e} A")
        data[n.kind] = (rel, relm, v[n.five], vm[n.five], M)
    vmax = max(np.abs(d[2]).max() for d in data.values())
    scale = 1.6 / vmax

    def update(f):
        fig.texts.clear()
        header(fig, ["velocity at t = 0 (one network evaluation)", "five atoms, top view (x right, y up)",
                     "mirror error: |v(mirror) - M v| / |v| over all mobile atoms"])
        p = phase(f, n_frames, 0.2, 0.55)
        q = phase(f, n_frames, 0.6, 0.75)
        for ax, n in zip(axs, nets):
            rel, relm, v, vm, M = data[n.kind]
            ax.clear()
            ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_aspect("equal")
            ax.axvline(0, color="#ccc", ls="--", lw=1)
            flip = np.array([1 - 2 * p, 1, 1])             # x scale: +1 (mirror image) -> -1 (mapped back with M)
            pos_m = relm * flip
            for k, a in enumerate(n.five):
                ax.scatter(*rel[k, :2], s=300 if a == n.adatom else 200, c="#d62728" if a == n.adatom else "#1f77b4",
                           edgecolors="k", zorder=3, alpha=0.8)
                ax.text(rel[k, 0] + 0.25, rel[k, 1] + 0.25, str(a), fontsize=9)
                arrow2d(ax, rel[k, :2], v[k, :2] * scale, COL["W1"], lw=3)
                vv = vm[k] * flip
                ax.scatter(*pos_m[k, :2], s=300 if a == n.adatom else 200, facecolors="none",
                           edgecolors=COL["mirror"], lw=2, zorder=4)
                arrow2d(ax, pos_m[k, :2], vv[:2] * scale, COL["mirror"], lw=2.5, ls="--")
            ax.set_title(net_header(n), fontsize=11)
            if q > 0:
                err = n.d["mirror_error"]
                ok = err < 1e-3
                ax.text(0.5, 0.06, f"mirror error {err:.1e}", transform=ax.transAxes, ha="center", fontsize=20,
                        weight="bold", color="#060" if ok else "#b00", alpha=q)
        stage = ("the mirror image (orange rings) next to the original" if p == 0 else
                 "flipping the mirror image back with M (x -> -x)" if p < 1 else "mirror image flipped back onto the original")
        fig.text(0.5, 0.075, stage, ha="center", fontsize=14)
        fig.text(0.5, 0.03, "filled, blue arrows: original atoms and velocities;  orange rings, dashed arrows: the "
                 f"mirror image's;  arrows x {scale:.2f} (in-plane part)", ha="center", fontsize=12)
    if still is not None:
        update(n_frames - 1)
        fig.savefig(still, dpi=DPI)
        log(f"[wrote] {still}")
    save_clip(out / "scene7_mirror_test", fig, update, n_frames, fps, ffmpeg)
    plt.close(fig)


SCENES = {0: scene0, 1: scene1, 2: scene2, 3: scene3, 4: scene4, 5: scene5, 6: scene6, 7: scene7}


def load(data_dir):
    nets = [Net(Path(data_dir) / f"edges_{k}.pt", k, label, w) for k, label, w in NETS]
    choose(nets)
    ctx = {"R": {}, "env": {}}
    for n in nets:
        ctx["R"][n.kind], _ = bond_rotation(n)
        ctx["env"][n.kind] = envelope(n)
        check_sums(n)
    return nets, ctx


def run_scene(args):
    k, data_dir, out, fps, ffmpeg = args
    plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    nets, ctx = load(data_dir)
    CHECKS.clear()
    kw = {}
    if k == 5:
        kw["still"] = out / "scene5_W1_W2_end.pdf"
    if k == 7:
        kw["still"] = out / "scene7_mirror_test_end.pdf"
    SCENES[k](nets, ctx, out, fps, ffmpeg, **kw)
    return k, list(CHECKS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default=None, help="default: <data-dir>/render")
    p.add_argument("--scenes", default="0,1,2,3,4,5,6,7")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
    out = Path(a.out_dir or Path(a.data_dir) / "render")
    out.mkdir(parents=True, exist_ok=True)
    load(a.data_dir)                                # the shared checks, once, before any rendering
    header_checks = list(CHECKS)
    scenes = [int(s) for s in a.scenes.split(",")]
    jobs = [(k, a.data_dir, out, a.fps, ffmpeg) for k in scenes]
    with multiprocessing.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        results = sorted(pool.map(run_scene, jobs))
    with open(out / "checks.txt", "w") as fh:
        fh.write("\n".join(header_checks) + "\n")
        for k, lines in results:
            fh.write(f"\n# scene {k}\n" + "\n".join(lines) + "\n")
    print(f"[done] {len(results)} scenes -> {out}; checks in {out / 'checks.txt'}")


if __name__ == "__main__":
    main()
