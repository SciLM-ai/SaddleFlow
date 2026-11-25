"""Trajectory bias for SaddleFlow inference: metadynamics-style hills along the flow paths earlier draws took.

Metadynamics fills the regions a simulation has already visited with hills of bias, so that the system moves on to new
ones. Here the visits are the earlier draws' flow trajectories, seen from the input structure R that every draw of it
starts from. The collective variable is the direction of the displacement d = x - R over the mobile atoms: every
finished draw leaves hills at the directions its trajectory passed through, and a run of hills along a trajectory is,
seen from R, a cone around it. A later draw heading into a cone is turned away from it. Nothing is trained, and nothing
runs unless `SaddleFlow.propose(..., traj_bias=...)` is given settings:

    props = model.propose(atoms, n=64, seed=0, traj_bias={"width": 20, "strength": 10})
    bias = TrajBias(width=20)                         # or keep the hills across calls (and save them)
    for r in range(rounds):
        props = model.propose(atoms, n=16, seed=r, traj_bias=bias)
    bias.save("hills.npz")

Which point is biased (`on`):
    prediction  the model's predicted endpoint x_hat = x + (1 - t) v at each biased Euler step (default). Early in the
                flow the state is mostly start noise (on an Al(100) surface with a 4 A ball, about 1.6 A of noise
                against a hop of about 3 A), while x_hat already carries the hop the model is heading for.
    state       the state x itself: a literal tube around the earlier trajectories.

The push at a biased step:
    d = MIC(point - R) over the mobile atoms (zero on fixed atoms; mean-free in a system with no fixed atom), r = |d|
    alpha_k = the angle between d and hill k, which pushes d straight away from its direction with strength
        cone      h_k exp(-alpha_k^2 / 2 w^2): strongest at the centre (the hill's potential falls linearly with angle
                  there, a cone) with Gaussian tails (default)
        gaussian  h_k (alpha_k / w) exp((1 - alpha_k^2 / w^2) / 2): the slope of a Gaussian hill, as in metadynamics,
                  zero at the centre and largest (h_k) at alpha_k = w
      and nothing beyond 4 w.
    The pushes add up to a turn of d, by `strength` degrees per unit of summed push, times 1 - exp(-r / length): the bias
    grows as the point leaves R (a displacement much shorter than `length` has no reliable direction).
    The turn is a rotation: it changes where d points, never its length.
    It is capped so the point moves at most `max_push` times the model's own move ((1 - t)|v| for the prediction,
    |v| / steps for the state): the bias adds to the model's field, it does not replace it (SPELL's failures pushed
    about three times the model's move).
    The velocity is changed so that the step goes to the turned point: v + delta / (1 - t) for the prediction (the step
    then heads for the turned endpoint), v + delta * steps for the state (the state is turned, then stepped).

The hills (after each batch of draws, for every draw of the batch):
    `deposit="path"`  at the biased point of every biased step (as turned) and at the final endpoint
    `deposit="endpoint"`  at the final endpoint only
    height = (1 - exp(-r / length)) exp(-V(u) / tempering), V(u) = sum_k h_k exp(-alpha_k^2 / 2 w^2) the bias already
    at that direction: well-tempered metadynamics, where hills shrink where bias has built up, so the bias stays
    bounded. `tempering=0` gives full-height hills (plain metadynamics). A hill within a tenth of a width of an
    existing one adds its height to it, so repeated visits do not grow the store.
    `symmetries`: copies of every hill under operations that map R onto itself ((perm, rot): atom i's displacement
    goes to atom perm[i], rotated by rot), so a hop also blocks its symmetric copies (e.g. the same hop at another
    orientation).

Draws of a batch do not see each other's hills (they are dropped after the batch); every draw sees the hills of every
earlier batch of the same structure (structures are matched by content: numbers, positions and cell). Each proposal
records in `info`: `traj_bias_steps` (biased steps with a push), `traj_bias_turn` (total turn, degrees),
`traj_bias_max_ratio` (largest push / model move), `traj_bias_capped` (steps the cap bound), `traj_bias_hills` (hills
when it was drawn), `traj_bias_nearest_start` and `traj_bias_nearest_end` (angle from the first biased point and from
the endpoint to the nearest hill, degrees; nan without hills).

The push is built from displacements and their dot products only, so it rotates with the structure.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from ..data.transforms import mic_displacement

DEFAULTS = {"on": "prediction", "width": 20.0, "strength": 10.0, "length": 1.0, "max_push": 0.3, "tempering": 1.0,
            "deposit": "path", "profile": "cone", "passes": (0,), "steps": None}
CHOICES = {"on": ("prediction", "state"), "deposit": ("path", "endpoint"), "profile": ("cone", "gaussian")}
CUTOFF = 4.0            # widths: a hill does nothing beyond this angle
MERGE = 0.1             # widths: a new hill this close to an existing one adds its height to it
TINY = 1e-8             # A: a displacement this short has no direction


def _fixed_mask(atoms: Atoms) -> np.ndarray:
    fixed = np.zeros(len(atoms), dtype=bool)
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            fixed[c.get_indices()] = True
    return fixed


class TrajBias:
    """Hills of bias along earlier draws' flow trajectories, per input structure; see the module docstring.

    Args (None takes the default):
        on: "prediction" (the predicted endpoint, default) or "state".
        width: hill width w (degrees, 20).
        strength: turn (degrees) per biased step for a summed push of 1 far from R (10).
        length: the bias grows as 1 - exp(-r / length) with the distance r (A) of the point from R (1.0).
        max_push: the largest move of the point, as a fraction of the model's own move (0.3).
        tempering: well-tempered hill heights exp(-V / tempering); 0 for full-height hills (1.0).
        deposit: "path" (every biased point and the endpoint, default) or "endpoint".
        profile: "cone" (push strongest at a hill's centre, default) or "gaussian" (the slope of a Gaussian hill).
        passes: flow passes that are biased, 0-based ((0,): the first; the later passes refine freely).
        steps: Euler steps within those passes that are biased (all).
        symmetries: [(perm, rot)] operations that map the input structure onto itself; hills are copied under each.
        device: where the hills live and the push is computed ("cpu"; propose() puts a TrajBias it builds from a
            dictionary on the model's device). Thousands of hills (with symmetry copies, tens of thousands) are cheap
            on a GPU.
    """

    def __init__(self, *, on=None, width=None, strength=None, length=None, max_push=None, tempering=None,
                 deposit=None, profile=None, passes=None, steps=None, symmetries=None, device="cpu"):
        given = dict(on=on, width=width, strength=strength, length=length, max_push=max_push, tempering=tempering,
                     deposit=deposit, profile=profile, passes=passes, steps=steps)
        cfg = {k: (v if v is not None else DEFAULTS[k]) for k, v in given.items()}
        for k, allowed in CHOICES.items():
            if cfg[k] not in allowed:
                raise ValueError(f"traj_bias {k} must be one of {allowed}, got {cfg[k]!r}")
        if cfg["width"] <= 0 or cfg["length"] <= 0 or cfg["strength"] < 0 or cfg["max_push"] < 0 or cfg["tempering"] < 0:
            raise ValueError("traj_bias needs width > 0, length > 0, strength >= 0, max_push >= 0, tempering >= 0")
        self.on, self.deposit_mode, self.profile = cfg["on"], cfg["deposit"], cfg["profile"]
        self.width = math.radians(float(cfg["width"]))
        self.strength = math.radians(float(cfg["strength"]))
        self.length, self.max_push, self.tempering = float(cfg["length"]), float(cfg["max_push"]), float(cfg["tempering"])
        self.passes = {int(p) for p in cfg["passes"]}
        self.steps = None if cfg["steps"] is None else {int(s) for s in cfg["steps"]}
        self._cfg = {**cfg, "passes": sorted(self.passes), "steps": None if self.steps is None else sorted(self.steps)}
        self.device = torch.device(device)
        self.symmetries = [(torch.as_tensor(np.asarray(p), dtype=torch.long, device=self.device),
                            torch.as_tensor(np.asarray(m), dtype=torch.float64, device=self.device))
                           for p, m in (symmetries or [])]
        self._groups: dict[str, dict] = {}

    # ------------------------------------------------------------------ construction and state
    @classmethod
    def from_config(cls, traj_bias, device="cpu") -> TrajBias:
        """A TrajBias as is, or one built from a dictionary of the constructor's arguments (on `device` unless the
        dictionary names one)."""
        if isinstance(traj_bias, TrajBias):
            return traj_bias
        unknown = set(traj_bias) - set(DEFAULTS) - {"symmetries", "device"}
        if unknown:
            raise ValueError(f"unknown traj_bias keys {sorted(unknown)}; allowed: "
                             f"{sorted(DEFAULTS) + ['device', 'symmetries']}")
        return cls(**{"device": device, **traj_bias})

    def config(self) -> dict:
        """The settings (angles in degrees), for logs and saved hills."""
        return dict(self._cfg)

    @staticmethod
    def key(atoms: Atoms) -> str:
        """Which hills a structure uses: one set per distinct structure (numbers, positions, cell)."""
        h = hashlib.sha1()
        h.update(np.asarray(atoms.get_atomic_numbers(), dtype=np.int64).tobytes())
        h.update(np.round(np.asarray(atoms.get_positions(), dtype=np.float64), 4).tobytes())
        h.update(np.round(np.asarray(atoms.get_cell(), dtype=np.float64), 4).tobytes())
        return h.hexdigest()[:16]

    def register(self, atoms: Atoms) -> str:
        """Start (or find) the hill set of a structure; returns its key."""
        k = self.key(atoms)
        if k not in self._groups:
            n = len(atoms)
            for perm, rot in self.symmetries:
                if perm.shape != (n,) or rot.shape != (3, 3):
                    raise ValueError(f"a symmetry has perm {tuple(perm.shape)} and rot {tuple(rot.shape)}; the "
                                     f"structure has {n} atoms")
            self._groups[k] = self._group(atoms.get_positions(), np.asarray(atoms.get_cell()), _fixed_mask(atoms))
        return k

    def _group(self, anchor, cell, fixed, u=None, h=None) -> dict:
        dev = self.device
        n = len(anchor)
        g = {"anchor": torch.as_tensor(np.asarray(anchor), dtype=torch.float32, device=dev),
             "cell": torch.as_tensor(np.asarray(cell), dtype=torch.float32, device=dev),
             "fixed": torch.as_tensor(np.asarray(fixed), dtype=torch.bool, device=dev),
             "buf_u": torch.zeros(64, 3 * n, dtype=torch.float64, device=dev),
             "buf_h": torch.zeros(64, dtype=torch.float64, device=dev), "n": 0}
        if u is not None:
            for row, height in zip(np.asarray(u), np.asarray(h)):
                self._append(g, torch.as_tensor(row, dtype=torch.float64, device=dev), float(height))
        return g

    @staticmethod
    def _u(g: dict) -> torch.Tensor:
        return g["buf_u"][: g["n"]]

    @staticmethod
    def _h(g: dict) -> torch.Tensor:
        return g["buf_h"][: g["n"]]

    def hills(self, key: str) -> int:
        return int(self._groups[key]["n"])

    def save(self, path) -> None:
        """The settings and every structure's hills, as .npz (with a JSON header)."""
        arrays = {"config": np.array(json.dumps(self.config()))}
        for i, (k, g) in enumerate(self._groups.items()):
            arrays.update({f"{i}_key": np.array(k), f"{i}_anchor": g["anchor"].cpu().numpy(),
                           f"{i}_cell": g["cell"].cpu().numpy(), f"{i}_fixed": g["fixed"].cpu().numpy(),
                           f"{i}_u": self._u(g).cpu().numpy(), f"{i}_h": self._h(g).cpu().numpy()})
        np.savez(Path(path), **arrays)

    @classmethod
    def load(cls, path, symmetries=None, device="cpu") -> TrajBias:
        """A TrajBias with the settings and hills of `save` (symmetries are not saved; pass them again)."""
        z = np.load(Path(path), allow_pickle=False)
        bias = cls(**json.loads(str(z["config"])), symmetries=symmetries, device=device)
        i = 0
        while f"{i}_key" in z:
            bias._groups[str(z[f"{i}_key"])] = bias._group(z[f"{i}_anchor"], z[f"{i}_cell"], z[f"{i}_fixed"],
                                                           z[f"{i}_u"], z[f"{i}_h"])
            i += 1
        return bias

    # ------------------------------------------------------------------ geometry
    def _displacement(self, g: dict, pos: torch.Tensor) -> torch.Tensor:
        """MIC(pos - R) over the mobile atoms, flattened, float64."""
        d = mic_displacement(pos.to(self.device), g["anchor"], g["cell"]).double()
        d[g["fixed"]] = 0.0
        if not bool(g["fixed"].any()):
            d = d - d.mean(0)                        # a rigid shift of the whole cell is not a displacement
        return d.reshape(-1)

    def _envelope(self, r: float) -> float:
        return 1.0 - math.exp(-r / self.length)

    def _angles(self, g: dict, unit: torch.Tensor):
        """(cosines, angles) between `unit` and every hill direction."""
        c = (self._u(g) @ unit).clamp(-1.0, 1.0)
        return c, torch.arccos(c)

    def _density(self, g: dict, unit: torch.Tensor) -> float:
        """V(u): the hill heights already at a direction (Gaussian in angle, nothing beyond CUTOFF widths)."""
        if g["n"] == 0:
            return 0.0
        _, a = self._angles(g, unit)
        w = torch.where(a < CUTOFF * self.width, torch.exp(-0.5 * (a / self.width) ** 2), torch.zeros_like(a))
        return float((self._h(g) * w).sum())

    def nearest(self, key: str, pos: torch.Tensor) -> float:
        """Angle (degrees) from pos - R to the nearest hill; nan without hills or displacement."""
        g = self._groups[key]
        d = self._displacement(g, pos)
        r = float(d.norm())
        if g["n"] == 0 or r < TINY:
            return float("nan")
        return math.degrees(float(self._angles(g, d / r)[1].min()))

    def turn(self, key: str, point: torch.Tensor, move: float):
        """The change of `point` (N, 3) the hills ask for, capped at max_push * move: (delta or None, stats)."""
        g = self._groups[key]
        stats = {"turn": 0.0, "ratio": 0.0, "capped": False, "nearest": float("nan")}
        if g["n"] == 0 or self.strength == 0.0:
            return None, stats
        d = self._displacement(g, point)
        r = float(d.norm())
        if r < TINY:
            return None, stats
        unit = d / r
        c, a = self._angles(g, unit)
        stats["nearest"] = math.degrees(float(a.min()))
        near = a < CUTOFF * self.width
        if not bool(near.any()):
            return None, stats
        u, c, a, h = self._u(g)[near], c[near], a[near], self._h(g)[near]
        x = a / self.width
        f = h * (torch.exp(-0.5 * x ** 2) if self.profile == "cone" else x * torch.exp(0.5 * (1.0 - x ** 2)))
        away = c[:, None] * unit[None, :] - u               # perpendicular to d, away from each hill; |away| = sin(a)
        s = away.norm(dim=1)
        ok = s > 1e-9                                       # a hill exactly along d (or opposite) has no direction
        if not bool(ok.any()):
            return None, stats
        push = ((f[ok] / s[ok])[:, None] * away[ok]).sum(0)
        size = float(push.norm())
        if size < 1e-12:
            return None, stats
        angle = self.strength * self._envelope(r) * size
        cap = self.max_push * move
        limit = 2.0 * math.asin(min(1.0, cap / (2.0 * r)))  # a rotation by `limit` moves the point by exactly `cap`
        if angle > limit:
            angle, stats["capped"] = limit, True
        angle = min(angle, math.pi)
        if angle <= 0.0:
            return None, stats
        e = push / size
        delta = (r * (math.cos(angle) * unit + math.sin(angle) * e) - d).reshape(-1, 3).float().cpu()
        stats["turn"] = math.degrees(angle)
        stats["ratio"] = float(delta.norm()) / max(move, 1e-12)
        return delta, stats

    # ------------------------------------------------------------------ inference hooks
    def new_stats(self, key: str) -> dict:
        return {"traj_bias_steps": 0, "traj_bias_turn": 0.0, "traj_bias_max_ratio": 0.0, "traj_bias_capped": 0,
                "traj_bias_hills": self.hills(key), "traj_bias_nearest_start": float("nan"),
                "traj_bias_nearest_end": float("nan")}

    def step(self, key: str, x: torch.Tensor, v: torch.Tensor, t: float, steps: int, stats: dict):
        """One biased Euler step of one system: (velocity to use, the biased point as turned)."""
        if self.on == "prediction":
            point, move = x + (1.0 - t) * v, (1.0 - t) * float(v.norm())
        else:
            point, move = x, float(v.norm()) / steps
        delta, st = self.turn(key, point, move)
        if math.isnan(stats["traj_bias_nearest_start"]):
            stats["traj_bias_nearest_start"] = st["nearest"]
        if delta is None:
            return v, point
        stats["traj_bias_steps"] += 1
        stats["traj_bias_turn"] += st["turn"]
        stats["traj_bias_max_ratio"] = max(stats["traj_bias_max_ratio"], st["ratio"])
        stats["traj_bias_capped"] += int(st["capped"])
        v_new = v + delta / (1.0 - t) if self.on == "prediction" else v + delta * steps
        return v_new, point + delta

    def finish(self, key: str, path: list[torch.Tensor], endpoint: torch.Tensor) -> list[float]:
        """After a draw: drop its hills (at its biased points, as turned, and its endpoint; or the endpoint only)."""
        return self.deposit(key, (list(path) if self.deposit_mode == "path" else []) + [endpoint])

    def deposit(self, key: str, points, height: float = 1.0) -> list[float]:
        """Drop hills at the directions of `points` ((N, 3) positions or ase.Atoms) and their symmetric copies;
        returns the heights (well-tempered, times the distance envelope)."""
        g = self._groups[key]
        out = []
        for p in points:
            pos = torch.as_tensor(np.asarray(p.get_positions() if hasattr(p, "get_positions") else p),
                                  dtype=torch.float32)
            d = self._displacement(g, pos)
            r = float(d.norm())
            if r < TINY:
                out.append(0.0)
                continue
            unit = d / r
            h = height * self._envelope(r)
            if self.tempering > 0:
                h *= math.exp(-self._density(g, unit) / self.tempering)
            for u in [unit] + self._copies(g, unit):
                self._add(g, u, h)
            out.append(h)
        return out

    def _copies(self, g: dict, unit: torch.Tensor) -> list[torch.Tensor]:
        n = unit.numel() // 3
        out = []
        for perm, rot in self.symmetries:
            u = torch.zeros(n, 3, dtype=torch.float64, device=self.device)
            u[perm] = unit.reshape(n, 3) @ rot.T
            u[g["fixed"]] = 0.0
            norm = float(u.norm())
            if norm < TINY or float(u.reshape(-1) @ unit) / norm > math.cos(MERGE * self.width):
                continue                                    # the identity, or an operation that leaves this hop alone
            out.append(u.reshape(-1) / norm)
        return out

    def _add(self, g: dict, unit: torch.Tensor, h: float) -> None:
        if h <= 0.0:
            return
        if g["n"]:
            c = self._u(g) @ unit
            k = int(c.argmax())
            if float(c[k]) > math.cos(MERGE * self.width):
                g["buf_h"][k] += h
                return
        self._append(g, unit, h)

    @staticmethod
    def _append(g: dict, unit: torch.Tensor, h: float) -> None:
        if g["n"] == g["buf_h"].shape[0]:                  # grow by doubling: no copy of every hill per hill
            g["buf_u"] = torch.cat([g["buf_u"], torch.zeros_like(g["buf_u"])])
            g["buf_h"] = torch.cat([g["buf_h"], torch.zeros_like(g["buf_h"])])
        g["buf_u"][g["n"]] = unit
        g["buf_h"][g["n"]] = h
        g["n"] += 1
