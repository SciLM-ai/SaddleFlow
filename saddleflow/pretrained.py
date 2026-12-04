"""Load the released SaddleFlow model and propose saddle points for ASE structures.

    from saddleflow import SaddleFlow
    sf = SaddleFlow.from_pretrained()               # SciLM/SaddleFlow on the Hugging Face Hub
    guesses = sf.propose(atoms, n=8, seed=0)        # list of ase.Atoms, one per noise draw

Each proposal starts from the input structure plus Gaussian noise on its mobile atoms (or on the atoms given
in `atoms_to_move`) and integrates the flow; with the released defaults this is five passes of four Euler steps
(20 network evaluations), each pass restarting at t = 0 from the previous endpoint. A model with a per-atom flag
input (`config["flag"]`, SaddleFlow FM2) is also told which atoms were displaced. The proposals are starting
points for a saddle optimizer: `saddleflow.search.find_saddles` and `SaddleFlowSearch` run Sella on them.
`propose(..., traj_bias=...)` turns later draws away from the trajectories of earlier ones (metadynamics-style hills;
saddleflow.flow.traj_bias).
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from ase import Atoms
from ase.constraints import FixAtoms
from fairchem.core.datasets.collaters.simple_collater import data_list_collater

from .data.transforms import mic_displacement, wrap_positions
from .flow.matching import apply_output_projections, build_atomic_data
from .models.time_filmed_backbone import TimeFiLMBackbone
from .models.velocity_head import VelocityHead
from .models.conv_layer_separation import CONFIG_KEY as SEPARATION_KEY, check_mode

DEFAULT_REPO = "SciLM/SaddleFlow"
CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"

# Backbone overrides that fairchem's default inference settings apply when the model is loaded with
# get_predict_unit (models/uma/escn_md.py::build_inference_settings); training used that path, so the
# rebuilt backbone must use them too.
_INFERENCE_OVERRIDES = {"always_use_pbc": False, "otf_graph": True, "radius_pbc_version": 2,
                        "activation_checkpointing": True, "use_quaternion_wigner": True}


@contextlib.contextmanager
def _no_tf32():
    """Run in strict fp32: TF32 matmuls move flow endpoints enough to change the saddle they lead to."""
    if not torch.cuda.is_available():
        yield
        return
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


class SaddleFlow(nn.Module):
    """Unconditional SaddleFlow: a fine-tuned UMA backbone with time-FiLM and an equivariant velocity head.

    `config` holds the UMA backbone configuration (`backbone`), the blocks that carry a time-FiLM
    (`film_blocks`), the head depth (`head_depth`), the tasks the model was trained on (`tasks`, with any
    remapping such as oc22 -> oc20), the inference defaults (`inference`), whether the backbone takes a per-atom
    flag of the displaced atoms (`flag`), whether its conv layers are separated (`conv_layer_separation`, absent
    for no; saddleflow.models.conv_layer_separation) and whether it takes a soft-mode condition (`soft_condition`,
    absent for no; saddleflow.flow.soft_modes). `mode` says which of the conv-layer variants the loaded model runs.
    A uma_o3 backbone (`pseudo_channels` > 0 in `backbone`) may also set its nonlinearity switches there
    (`pseudo_gate`, `pseudo_scalar_act`, `pseudo_norm`), and at the top level `pseudo_film_l0` (TimeFiLM's
    pseudo_l0) and `head_pseudo` (the parity velocity head); absent, each is the original uma_o3's behaviour.
    """

    def __init__(self, config: dict):
        super().__init__()
        if config["backbone"].get("pseudo_channels", 0) > 0:
            # mirror-equivariant backbone with pseudo channels (saddleflow.models.uma_o3)
            from .models.uma_o3.escn_moe import eSCNMDMoeBackbone
        else:
            from fairchem.core.models.uma.escn_moe import eSCNMDMoeBackbone

        self.config = config
        raw = eSCNMDMoeBackbone(**{**config["backbone"], **_INFERENCE_OVERRIDES})
        self.backbone = TimeFiLMBackbone(raw, inject_block_indices=list(config["film_blocks"]),
                                         inject_force=False, inject_flag=bool(config.get("flag", False)),
                                         inject_hint=bool(config.get("soft_condition")),
                                         conv_layer_separation=bool(config.get(SEPARATION_KEY, False)),
                                         pseudo_film_l0=config.get("pseudo_film_l0", "scale"))
        head_pseudo = bool(config.get("head_pseudo", False))
        self.velocity_head = VelocityHead(sphere_channels=raw.sphere_channels, input_lmax=raw.lmax,
                                          depth=int(config["head_depth"]), head_pseudo=head_pseudo,
                                          pseudo_channels=getattr(raw, "pseudo_channels", 0) if head_pseudo else 0,
                                          pseudo_scalar_act=config["backbone"].get("pseudo_scalar_act", "odd"))
        self.eval()

    @classmethod
    def from_pretrained(cls, repo_id_or_path: str = DEFAULT_REPO, *, revision: str | None = None,
                        device: str | torch.device | None = None, token: str | bool | None = None,
                        cache_dir: str | None = None, add_parity_gate: bool = False) -> SaddleFlow:
        """Build the model from a Hub repository (default `SciLM/SaddleFlow`) or a local directory
        holding `config.json` and `model.safetensors`.

        add_parity_gate: load a uma_o3 release saved without the pseudoscalar gate into a model with it
        (pseudo_gate="parity"). The gate's weights (`fc_m0_p_gate`, `scalar_mlp_p`) are the only keys allowed to be
        missing and stay at their zero initialisation, so the loaded model computes what the release does. The other
        switches keep the release's values: its per-atom pseudo channels are not zero, so turning on the paired forms
        would change its function."""
        from safetensors.torch import load_file

        path = Path(repo_id_or_path)
        if path.is_dir():
            cfg_file, w_file = path / CONFIG_NAME, path / WEIGHTS_NAME
        else:
            from huggingface_hub import hf_hub_download
            kw = {"revision": revision, "token": token, "cache_dir": cache_dir}
            cfg_file = hf_hub_download(repo_id_or_path, CONFIG_NAME, **kw)
            w_file = hf_hub_download(repo_id_or_path, WEIGHTS_NAME, **kw)
        config = json.loads(Path(cfg_file).read_text())
        if add_parity_gate:
            if config["backbone"].get("pseudo_channels", 0) <= 0:
                raise ValueError("add_parity_gate needs a uma_o3 release (pseudo_channels > 0)")
            config["backbone"] = {**config["backbone"], "pseudo_gate": "parity"}
        model = cls(config)
        state = load_file(str(w_file))
        if any(".fc_p." in k for k in state):
            # a uma_o3 release saved before the merged layout of its SO(2) convolutions
            from .models.uma_o3.layout import from_split_layout
            state = from_split_layout(model, state)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys in {w_file}: {unexpected[:5]}")
        # The time-FiLM wrapper keeps a `film` alias of its last FiLM; nothing else may be missing.
        missing = [k for k in missing if not k.startswith("backbone.film.")]
        if add_parity_gate:         # the new gate weights, left at zero (the function is the release's)
            missing = [k for k in missing if not any(f".{n}." in k for n in ("fc_m0_p_gate", "scalar_mlp_p"))]
        if missing:
            raise RuntimeError(f"missing keys in {w_file}: {missing[:5]}")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return model.to(device).eval()

    @property
    def mode(self) -> str:
        """"stock" or "conv_layer_separation", checked against the config."""
        return check_mode(self.backbone, bool(self.config.get(SEPARATION_KEY, False)))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _task(self, atoms: Atoms, task_name: str | None) -> tuple[str, str]:
        """Return (task, task the backbone is routed through); e.g. oc22 is routed through oc20."""
        task = task_name or atoms.info.get("task_name") or self.config["tasks"]["default"]
        if task not in self.config["tasks"]["map"]:
            raise ValueError(f"task {task!r}: SaddleFlow was trained on {sorted(self.config['tasks']['map'])} "
                             f"(omat for bulk materials, oc20/oc22 for catalyst surfaces)")
        return task, self.config["tasks"]["map"][task]

    def _record(self, atoms: Atoms, task_name: str | None) -> dict:
        fixed = np.zeros(len(atoms), dtype=bool)
        for c in atoms.constraints:
            if isinstance(c, FixAtoms):
                fixed[c.get_indices()] = True
        task, routed = self._task(atoms, task_name)
        return {"Z": torch.as_tensor(atoms.get_atomic_numbers(), dtype=torch.long),
                "cell": torch.as_tensor(np.asarray(atoms.get_cell()), dtype=torch.float32),
                "fixed": torch.as_tensor(fixed), "task_name": routed, "task": task,
                "charge": int(atoms.info.get("charge", 0)), "spin": int(atoms.info.get("spin", 0))}

    @torch.no_grad()
    def _integrate(self, xs: list[torch.Tensor], recs: list[dict], steps: int,
                   conditions: list[torch.Tensor] | None = None, hook=None) -> list[torch.Tensor]:
        """`steps` forward-Euler steps from t = 0 to 1 for a batch of systems (one network call per step).
        `conditions`: per-system (N, 3) soft-mode conditions, for a model with a condition input (zero if None).
        `hook(xs, vs, k)`, if given, returns the per-system velocities to use at step k (saddleflow.flow.traj_bias)."""
        dev, B = self.device, len(xs)
        sizes = [int(r["Z"].shape[0]) for r in recs]
        fixed = torch.cat([r["fixed"] for r in recs]).to(dev)
        flag = torch.cat([r["flag"] for r in recs]).float().to(dev) if self.backbone.inject_flag else None
        hint = None
        if self.backbone.inject_hint:
            hint = (torch.cat(conditions) if conditions is not None else torch.zeros(sum(sizes), 3)).float().to(dev)
        for k in range(steps):
            t = torch.full((B,), k / steps, dtype=torch.float32, device=dev)
            data = [build_atomic_data(x, r["Z"], r["cell"], r["task_name"], r["charge"], r["spin"], r["fixed"])
                    for x, r in zip(xs, recs)]
            batch = data_list_collater(data, otf_graph=True).to(dev)
            emb = self.backbone(batch, t, batch.batch, hint=hint, flag=flag)
            v = self.velocity_head(emb["node_embedding"], t, batch.batch, x_pseudo=emb.get("node_embedding_pseudo"))
            vs = torch.split(apply_output_projections(v, fixed, batch.batch, B).cpu().float(), sizes)
            if hook is not None:
                vs = hook(xs, vs, k)
            xs = [wrap_positions(x + dv / steps, r["cell"]) for x, dv, r in zip(xs, vs, recs)]
        return xs

    def propose(self, atoms: Atoms | Sequence[Atoms], n: int = 1, *, sigma: float | None = None,
                passes: int | None = None, steps: int | None = None, seed: int | None = None,
                task_name: str | None = None, batch_size: int = 16, return_passes: bool = False,
                atoms_to_move: Sequence[int] | Sequence[Sequence[int]] | None = None,
                radius: float | None = None, condition=None, traj_bias=None,
                draws: Sequence[int] | None = None) -> list[Atoms] | list[list[Atoms]]:
        """Propose `n` saddle points for each input structure.

        Args:
            atoms: one structure or a list; periodic cells, FixAtoms constraints respected.
            n: noise draws per structure; different draws can lead to different saddles.
            sigma: Gaussian noise (A) added to the mobile atoms of the start. Defaults to the training
                value (0.3 A); larger values are refused because the model degrades sharply beyond it.
            passes, steps: flow passes and Euler steps per pass (default 5 x 4).
            seed: seed for the noise draws (reproducible proposals).
            task_name: UMA task, `omat` (bulk), `oc20` or `oc22` (surfaces); else `atoms.info['task_name']`,
                else `omat`.
            batch_size: systems per network call.
            return_passes: also return the endpoint after every pass (`info['passes']`, shape (passes+1, N, 3)).
            atoms_to_move: the atoms that get the noise (and the flag, for a model with a flag input); None is every
                mobile atom. One list of indices for every structure, or one list per structure.
            radius: with `atoms_to_move`, use instead every mobile atom within `radius` (A, minimum image) of those
                atoms (an atom of interest and a cutoff).
            condition: soft-mode condition, for a model whose config has `soft_condition` (otherwise refused): an
                (N, 3) field for every draw, or an (n, N, 3) array of one field per draw (e.g. from
                saddleflow.flow.soft_modes.random_condition); for a list of structures, one of these per structure.
                None runs the model with the zero field ("no condition").
            traj_bias: off when None. A `saddleflow.flow.traj_bias.TrajBias` (its hills persist across calls) or a
                dictionary of its settings (`on`, `width`, `strength`, `length`, `max_push`, `tempering`, `deposit`,
                `profile`, `passes`, `steps`, `symmetries`; hills for this call only): every draw is turned away
                from the trajectories of the draws of earlier batches of the same structure, so with it the result
                depends on `batch_size`.
            draws: run only these draws, as positions in the order structure by structure, draw by draw (draw d of
                structure i is i * n + d); the others are left None. Every draw keeps the noise it has in the full
                run, so a long run can be split into pieces that give the same proposals (with the trajectory bias,
                start each piece at a multiple of `batch_size` and continue from the previous piece's hills).

        Returns:
            For one input structure, a list of `n` structures; for a list, one such list per structure.
            Each proposal keeps the input's cell, numbers and constraints and records the settings in `info`.
        """
        inf = self.config["inference"]
        sigma = float(inf["sigma"] if sigma is None else sigma)
        passes = int(inf["passes"] if passes is None else passes)
        steps = int(inf["steps"] if steps is None else steps)
        if sigma > inf["sigma"] + 1e-9:
            raise ValueError(f"sigma={sigma} exceeds the training noise {inf['sigma']} A; "
                             f"the model degrades sharply when run wider than it was trained")
        single = isinstance(atoms, Atoms)
        structures = [atoms] if single else list(atoms)
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        if condition is not None and not self.backbone.inject_hint:
            raise ValueError("condition was given, but this model has no soft-mode condition input")
        conds = None
        if condition is not None:
            per = [condition] if single else list(condition)
            if len(per) != len(structures):
                raise ValueError(f"condition: {len(per)} entries for {len(structures)} structures")
            conds = []
            for c, at in zip(per, structures):
                c = torch.as_tensor(np.asarray(c), dtype=torch.float32)
                c = c.expand(n, -1, -1) if c.dim() == 2 else c
                if tuple(c.shape) != (n, len(at), 3):
                    raise ValueError(f"condition of shape {tuple(c.shape)}, expected ({len(at)}, 3) or ({n}, {len(at)}, 3)")
                conds.append(c)

        jobs = []                                            # (structure index, draw, record, start, condition)
        per_structure = atoms_to_move is not None and len(atoms_to_move) and not np.isscalar(atoms_to_move[0])
        for i, at in enumerate(structures):
            rec = self._record(at, task_name)
            pos = torch.as_tensor(at.get_positions(), dtype=torch.float32)
            moved = ~rec["fixed"]
            if atoms_to_move is not None:
                chosen = torch.as_tensor(atoms_to_move[i] if per_structure else atoms_to_move, dtype=torch.long)
                if radius is None:
                    moved = moved & torch.zeros_like(moved).index_fill(0, chosen, True)
                else:
                    near = torch.stack([mic_displacement(pos, pos[c].expand_as(pos), rec["cell"]).norm(dim=1) <= radius
                                        for c in chosen.tolist()]).any(0)
                    moved = moved & near
            rec["flag"] = moved
            for d in range(n):
                noise = torch.randn(pos.shape, generator=gen) if gen is not None else torch.randn(pos.shape)
                noise = noise * moved.float().unsqueeze(1)
                if self.backbone.inject_flag and not bool(rec["fixed"].any()) and bool(moved.all()):
                    noise = noise - noise.mean(0)            # every atom noised, no anchor: no rigid shift (as trained)
                jobs.append((i, d, rec, wrap_positions(pos + sigma * noise, rec["cell"]),
                             conds[i][d] if conds is not None else None))
        if draws is not None:                                # the noise of every draw is drawn above, in order
            jobs = [jobs[k] for k in draws]

        bias = None
        if traj_bias is not None:
            from .flow.traj_bias import TrajBias
            bias = TrajBias.from_config(traj_bias, device=self.device)
            keys = [bias.register(at) for at in structures]

        out = [[None] * n for _ in structures]
        with _no_tf32():
            for s0 in range(0, len(jobs), batch_size):
                chunk = jobs[s0:s0 + batch_size]
                xs, recs = [j[3].clone() for j in chunk], [j[2] for j in chunk]
                cond = [j[4] for j in chunk] if conds is not None else None
                trace = [[x.numpy().copy()] for x in xs] if return_passes else None
                hook = None
                if bias is not None:
                    bkeys = [keys[j[0]] for j in chunk]
                    stats = [bias.new_stats(k) for k in bkeys]
                    paths = [[] for _ in chunk]

                    def hook(xs, vs, k, bkeys=bkeys, stats=stats, paths=paths):
                        if bias.steps is not None and k not in bias.steps:
                            return vs
                        out_vs = []
                        for j, (x, v) in enumerate(zip(xs, vs)):
                            v_new, point = bias.step(bkeys[j], x, v, k / steps, steps, stats[j])
                            paths[j].append(point)
                            out_vs.append(v_new)
                        return out_vs
                for p in range(passes):
                    xs = self._integrate(xs, recs, steps, conditions=cond,
                                         hook=hook if bias is not None and p in bias.passes else None)
                    if return_passes:
                        for tr, x in zip(trace, xs):
                            tr.append(x.numpy().copy())
                for j, (i, d, rec, _, c) in enumerate(chunk):
                    prop = structures[i].copy()
                    prop.calc = None
                    prop.set_positions(xs[j].numpy().astype(float), apply_constraint=False)
                    prop.info.update(saddleflow_draw=d, saddleflow_sigma=sigma, saddleflow_passes=passes,
                                     saddleflow_steps=steps, task_name=rec["task"])
                    if seed is not None:
                        prop.info["saddleflow_seed"] = seed
                    if atoms_to_move is not None:
                        prop.info["saddleflow_atoms"] = np.flatnonzero(rec["flag"].numpy())
                    if return_passes:
                        prop.info["passes"] = np.stack(trace[j], 0)
                    if c is not None:
                        prop.info["saddleflow_condition"] = c.numpy().copy()
                    if bias is not None:
                        stats[j]["traj_bias_nearest_end"] = bias.nearest(bkeys[j], xs[j])
                        prop.info.update(stats[j])
                    out[i][d] = prop
                if bias is not None:                                # this batch's hills, for the later batches
                    for k, path, x in zip(bkeys, paths, xs):
                        bias.finish(k, path, x)
        return out[0] if single else out
