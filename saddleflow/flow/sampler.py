"""
Forward-Euler integrator for flow-matching inference.

Given a reactant structure, draws `n_perturbations` independent Gaussian starts
(`x_0 = r_R + ε_rs_pert`), then integrates each trajectory forward under the
velocity field `v_θ(x_t, t)` for `K` uniform Euler steps. Output is a
`(n_perturbations, N, 3)` tensor of candidate saddles. Clustering / Hungarian
matching against reference TSs is done downstream in `utils/eval.py`.

All `n_perturbations` trajectories are batched into a single AtomicData at each
Euler step (one UMA forward per step, not per trajectory). This keeps cost
O(K · one_batched_UMA_forward), independent of how many perturbations you draw.
"""

import torch
import torch.nn as nn
from fairchem.core.datasets.collaters.simple_collater import data_list_collater

from ..data.transforms import gaussian_perturbation, mic_displacement, wrap_positions
from ..models.time_filmed_backbone import TimeFiLMBackbone
from .matching import apply_output_projections, build_atomic_data


def sample_saddles(
    reactant: dict,
    backbone: nn.Module,
    global_attn: nn.Module,
    velocity_head: nn.Module,
    sigma_inf: float,
    n_perturbations: int = 32,
    K: int = 50,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
    return_trajectory: bool = False,
    partner_pos: torch.Tensor | None = None,
    force_head: nn.Module | None = None,
    force_tasks: dict | None = None,
    eigenmode_head: nn.Module | None = None,
    frozen_force_backbone: nn.Module | None = None,
    dimer_residual_alpha_mlp: nn.Module | None = None,
    xt_capture=None,
    endpoint_capture=None,
    force_guidance: dict | None = None,
    return_guidance_trace: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Euler-integrate `n_perturbations` trajectories from x_0 = (R, P) midpoint to t=1.

    Product-conditional flow. Integration starts at the (R, P) midpoint and
    the head receives both (R − x_t) and (P − x_t) per atom (stacked as
    (P*N, 2, 3)) at every flow step. The matching trainer in
    `FlowMatchingLoss.forward` uses the same x_0 = midpoint and the same
    2-endpoint signal, so train/test are aligned. The head must be built
    with `delta_endpoint_channels > 0`. Sampling is deterministic given
    `partner_pos`; the typical inference call passes `sigma_inf=0` and
    `n_perturbations=1` for a single deterministic prediction.

    Args:
        reactant: a sample dict with the same keys used by `FlowMatchingLoss`
            (`start_pos`, `Z`, `cell`, `fixed`, `task_name`, `charge`, `spin`).
            `start_pos` is one endpoint structure (R or P) in Å.
        backbone / global_attn / velocity_head: the UMA backbone and the two
            SaddleFlow modules. The caller is responsible for having set `.eval()`
            on them; this routine does NOT toggle training mode.
        sigma_inf: Gaussian std (Å) for the inference-time perturbation that
            spreads initial positions around the start before Euler integration.
            Decoupled from training; pass 0 for a deterministic prediction.
        n_perturbations: number of independent trajectories. Default 32.
        K: number of Euler steps. Default 50.
        device: override the device (default = `velocity_head`'s device).
        generator: torch.Generator for reproducibility. If provided on CPU while
            the model is on CUDA, perturbations are drawn on CPU and moved —
            identical distribution, just less efficient.
        return_trajectory: if True, also return the full `(K+1, n_perturbations, N, 3)`
            tensor of intermediate positions (including the initial perturbed starts).
        partner_pos: (N, 3) MIC-unwrapped partner positions (R or P). Required;
            same atom ordering as `reactant['start_pos']`.
        force_guidance: Optional plain dictionary enabling algebraic endpoint
            force guidance.  It is inference-only and works for any `(N, 3)`
            structure.  Required keys are supplied as ordinary values:
            `guide_steps`, `force_tol`, `fd_eps`, `endpoint_step`,
            `max_endpoint_step`, `alpha`, `max_backtracks`, and
            `backtrack_factor`.  It requires `force_head`, `force_tasks`, and
            a separate frozen `frozen_force_backbone`.
        return_guidance_trace: If True, return one plain tensor dictionary per
            guidance step in addition to the normal sampler output.

    Returns:
        `(n_perturbations, N, 3)` candidate saddle positions, wrapped into the unit cell.
        If `return_trajectory` is True, returns `(final, trajectory)`.  When
        `return_guidance_trace` is also True, the trace is appended as a final
        return value.  With only `return_guidance_trace`, returns `(final, trace)`.
    """
    if device is None:
        device = next(velocity_head.parameters()).device
    else:
        device = torch.device(device)

    r_R = reactant["start_pos"].to(device)
    Z = reactant["Z"].to(device)
    cell = reactant["cell"].to(device)
    fixed = reactant["fixed"].to(device)
    task_name = reactant["task_name"]
    charge = int(reactant["charge"])
    spin = int(reactant["spin"])
    mobile = ~fixed
    N = r_R.shape[0]

    # Force guidance is intentionally a plain dictionary rather than a config
    # class.  Sampling scripts can enable it without involving training code.
    guidance = force_guidance or {}
    guidance_enabled = bool(guidance.get("enabled", force_guidance is not None))
    guide_steps = {int(step) for step in guidance.get("guide_steps", ())}
    if guidance_enabled:
        if force_head is None or force_tasks is None or frozen_force_backbone is None:
            raise ValueError(
                "force_guidance needs force_head, force_tasks, and a separate "
                "frozen_force_backbone containing pretrained UMA weights."
            )
        invalid_steps = sorted(step for step in guide_steps if step < 0 or step >= K - 1)
        if invalid_steps:
            raise ValueError(
                f"force_guidance steps must satisfy 0 <= step < K-1; got {invalid_steps} for K={K}."
            )
        force_tol = float(guidance.get("force_tol", 0.01))
        fd_eps = float(guidance.get("fd_eps", 0.001))
        endpoint_step = float(guidance.get("endpoint_step", 0.02))
        max_endpoint_step = float(guidance.get("max_endpoint_step", 0.05))
        guidance_alpha = float(guidance.get("alpha", 0.5))
        max_backtracks = int(guidance.get("max_backtracks", 3))
        backtrack_factor = float(guidance.get("backtrack_factor", 0.5))
        if not 0.0 <= guidance_alpha <= 1.0:
            raise ValueError("force_guidance alpha must lie in [0, 1].")
    else:
        guide_steps = set()

    # Validate that the head is configured for partner conditioning, which the
    # released training scheme always uses.
    head_uses_partner = getattr(velocity_head, "delta_endpoint_channels", 0) > 0
    if head_uses_partner and partner_pos is None:
        raise ValueError(
            "velocity_head is configured for partner conditioning "
            "(delta_endpoint_channels>0) but partner_pos was not provided "
            "to sample_saddles."
        )
    if (not head_uses_partner) and partner_pos is not None:
        raise ValueError(
            "partner_pos was provided but velocity_head was built without "
            "partner conditioning (delta_endpoint_channels==0). Either omit "
            "partner_pos or rebuild the head with delta_endpoint_channels > 0."
        )
    partner = partner_pos.to(device) if partner_pos is not None else None

    # Mode 1 v2 force-head wiring.
    head_v2 = getattr(velocity_head, "force_field_channels", 0) > 0
    if head_v2 and force_head is None:
        raise ValueError(
            "velocity_head has force_field_channels>0 (Mode 1 v2) but "
            "force_head was not provided to sample_saddles."
        )
    head_uses_energy = getattr(velocity_head, "energy_conditioning", False)
    if (not head_v2) and (not head_uses_energy) and force_head is not None and not guidance_enabled:
        raise ValueError(
            "force_head was provided but velocity_head has force_field_channels==0 "
            "and energy_conditioning is off."
        )
    if head_uses_energy and force_head is None:
        raise ValueError(
            "velocity_head.energy_conditioning=True but force_head (UMA energy head) "
            "was not provided to sample_saddles."
        )
    if head_uses_energy and partner_pos is None:
        raise ValueError("energy_conditioning needs partner_pos (to compute E_P).")

    # v7-3 / v7-4 dimer-force wiring:
    #   * v7-3 legacy:  velocity_head.dimer_force_channels > 0  (feature input)
    #   * v7-4-redesign: dimer_residual_alpha is not None        (output nudge with scalar α)
    # Both require an eigenmode_head to compute ê. F_dimer also requires F,
    # which comes from either `force_head` (legacy or via frozen_force_backbone).
    _head_dimer_feature_check = getattr(velocity_head, "dimer_force_channels", 0) > 0
    _use_dimer_residual_check = dimer_residual_alpha_mlp is not None
    if (_head_dimer_feature_check or _use_dimer_residual_check) and eigenmode_head is None:
        raise ValueError(
            "F_dimer pathway active (head feature or residual α) but no "
            "eigenmode_head was provided — cannot compute F_dimer without ê."
        )
    if (_head_dimer_feature_check or _use_dimer_residual_check) and force_head is None:
        raise ValueError(
            "F_dimer pathway active but no force_head — cannot compute F."
        )

    # Draw perturbations. Use CPU-side `mobile` if the generator is CPU, since
    # torch.randn requires generator.device == target device.
    if generator is not None and generator.device.type != device.type:
        mobile_gen = mobile.cpu()
    else:
        mobile_gen = mobile
    eps_stack = torch.stack(
        [gaussian_perturbation(mobile_gen, sigma_inf, generator=generator)
         for _ in range(n_perturbations)],
        dim=0,
    ).to(device)  # (n_perturbations, N, 3)

    # v7-2a: integration starts from the (R, P) midpoint instead of from R, to
    # match training-time x_0 in `sample_endpoints`. partner_un_pos is already
    # MIC-unwrapped relative to start, so the arithmetic mean is the
    # PBC-correct geodesic midpoint.
    if partner is not None:
        x_init = 0.5 * (r_R + partner)
    else:
        x_init = r_R
    x = wrap_positions(x_init.unsqueeze(0) + eps_stack, cell)  # (n_perturbations, N, 3)
    source_positions = x.detach().clone() if getattr(velocity_head, "source_conditioning", False) else None

    if return_trajectory:
        traj = torch.empty(K + 1, n_perturbations, N, 3, device=device, dtype=x.dtype)
        traj[0] = x

    fixed_all = fixed.repeat(n_perturbations)  # (n_perturbations * N,)
    dt = 1.0 / K
    guidance_trace: list[dict] = []

    if guidance_enabled:
        # This uses the frozen pretrained UMA energy model, separately from a
        # possibly fine-tuned SaddleFlow backbone.  It accepts a full batch of
        # arbitrary N-atom structures and returns a matching force batch.
        from ..constr_gen import uma_forces

        def force_function(positions: torch.Tensor) -> torch.Tensor:
            return uma_forces(
                positions,
                Z=Z,
                cell=cell,
                task_name=task_name,
                charge=charge,
                spin=spin,
                fixed=fixed,
                force_backbone=frozen_force_backbone,
                force_head=force_head,
                force_tasks=force_tasks,
                device=device,
            )

    # v7-2b: featurise R and P through UMA in static mode ONCE before the K-step
    # loop, then reuse the cached features at every step. Tile each per atom by
    # n_perturbations so the per-atom layout aligns with x_t's flat (P*N, …).
    endpoint_features_all_inf: torch.Tensor | None = None
    want_endpoint_features = (
        getattr(velocity_head, "endpoint_features_enabled", False)
        and partner is not None
    )
    if want_endpoint_features:
        # build_atomic_data is already imported at module top; redundant local
        # import here turns it into a function-local name, breaking the
        # references later in the K-step loop when this branch is False.
        R_pos_w = wrap_positions(r_R, cell)
        P_pos_w = wrap_positions(partner, cell)
        R_data_list = [
            build_atomic_data(R_pos_w, Z, cell, task_name, charge, spin, fixed)
            for _ in range(n_perturbations)
        ]
        P_data_list = [
            build_atomic_data(P_pos_w, Z, cell, task_name, charge, spin, fixed)
            for _ in range(n_perturbations)
        ]
        R_batch_inf = data_list_collater(R_data_list, otf_graph=True).to(device)
        P_batch_inf = data_list_collater(P_data_list, otf_graph=True).to(device)
        with torch.no_grad():
            # v7-4 update: prefer the FROZEN UMA copy for R/P features so they
            # are pristine pretrained UMA outputs, not drifted-trainable. The
            # frozen backbone is vanilla UMA (no FiLM wrapper) — call directly.
            # v7-5: when an `endpoint_capture` is provided (hooks attached to
            # frozen UMA's blocks[0..2]), stack each block's output instead of
            # using just the final `node_embedding`. Snapshot per-side because
            # the next forward overwrites the captures dict.
            if frozen_force_backbone is not None:
                if endpoint_capture is not None:
                    endpoint_capture.clear()
                    _ = frozen_force_backbone(R_batch_inf)
                    R_feat_inf = endpoint_capture.cat()
                    endpoint_capture.clear()
                    _ = frozen_force_backbone(P_batch_inf)
                    P_feat_inf = endpoint_capture.cat()
                    endpoint_capture.clear()
                else:
                    R_feat_inf = frozen_force_backbone(R_batch_inf)["node_embedding"]
                    P_feat_inf = frozen_force_backbone(P_batch_inf)["node_embedding"]
            else:
                if not isinstance(backbone, TimeFiLMBackbone):
                    raise RuntimeError(
                        "endpoint features need either frozen_force_backbone or "
                        "a TimeFiLMBackbone-wrapped trainable backbone."
                    )
                R_feat_inf = backbone.forward_static(R_batch_inf)["node_embedding"]
                P_feat_inf = backbone.forward_static(P_batch_inf)["node_embedding"]
        endpoint_features_all_inf = torch.cat([R_feat_inf, P_feat_inf], dim=-1).detach()

    # Hammond energy conditioning: endpoint energies are FIXED across the whole
    # integration (R, P don't move), so compute them ONCE and reuse every step.
    energy_scalars_all: torch.Tensor | None = None
    if head_uses_energy:
        rc = getattr(getattr(force_head, "head", None), "regress_config", None)
        prev_f = getattr(rc, "forces", None) if rc is not None else None
        try:
            if rc is not None and prev_f is not None:
                rc.forces = False                       # energy only, no force autograd
            def _energy_per_atom(pos):
                data = build_atomic_data(wrap_positions(pos, cell), Z, cell,
                                         task_name, charge, spin, fixed)
                b = data_list_collater([data], otf_graph=True).to(device)
                with torch.no_grad():
                    if frozen_force_backbone is not None:
                        emb = frozen_force_backbone(b)
                    elif isinstance(backbone, TimeFiLMBackbone):
                        emb = backbone.forward_static(b)
                    else:
                        emb = backbone(b)
                    out = force_head(b, emb)
                key = f"{task_name}_energy"
                key = key if key in out else next(k for k in out if k.endswith("_energy"))
                return float(out[key]["energy"].reshape(-1)[0]) / int(Z.shape[0])
            eR = _energy_per_atom(r_R); eP = _energy_per_atom(partner)
        finally:
            if rc is not None and prev_f is not None:
                rc.forces = prev_f
        energy_scalars_all = torch.tensor(
            [[eR, eP, eP - eR]], device=device, dtype=torch.float32,
        ).repeat(n_perturbations, 1)                    # (n_perturbations, 3), same per system

    # Inference loop. We can't use a global @torch.no_grad() decorator like
    # the v0 sampler did — v2's force computation needs autograd through the
    # energy block. Instead, scope no_grad() per-call below when forces
    # aren't needed, and use enable_grad() when they are.
    for step in range(K):
        t_scalar = step / K
        t_tensor = torch.full(
            (n_perturbations,), t_scalar, dtype=torch.float32, device=device,
        )
        data_list = [
            build_atomic_data(x[i], Z, cell, task_name, charge, spin, fixed)
            for i in range(n_perturbations)
        ]
        batch_data = data_list_collater(data_list, otf_graph=True).to(device)
        batch_idx = batch_data.batch

        delta_partner_all: torch.Tensor | None = None
        if partner is not None:
            # v7-2a: pass BOTH (R - x_t) and (P - x_t) per atom. Stacked as
            # (n_perturbations, N, 2, 3) → flat (P*N, 2, 3) to match the head's
            # n_delta_endpoints=2 expectation.
            delta_R_each = torch.stack(
                [mic_displacement(r_R,    x[i], cell) for i in range(n_perturbations)], dim=0,
            )  # (n_perturbations, N, 3)
            delta_P_each = torch.stack(
                [mic_displacement(partner, x[i], cell) for i in range(n_perturbations)], dim=0,
            )  # (n_perturbations, N, 3)
            delta_partner_all = torch.stack(
                [delta_R_each, delta_P_each], dim=2,                                         # (P, N, 2, 3)
            ).reshape(-1, 2, 3)                                                              # (P*N, 2, 3)

        is_v6_force_film = (
            isinstance(backbone, TimeFiLMBackbone)
            and getattr(backbone, "inject_force", False)
        )
        head_dimer_feature = getattr(velocity_head, "dimer_force_channels", 0) > 0
        use_dimer_residual = (
            dimer_residual_alpha_mlp is not None and eigenmode_head is not None
        )

        force_field_all: torch.Tensor | None = None
        # Only compute forces when the model consumes them. With energy-only
        # conditioning, force_head is present purely for the endpoint energies
        # (computed once above), so force_field must stay None here.
        wants_force = (
            head_v2 or is_v6_force_film or head_dimer_feature or use_dimer_residual
            or getattr(velocity_head, "force_residual", False)
        )
        # ============================================================
        # Step A — REAL forces from FROZEN UMA at x_t (v7-4-redesign)
        # ============================================================
        if wants_force and force_head is not None and frozen_force_backbone is not None:
            with torch.enable_grad():
                batch_data["pos"].requires_grad_(True)
                feat_frozen = frozen_force_backbone(batch_data)
                from ..utils.forces import compute_uma_forces
                force_field_all = compute_uma_forces(
                    batch_data, feat_frozen, force_head, force_tasks,
                    create_graph=False, task_name=task_name,
                ).detach()

        # ============================================================
        # Step B — Trainable backbone forward(s)
        # ============================================================
        if wants_force and force_head is not None and frozen_force_backbone is None:
            # Legacy v7-3 path: derive forces from trainable backbone (drifted).
            with torch.enable_grad():
                batch_data["pos"].requires_grad_(True)
                if isinstance(backbone, TimeFiLMBackbone):
                    feat = backbone(batch_data, t_tensor, batch_idx, force=None)
                else:
                    feat = backbone(batch_data)
                from ..utils.forces import compute_uma_forces
                force_field_all = compute_uma_forces(
                    batch_data, feat, force_head, force_tasks,
                    create_graph=False, task_name=task_name,
                ).detach()
            if is_v6_force_film:
                with torch.no_grad():
                    feat = backbone(batch_data, t_tensor, batch_idx, force=force_field_all)
        else:
            # New path (frozen-UMA forces): single trainable forward, with
            # force-FiLM already fed by real forces from Step A.
            # v7-5: clear the X_T multi-layer capture so it only holds THIS
            # forward's outputs.
            if xt_capture is not None:
                xt_capture.clear()
            with torch.no_grad():
                if isinstance(backbone, TimeFiLMBackbone):
                    feat = backbone(
                        batch_data, t_tensor, batch_idx,
                        force=force_field_all if is_v6_force_film else None,
                    )
                else:
                    feat = backbone(batch_data)

        with torch.no_grad():
            # v7-5: when xt_capture is wired, build h from the per-block
            # multi-layer concat instead of just `feat["node_embedding"]`
            # post-attn. global_attn is bypassed in that path (identity at
            # attn_layers=0; richer per-block info already in `h`).
            if xt_capture is not None:
                h = xt_capture.cat()
            else:
                h = global_attn(feat["node_embedding"], batch_idx)

            # v7-3 / v7-4: predict eigenmode (drives F_dimer at inference).
            # v7-4-redesign: eigenmode_head is a VelocityHead subclass and
            # consumes the same conditioning the velocity head sees.
            dimer_force_all_inf: torch.Tensor | None = None
            if head_dimer_feature or use_dimer_residual:
                eig_pred = eigenmode_head(
                    h, t_tensor, batch_idx,
                    delta_endpoint=delta_partner_all,
                    force_field=force_field_all,
                    endpoint_features=endpoint_features_all_inf,
                    dimer_force=None,
                )                                                          # (P*N, 3)
                F_at = force_field_all
                inner_atom = (F_at * eig_pred).sum(dim=-1)                # (P*N,)
                norm_sq_atom = (eig_pred * eig_pred).sum(dim=-1)
                inner_sys = torch.zeros(n_perturbations, device=device, dtype=F_at.dtype)
                norm_sq_sys = torch.zeros(n_perturbations, device=device, dtype=F_at.dtype)
                inner_sys.index_add_(0, batch_idx, inner_atom)
                norm_sq_sys.index_add_(0, batch_idx, norm_sq_atom)
                scale_sys = 2.0 * inner_sys / (norm_sq_sys + 1e-12)
                scale_per_atom = scale_sys[batch_idx].unsqueeze(-1)
                dimer_force_all_inf = F_at - scale_per_atom * eig_pred

            source_kwargs = {}
            if source_positions is not None:
                source_delta = mic_displacement(source_positions, x, cell)
                source_delta[:, fixed] = 0.
                source_kwargs["source_delta"] = source_delta.reshape(-1, 3)
            v = velocity_head(
                h, t_tensor, batch_idx,
                delta_endpoint=delta_partner_all,
                force_field=force_field_all,
                endpoint_features=endpoint_features_all_inf,
                dimer_force=(dimer_force_all_inf if head_dimer_feature else None),
                energy_scalars=energy_scalars_all,
                x_pseudo=feat.get("node_embedding_pseudo"),
                **source_kwargs,
            )
            # v7-4: per-atom α from DimerAlphaMLP applied to per-atom F_dimer.
            if use_dimer_residual and dimer_force_all_inf is not None:
                alpha_per_atom = dimer_residual_alpha_mlp(h[:, 0, :])  # (P*N,)
                v = v + alpha_per_atom.unsqueeze(-1) * dimer_force_all_inf

            v = apply_output_projections(v, fixed_all, batch_idx, num_systems=n_perturbations)
            v = v.view(n_perturbations, N, 3)

            if guidance_enabled and step in guide_steps:
                # Straight-flow terminal estimate, then a small correction that
                # is accepted only if frozen UMA lowers mobile-atom force RMS.
                from ..constr_gen import guide_terminal_estimates

                terminal_estimate = wrap_positions(x + (1.0 - t_scalar) * v, cell)
                corrected_terminal, guide_info = guide_terminal_estimates(
                    terminal_estimate,
                    mobile_mask=mobile,
                    cell=cell,
                    force_function=force_function,
                    force_tol=force_tol,
                    fd_eps=fd_eps,
                    endpoint_step=endpoint_step,
                    max_endpoint_step=max_endpoint_step,
                    max_backtracks=max_backtracks,
                    backtrack_factor=backtrack_factor,
                )
                endpoint_delta = mic_displacement(corrected_terminal, terminal_estimate, cell)
                endpoint_delta[:, fixed, :] = 0.0
                v = v + guidance_alpha * endpoint_delta / (1.0 - t_scalar)

                # Reapply the sampler's standard fixed-atom / CoM projection
                # after adding the external velocity correction.
                v = apply_output_projections(
                    v.reshape(-1, 3), fixed_all, batch_idx, num_systems=n_perturbations
                ).view(n_perturbations, N, 3)
                if return_guidance_trace:
                    guidance_trace.append({
                        "step": step,
                        "t": t_scalar,
                        **{key: value.detach().cpu() for key, value in guide_info.items()},
                    })

            x = wrap_positions(x + dt * v, cell)

            if return_trajectory:
                traj[step + 1] = x

    if return_trajectory and return_guidance_trace:
        return x, traj, guidance_trace
    if return_trajectory:
        return x, traj
    if return_guidance_trace:
        return x, guidance_trace
    return x
