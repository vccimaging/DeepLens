# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Image-quality optimization and forward-mode Levenberg–Marquardt refinement."""

import math
from copy import copy
from pathlib import Path

import torch

from .eval_mtf import ring_mtf_limits
from .objectives import image_directions, mtf_frequencies


def _setup(
    lens,
    iterations,
    test_per_iter,
    num_ring,
    num_arm,
    spp,
    w_reg,
    image_quality_loss,
    wvln_list,
    mtf_freqs,
    mtf_rms_weight,
):
    if iterations < 0 or min(test_per_iter, num_ring, num_arm, spp) <= 0:
        raise ValueError(
            "Use nonnegative iterations and positive sampling counts and intervals."
        )
    if not all(math.isfinite(v) and v >= 0 for v in (w_reg, mtf_rms_weight)):
        raise ValueError("Merit weights must be nonnegative and finite.")
    if image_quality_loss in ("mtf", "mtf_pupil"):
        mtf_frequencies(lens, mtf_freqs, (0.125, 0.25, 0.5))
    elif mtf_freqs is not None:
        raise ValueError("mtf_freqs requires an MTF objective.")
    waves = lens._quality_wavelengths(wvln_list)
    return waves


def _sample(lens, waves, num_ring, num_arm, spp, pupil_sampling, off_axis=False):
    rays = [
        lens.sample_ring_arm_rays(
            num_ring,
            num_arm,
            spp,
            wvln=w,
            pupil_sampling=pupil_sampling,
            sample_more_off_axis=off_axis,
        )
        for w in waves
    ]
    ideal = lens._pinhole_reference(rays[0], lens.obj_depth)
    return rays, ideal


def _trace(lens, rays):
    traced = [lens.trace2sensor(r.clone()) for r in rays]
    valid = torch.stack([r.is_valid > 0 for r in traced])
    xy = torch.stack([r.o[..., :2] for r in traced])
    xy = torch.where(valid[..., None], xy, 0.0)
    count = valid.sum((0, -1)).clamp_min(1).to(xy.dtype)
    center = xy.sum((0, -2)) / count[..., None]
    offset = torch.where(valid[..., None], xy - center[..., None, :], 0.0)
    return traced, valid, count, offset


def _penalty_root(cost):
    """Square root with finite zero tangent for inactive constraints."""
    zero = cost <= 0
    return cost.masked_fill(zero, 1.0).sqrt().masked_fill(zero, 0.0)


def _chief_sample(ray):
    """Select at the stop, then test whether that same ray reached the sensor."""
    stop = ray.stop_dist.masked_fill(ray.stop_dist.isnan(), torch.inf)
    distance, index = stop.min(dim=-1, keepdim=True)
    live = distance.isfinite() & (ray.is_valid.gather(-1, index) > 0)
    return index, live


def _has_chiefs(lens, ray):
    return lens.aper_idx is None or bool(_chief_sample(ray)[1].all())


def _penalties(lens, traced, valid, ideal, primary, bounds, recovery):
    """Use fixed training rays for constraints, also during damping trials."""
    clear, envelope, gaps, _ = bounds
    profile = lens.loss_profile()
    ref = traced[primary]
    ok = valid[primary]
    height = ideal.norm(dim=-1)
    distortion = (ref.centroid()[..., :2] - ideal).norm(dim=-1) / height.clamp_min(
        1e-12
    )
    distortion = torch.where(
        height > 1e-12, (distortion / lens.distortion_max - 1).relu(), 0.0
    )
    if lens.aper_idx is None:
        cra = torch.zeros_like(height)
    else:
        chief, live = _chief_sample(ref)
        cosine = ref.d[..., 2].gather(-1, chief)
        cra = (math.cos(math.radians(lens.chief_ray_angle_max)) - cosine).relu()
        cra = cra.masked_fill(~live, torch.inf)
    bend = torch.where(ok, ref.bend_penalty[..., 0], 0.0) / ok.sum().clamp_min(1)
    return torch.cat(
        [
            torch.stack([clear, envelope, profile]),
            distortion.flatten() / height.numel(),
            cra.flatten() / height.numel(),
            bend.flatten(),
            *recovery.costs(gaps),
        ]
    )


def _record(lens, history, step, entry, callback, directory, save):
    history[step] = entry
    if directory is not None and save:
        Path(directory).mkdir(parents=True, exist_ok=True)
        lens.write_lens_json(str(Path(directory) / f"iter{step}.json"))
    if callback is not None:
        callback(step, dict(entry))


def _finish(lens, directory):
    lens.calc_foclen()
    lens.calc_pupil()
    lens.calc_fov()
    if directory is not None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        lens.write_lens_json(str(Path(directory) / "final.json"))


def optimize_image(
    lens,
    *,
    lrs,
    iterations,
    test_per_iter,
    optim_mat,
    shape_control,
    sample_more_off_axis,
    result_dir,
    image_quality_loss,
    mtf_freqs,
    mtf_rms_weight,
    num_ring,
    num_arm,
    spp,
    num_pupil,
    wvln_list,
    w_reg,
    optim_surf_range,
    pupil_sampling,
    progress_callback,
):
    """Optimize an explicitly configured image merit with Adam."""
    if image_quality_loss not in ("rms", "mtf", "mtf_pupil", "wavefront"):
        raise ValueError("image_quality_loss must be rms, mtf, mtf_pupil or wavefront.")
    waves = _setup(
        lens,
        iterations,
        test_per_iter,
        num_ring,
        num_arm,
        spp,
        w_reg,
        image_quality_loss,
        wvln_list,
        mtf_freqs,
        mtf_rms_weight,
    )
    primary = min(range(len(waves)), key=lambda i: abs(waves[i] - lens.primary_wvln))
    optim_mat = optim_mat and all(0.38 <= w <= 0.78 for w in waves)
    optimizer = lens.get_optimizer(
        lrs=lrs, optim_mat=optim_mat, optim_surf_range=optim_surf_range
    )
    history = {}
    common = dict(
        num_ring=num_ring,
        num_arm=num_arm,
        wvlns=waves,
        sample_more_off_axis=sample_more_off_axis,
    )
    geometric = image_quality_loss in ("rms", "mtf")
    if w_reg:
        recovery = _GapRecovery(lens, _clearances(lens))
    for i in range(iterations):
        checkpoint = i % test_per_iter == 0
        if checkpoint:
            if i and shape_control:
                lens.correct_shape()
            # Sample from the current pupil even without shape control.
            lens.calc_pupil()
            if geometric or w_reg:
                rays, ideal = _sample(
                    lens,
                    waves,
                    num_ring,
                    num_arm,
                    spp,
                    pupil_sampling,
                    sample_more_off_axis,
                )
            if image_quality_loss == "mtf":
                frequencies = mtf_frequencies(lens, mtf_freqs, (0.125, 0.25, 0.5))
                limits = ring_mtf_limits(
                    lens,
                    waves,
                    frequencies,
                    num_ring,
                    sample_more_off_axis=sample_more_off_axis,
                )
        optimizer.zero_grad()
        if geometric or w_reg:
            traced, valid, count, offset = _trace(lens, rays)
            if not bool(valid.any(-1).all()):
                raise ValueError("No valid ray at a sampled field and wavelength.")
            if w_reg and not _has_chiefs(lens, traced[primary]):
                raise ValueError("Missing primary chief ray at a sampled field.")
            rms = (
                (offset.square().sum((0, -2, -1)) / count)
                .clamp_min(1e-18)
                .sqrt()
                .mean()
            )
        if image_quality_loss == "mtf_pupil":
            image = lens.loss_mtf_pupil(num_pupil=num_pupil, freqs=mtf_freqs, **common)
        elif image_quality_loss == "wavefront":
            image = lens.loss_wavefront_rms(num_rays=spp, **common)
        elif image_quality_loss == "mtf":
            image = (
                lens.loss_mtf_from_rays(
                    traced, freqs=frequencies, diffraction_limits=limits
                )
                + mtf_rms_weight * rms
            )
        else:
            image = rms
        reg = (
            _penalties(
                lens, traced, valid, ideal, primary, lens._bound_terms(), recovery
            ).sum()
            if w_reg
            else image.new_zeros(())
        )
        loss = image + w_reg * reg
        if not bool(loss.isfinite()):
            raise FloatingPointError("Nonfinite optimization objective.")
        loss.backward()
        grads = [
            p.grad
            for g in optimizer.param_groups
            for p in g["params"]
            if p.grad is not None
        ]
        if not grads or not bool(
            torch.stack([g.isfinite().all() for g in grads]).all()
        ):
            raise FloatingPointError("Missing or nonfinite optimization gradient.")
        entry = {
            "loss_total": loss.item(),
            "loss_" + image_quality_loss: image.item(),
            "loss_reg": reg.item(),
        }
        _record(lens, history, i, entry, progress_callback, result_dir, checkpoint)
        optimizer.step()
        if not bool(
            torch.stack(
                [
                    p.isfinite().all()
                    for g in optimizer.param_groups
                    for p in g["params"]
                ]
            ).all()
        ):
            raise FloatingPointError(f"Nonfinite parameter after step {i}.")
    _finish(lens, result_dir)
    return history


def _contrast_rows(offset, valid, directions, freqs, limits):
    """Per-ray sine residuals whose squares sum to the mean MTF deficit.

    For weights q and OTF phase psi, 2 q sin²((phase - psi)/2) sums to
    sum(q) - |OTF|. Each field, frequency, T/S direction and wavelength
    retains one residual per ray. A common phase shift preserves the squared merit. A phase wrap can
    reverse all signs in one group.
    """
    uv = offset @ directions.transpose(-1, -2)
    phase = 2 * math.pi * uv.unsqueeze(-3) * freqs[:, None, None]
    # Shape [wavelength, ring, arm, frequency, ray, axis].
    fraction = valid.to(offset.dtype) / valid.sum(-1, keepdim=True).clamp_min(1)
    q = (
        limits.reshape(len(limits), -1, 1, len(freqs), 1, 1)
        * fraction[..., None, :, None]
        / len(limits)
    )
    re = (q * phase.cos()).sum((0, -2), keepdim=True)
    im = (q * phase.sin()).sum((0, -2), keepdim=True)
    good = re.square() + im.square() > 1e-16
    psi = torch.atan2(torch.where(good, im, 0.0), torch.where(good, re, 1.0))
    return (2 * q / re.numel()).sqrt() * torch.sin((phase - psi) / 2)


@torch.no_grad()
def _clearances(lens, *, with_rims=False):
    """Sample physical gaps through the sensor and optionally the rim brackets."""
    gaps, rims = [], []
    for *_, gap, rim in lens._pair_geometry():
        gaps.append(gap)
        rims.append(rim)
    physical = torch.stack([*gaps, lens._bfl_range()[0]])
    if with_rims:
        return physical, torch.stack(rims) if rims else physical.new_empty(0)
    return physical


class _GapRecovery:
    """Fixed scales for distinct penetration and minimum-clearance residuals.

    A negative gap must first recover its initial penetration. Keep the
    configured lower bound active after the surfaces separate so the solver
    has an incentive to move away from contact. Scaling by at least one pixel
    bounds the weight of very small starting intersections.
    """

    def __init__(self, lens, gaps):
        pixel = float(lens.pixel_size)
        self.scale = (-gaps).clamp_min(pixel)
        self.crossed = gaps < 0
        targets = [
            lens.air_edge_min if face.mat2.name == "air" else lens.thick_edge_min
            for face in lens.surfaces[:-1]
        ]
        self.target = gaps.new_tensor([*targets, lens.bfl_min])
        self.target_scale = self.target.clamp_min(pixel)

    def costs(self, gaps):
        penetration = (-gaps).relu() / self.scale
        shortfall = (self.target - gaps).relu() / self.target_scale
        return penetration, shortfall.square() * self.crossed


class _RayMerit:
    """Expanded image residuals on a fixed set of field and pupil samples."""

    def __init__(self, lens, rays, ideal, waves, mtf, freqs, rms_weight, w_reg):
        self.rays, self.ideal = rays, ideal
        self.primary = min(
            range(len(waves)), key=lambda i: abs(waves[i] - lens.primary_wvln)
        )
        self.w_reg = w_reg
        self.rms_weight = rms_weight if mtf else 1.0
        self.mtf = mtf
        if mtf:
            self.freqs = mtf_frequencies(lens, freqs, (0.125, 0.25, 0.5))
            self.directions = image_directions(ideal, lens.r_sensor)
            self.limits = ring_mtf_limits(lens, waves, self.freqs, ideal.shape[0])
            if not bool((self.limits > 0).any()):
                raise ValueError("All MTF frequencies exceed the diffraction cutoff.")
        traced, valid, count, offset = _trace(lens, rays)
        if not bool(valid.any(-1).all()):
            raise ValueError("No valid ray at a sampled field and wavelength.")
        if not _has_chiefs(lens, traced[self.primary]):
            raise ValueError("Missing primary chief ray at a sampled field.")
        self.counts = valid.sum(-1)
        self.accept_geometry(lens)
        if w_reg:
            self.recovery = _GapRecovery(lens, self.minimum_gaps)
        start = (offset.square().sum((0, -2, -1)) / count).mean().sqrt().item()
        self.scale = max(2 * start, float(lens.pixel_size))
        self.image_rows = offset.numel() * (
            int(self.rms_weight > 0) + (len(self.freqs) if mtf else 0)
        )

    def accept_geometry(self, lens):
        """Each accepted improvement becomes the new floor, up to contact."""
        gaps, rims = _clearances(lens, with_rims=True)
        self.minimum_gaps = gaps.clamp_max(0)
        self.minimum_rims = rims.clamp_max(0)

    def rows(self, model, check=True):
        bounds = model._bound_terms() if self.w_reg else None
        if check:
            gaps, rims = (
                bounds[2:] if bounds is not None else _clearances(model, with_rims=True)
            )
            if not bool(
                (gaps.isfinite() & (gaps >= self.minimum_gaps)).all()
                & (rims.isfinite() & (rims >= self.minimum_rims)).all()
            ):
                return None
        traced, valid, count, offset = _trace(model, self.rays)
        if check and (
            not bool((valid.sum(-1) >= 0.95 * self.counts).all())
            or not _has_chiefs(model, traced[self.primary])
        ):
            return None
        terms = []
        if self.rms_weight:
            # Summing squared rows gives the mean of the field variances
            # divided by twice the starting pooled RMS, floored at one pixel.
            norm = (self.rms_weight / (count.numel() * self.scale * count)).sqrt()
            terms.append((offset * norm[..., None, None]).flatten())
        if self.mtf:
            terms.append(
                _contrast_rows(
                    offset, valid, self.directions, self.freqs, self.limits
                ).flatten()
            )
        if self.w_reg:
            penalty = _penalties(
                model, traced, valid, self.ideal, self.primary, bounds, self.recovery
            )
            terms.append(_penalty_root(self.w_reg * penalty))
        rows = torch.cat(terms)
        if check and not bool(rows.isfinite().all()):
            return None
        return rows


def _parameter_model(lens):
    """Prepare independent variables without enabling gradients on the real lens.

    Collecting optimizer parameters can replace a catalog material with an
    n/V model. Only a successful LM step can publish that conversion.
    """
    model = copy(lens)
    model.surfaces = [copy(face) for face in lens.surfaces]
    for face in model.surfaces:
        face.mat2 = copy(face.mat2)
        for owner in (face, face.mat2):
            for name, value in vars(owner).items():
                if torch.is_tensor(value):
                    setattr(owner, name, value.detach().clone())
    return model


class _TrialLens:
    """Bind candidate coordinates to isolated surface and material copies.

    Direct parameter writes occur only on acceptance. Discarding a failed
    trial, including a failed JVP, never requires rolling back the lens.
    """

    def __init__(self, lens, groups, destination=None):
        self.model = copy(lens)
        self.model.surfaces = []
        owners = {}
        for i, s in enumerate(lens.surfaces):
            original = destination.surfaces[i] if destination is not None else s
            trial = copy(s)
            trial.mat2 = copy(s.mat2)
            self.model.surfaces.append(trial)
            for src, dest, live in (
                (s, trial, original),
                (s.mat2, trial.mat2, original.mat2),
            ):
                for key, val in vars(src).items():
                    if torch.is_tensor(val):
                        owners[id(val)] = (dest, key, live)
        self.params = [
            p for group in groups if group["lr"] > 0 for p in group["params"]
        ]
        if not self.params:
            raise ValueError(
                "LM requires at least one variable with nonzero learning rate."
            )
        self.slots = [owners[id(p)] for p in self.params]
        self.sizes = [p.numel() for p in self.params]
        self.initial = torch.cat([p.detach().flatten() for p in self.params])
        self.floor = torch.full_like(self.initial, -torch.inf)
        pos = 0
        for (_, name, _), size in zip(self.slots, self.sizes, strict=True):
            if name in ("d_next", "n", "V"):
                self.floor[pos : pos + size] = 0.0 if name == "d_next" else 1e-6
            pos += size
        self.floor = torch.minimum(self.floor, self.initial)

    def at(self, x):
        for (owner, key, _), p, value in zip(
            self.slots, self.params, x.split(self.sizes), strict=True
        ):
            setattr(owner, key, value.view_as(p).to(p.dtype))
        return self.model

    def commit(self, x):
        for (_, key, live), p, value in zip(
            self.slots, self.params, x.split(self.sizes), strict=True
        ):
            p.copy_(value.view_as(p))
            if key in ("n", "V"):
                live.dispersion = "optimizable"
                # A copy: the model's tensor tracks gradients.
                setattr(live, key, p.detach().clone())
            elif getattr(live, key) is not p:
                getattr(live, key).copy_(p)


def _linearize(fn, x, chunk):
    """Forward AD by variable blocks. Rows are never pooled by field."""
    basis = torch.eye(x.numel(), device=x.device, dtype=x.dtype)

    def tangent(v):
        return torch.func.jvp(fn, (x,), (v,))[1]

    return torch.cat(
        [torch.vmap(tangent)(block).T for block in basis.split(chunk)], dim=1
    )


def _lm_step(trial, merit, x, rows, damping, factor, max_trials, chunk):
    """Solve the augmented, column-scaled least-squares problem in float64."""
    jac = _linearize(lambda p: merit.rows(trial.at(p), check=False), x, chunk).double()
    if not bool(jac.isfinite().all()):
        raise FloatingPointError(
            "Nonfinite LM Jacobian. Check ray geometry and parameter scales."
        )
    scale = jac.norm(dim=0)
    scale = scale.clamp_min(scale.max() * 1e-3).clamp_min(1e-15)
    # Thin QR reduces only the linear system, after differentiating all rows.
    q, r = torch.linalg.qr(jac, mode="reduced")
    reduced = q.T @ rows.double()
    rhs = torch.cat([-reduced, torch.zeros_like(scale)])
    cost = rows.double().square().sum()
    for attempt in range(1, max_trials + 1):
        system = torch.cat([r, torch.diag(scale * damping**0.5)])
        step = torch.linalg.lstsq(system, rhs, driver="gels").solution
        candidate = torch.maximum((x.double() + step).to(x.dtype), trial.floor)
        delta = (candidate - x).double()
        predicted = reduced.square().sum() - (reduced + r @ delta).square().sum()
        if bool((predicted > 0) & candidate.isfinite().all()):
            try:
                proposal = merit.rows(trial.at(candidate))
            except ValueError:
                proposal = None
            if proposal is not None:
                reduction = cost - proposal.double().square().sum()
                ratio = float(reduction / predicted)
                if ratio > 0:
                    trial.commit(candidate)
                    if ratio > 0.75:
                        damping = max(1e-8, damping / factor)
                    elif ratio < 0.25:
                        damping = min(1e8, damping * factor)
                    return candidate, proposal, damping, True, attempt
        damping = min(1e8, damping * factor)
    return x, rows, damping, False, max_trials


class GeoLensLM:
    """Expanded Levenberg-Marquardt optimization of traced ray bundles."""

    @torch.no_grad()
    def optimize_lm(
        self,
        lrs=(1e-3, 1e-3, 1e-2, 1e-4),
        iterations=30,
        test_per_iter=10,
        optim_mat=False,
        optim_conic=True,
        shape_control=False,
        reshape_interval=10,
        num_ring=5,
        num_arm=1,
        spp=128,
        w_reg=0.1,
        result_dir=None,
        progress_callback=None,
        *,
        optim_surf_range=None,
        image_quality_loss="rms",
        mtf_freqs=None,
        mtf_rms_weight=0.25,
        wvln_list=None,
        pupil_sampling="uniform",
        jacobian_chunk_size=8,
        damping=1e-2,
        damping_factor=4.0,
        max_trials=8,
        rel_tol=1e-7,
    ):
        """Refine the prescription with a full ray-level least-squares Jacobian.

        Every wavelength and every pupil ray contributes two spot residuals.
        A clipped sample retains zero rows. MTF adds two sinusoidal residuals
        per ray per frequency. Each field uses the pooled polychromatic
        centroid. Rays are sampled once, before the first cycle, and every
        trial reuses them so that merits stay comparable. Trials must
        reduce the merit and retain 95% of the starting valid sample count
        per wavelength and field. With a stop, each field's sampled primary
        chief ray must also reach the sensor. Rejected trials leave the lens
        unchanged.

        Args:
            lrs: Positive entries activate spacing, curvature, conic and
                aspheric variables respectively. A zero entry freezes a group.
            iterations: Maximum number of Jacobian evaluations.
            test_per_iter: Interval for optional JSON checkpoints.
            optim_mat: Also optimize material n and V.
            optim_conic: Enable conic variables when the rate is positive.
            shape_control: Try aperture pruning periodically.
            reshape_interval: Number of cycles between pruning attempts.
            num_ring: Count of sampled radial fields, including the axis.
            num_arm: Number of field azimuths.
            spp: Pupil rays per field and wavelength.
            w_reg: Weight for existing geometry, CRA, bend and distortion penalties.
            result_dir: Optional directory for lens JSON files.
            progress_callback: Receives (iteration, metrics).
            optim_surf_range: Surface indices to optimize. Default is all.
            image_quality_loss: "rms" or "mtf".
            mtf_freqs: Positive spatial frequencies in cycles/mm.
            mtf_rms_weight: Relative spot variance weight in MTF mode.
            wvln_list: Design wavelengths in micrometers.
            pupil_sampling: "uniform" or "random".
            jacobian_chunk_size: Maximum forward tangents per trace.
            damping: Initial dimensionless damping.
            damping_factor: Factor for increasing or decreasing damping.
            max_trials: Trial budget per Jacobian.
            rel_tol: Stop when the relative gain is no larger than this.

        Returns:
            dict: Per-cycle metrics starting with the baseline at key zero.
                image_rows and jacobian_rows describe the expanded system.
        """
        if image_quality_loss not in ("rms", "mtf"):
            raise ValueError("LM image_quality_loss must be rms or mtf.")
        if not (
            1e-8 <= damping <= 1e8
            and 1 < damping_factor < math.inf
            and 0 <= rel_tol < math.inf
        ):
            raise ValueError("Invalid LM damping or relative tolerance.")
        if jacobian_chunk_size is None:
            jacobian_chunk_size = 8
        if min(max_trials, jacobian_chunk_size, reshape_interval) < 1:
            raise ValueError(
                "LM chunk size, trial and interval counts must be positive."
            )
        rates = list(lrs)
        if len(rates) < 4 or not all(
            math.isfinite(rate) and rate >= 0 for rate in rates
        ):
            raise ValueError("Expected nonnegative finite learning rates.")
        if not optim_conic:
            rates[2] = 0.0
        waves = _setup(
            self,
            iterations,
            test_per_iter,
            num_ring,
            num_arm,
            spp,
            w_reg,
            image_quality_loss,
            wvln_list,
            mtf_freqs,
            mtf_rms_weight,
        )
        rays, ideal = _sample(self, waves, num_ring, num_arm, spp, pupil_sampling)
        optim_mat = optim_mat and all(0.38 <= w <= 0.78 for w in waves)
        model = _parameter_model(self)
        groups = model.get_optimizer_params(
            lrs=rates, optim_mat=optim_mat, optim_surf_range=optim_surf_range
        )
        trial = _TrialLens(model, groups, self)
        x = trial.initial
        merit = _RayMerit(
            model,
            rays,
            ideal,
            waves,
            image_quality_loss == "mtf",
            mtf_freqs,
            mtf_rms_weight,
            w_reg,
        )
        rows = merit.rows(model)
        if rows is None:
            raise ValueError("The initial lens has nonfinite residuals.")
        history = {}
        accepted_any = False
        try:
            for i in range(iterations + 1):
                entry = {
                    "loss_total": rows.double().square().sum().item(),
                    "lambda": damping,
                    "accepted": False,
                    "trials": 0,
                    "image_rows": merit.image_rows,
                    "jacobian_rows": rows.numel(),
                    "jacobian_columns": x.numel(),
                }
                if i:
                    prev = entry["loss_total"]
                    x, rows, damping, accepted, attempts = _lm_step(
                        trial,
                        merit,
                        x,
                        rows,
                        damping,
                        damping_factor,
                        max_trials,
                        jacobian_chunk_size,
                    )
                    accepted_any |= accepted
                    if accepted:
                        merit.accept_geometry(self)
                    if accepted and shape_control and i % reshape_interval == 0:
                        # Evaluate resized copies on exactly the current reference rays.
                        candidate = trial.at(x)
                        try:
                            candidate.correct_shape()
                            resized = merit.rows(candidate)
                        except ValueError:
                            resized = None
                        if (
                            resized is not None
                            and resized.double().square().sum()
                            < rows.double().square().sum()
                        ):
                            for surface, staged, new in zip(
                                self.surfaces,
                                model.surfaces,
                                candidate.surfaces,
                                strict=True,
                            ):
                                if surface.r != new.r:
                                    surface.update_r(new.r)
                                    staged.update_r(new.r)
                            rows = resized
                            merit.accept_geometry(self)
                        else:
                            trial = _TrialLens(model, groups, self)
                    entry.update(
                        loss_total=rows.double().square().sum().item(),
                        accepted=accepted,
                        trials=attempts,
                        **{"lambda": damping},
                    )
                _record(
                    self,
                    history,
                    i,
                    entry,
                    progress_callback,
                    result_dir,
                    i % test_per_iter == 0,
                )
                if i and (not accepted or prev - entry["loss_total"] <= rel_tol * prev):
                    break
        finally:
            # A failed trial or callback leaves earlier accepted geometry in place.
            if accepted_any:
                _finish(self, None)
        if result_dir is not None:
            self.write_lens_json(str(Path(result_dir) / "final.json"))
        return history
