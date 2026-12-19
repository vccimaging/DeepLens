# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Differentiable polychromatic image and exit-pupil merit functions."""

import math

import torch
from torch.nn import functional as F

from ..config import INFINITY_DISTANCE
from ..light import Ray
from .eval_mtf import diffraction_mtf, geometric_otf, ring_mtf_limits
from .pupil_sampling import uniform_unit_disk, uniform_unit_square


def mtf_frequencies(lens, freqs, nyquist_fractions):
    if freqs is None:
        freqs = [v / (2 * lens.pixel_size) for v in nyquist_fractions]
    f = torch.as_tensor(freqs, device=lens.device, dtype=lens.dtype).flatten()
    if not f.numel() or not bool((f.isfinite() & (f > 0)).all()):
        raise ValueError("MTF frequencies must be finite and positive in cycles/mm.")
    return f


def image_directions(center, radius):
    """Unit vectors along the tangential and sagittal cuts."""
    length = center.norm(dim=-1, keepdim=True)
    tx, ty = torch.where(
        length > 1e-3 * radius,
        center / length.clamp_min(1e-12),
        center.new_tensor([1.0, 0.0]),
    ).unbind(-1)
    return torch.stack([tx, ty, -ty, tx], -1).unflatten(-1, (2, 2))


def spot_statistics(xy, valid):
    """Return per-field RMS radii and centroids for [..., samples, 2] intercepts."""
    count = valid.sum(-1).clamp_min(1)
    center = torch.where(valid[..., None], xy, 0.0).sum(-2) / count[..., None]
    error = torch.where(valid[..., None], xy - center.unsqueeze(-2), 0.0)
    rms = torch.linalg.vector_norm(error, dim=(-2, -1)) / count.to(xy.dtype).sqrt()
    return rms, center


def _mtf_loss(mtf, rms, lost, adaptive, radial_weight_mask):
    """Average frequencies, pairing T/S and field deficits in quadrature."""
    deficit = (1 - mtf).norm(dim=-1).mean(dim=-1) / math.sqrt(2)
    weight = torch.ones_like(deficit)
    if adaptive and deficit.numel() > 1:
        peak = rms.amax().clamp_min(torch.finfo(rms.dtype).eps)
        weight = torch.where(lost, peak, rms).clamp_min(peak * 1e-6)
        weight[0] = weight[0].clamp_min(weight.mean())
    if radial_weight_mask is not None and deficit.ndim:
        a, b = radial_weight_mask
        if not all(math.isfinite(v) and v > 0 for v in (a, b)):
            raise ValueError("Radial weights must be finite and positive.")
        radial = torch.linspace(a, b, len(deficit), device=mtf.device, dtype=mtf.dtype)
        weight = weight * radial.view(-1, *([1] * (deficit.ndim - 1)))
    return (deficit * (weight / weight.sum()).sqrt()).norm()


def _pupil_otf(uv, indices, n, path, valid, cosine, shifts):
    """Correlate the pupil at specified direction-cosine displacements.

    An affine fit from normalized pupil coordinates to image directions
    preconditions three inverse-map iterations. Interpolating the unwrapped
    path before taking its phase avoids branch cuts across pupil samples.

    Args:
        uv: Cell centers [N, 2] on the entrance pupil.
        indices: Corresponding flattened grid indices [N].
        n: Width of the square grid.
        path: Piston-free optical path error in waves [B, N].
        valid: Joint visibility of the reference and marginal rays [B, N].
        cosine: Image-space direction cosines [B, N, 2].
        shifts: Direction-cosine offsets [B, K, 2].

    Returns:
        Complex transfer [B, K] normalized by illuminated pupil samples.
    """
    batch = path.size(0)
    amp = valid.to(path.dtype)
    count = amp.sum(1).clamp_min(1)
    basis = F.pad(uv, (0, 1), value=1.0)
    weighted = amp[..., None] * basis
    normal = weighted.transpose(-1, -2) @ basis
    rhs = weighted.transpose(-1, -2) @ cosine
    # Empty or collinear pupil points do not determine an inverse map.
    usable = (amp.sum(1) >= 3) & (torch.linalg.det(normal) > 1e-14)
    normal = torch.where(
        usable[:, None, None],
        normal,
        torch.eye(3, device=path.device, dtype=path.dtype),
    )
    coeff = torch.linalg.solve(normal, rhs)
    linear = coeff[:, :2]
    usable = usable & (torch.linalg.det(linear).abs() > 1e-12)
    inverse = torch.linalg.inv(
        torch.where(
            usable[:, None, None],
            linear,
            torch.eye(2, device=path.device, dtype=path.dtype),
        )
    )

    # Outside the sampled pupil, zero deviation continues the affine fit.
    departure = cosine - basis @ coeff
    samples = torch.cat(
        (amp[..., None], path[..., None] * amp[..., None], departure * amp[..., None]),
        dim=-1,
    )
    maps = path.new_zeros(batch, n * n, 4).index_copy(1, indices, samples)
    maps = maps.transpose(1, 2).reshape(batch, 4, n, n)
    target = cosine[:, None] - shifts[:, :, None]
    q = uv[None, None] - (shifts @ inverse)[:, :, None]
    for _ in range(3):
        delta = F.grid_sample(maps[:, 2:], q, align_corners=False).movedim(1, -1)
        q = (target - delta - coeff[:, None, None, 2]) @ inverse[:, None]
    mass, opd = F.grid_sample(maps[:, :2], q, align_corners=False).unbind(1)
    phase = 2 * math.pi * (path[:, None] - opd / mass.clamp_min(1e-10))
    overlap = amp[:, None] * mass
    otf = (overlap * torch.complex(phase.cos(), phase.sin())).sum(-1) / count[:, None]
    return torch.where(usable[:, None], otf, 0.0)


def _pupil_rays(lens, unit, depth, angles, wavelength, scale):
    """Launch double-precision coherent rays with object-space relative OPL."""
    z, radius = lens.get_entrance_pupil()
    pupil = F.pad(unit * float(radius) * scale, (0, 1), value=float(z))
    slopes = angles.unsqueeze(-2)
    if math.isinf(depth):
        if lens.ray_aiming:
            tx, ty = angles.atan().to(lens.dtype).unbind(-1)
            offset = lens._chief_ray_pupil_offset(tx, ty, z)
            pupil = pupil + F.pad(offset.unsqueeze(-2), (0, 1))
        direction = F.normalize(F.pad(slopes, (0, 1), value=1.0), dim=-1)
    else:
        if not math.isfinite(depth) or depth >= 0:
            raise ValueError("A finite object depth must be negative.")
        obj = F.pad(slopes, (0, 1), value=1.0) * depth
        direction = F.normalize(pupil - obj, dim=-1)
    launch_z = -max(float(lens.surfaces[0].r), 2.0)
    origin = pupil + direction * ((launch_z - z) / direction[..., 2:3])
    if math.isinf(depth):
        direction = direction.expand_as(origin)
        initial = (origin[..., :2] * direction[..., :2]).sum(-1, keepdim=True)
    else:
        # Rationalize the path difference to retain precision at long conjugates.
        delta = origin[..., :2]
        center = origin.new_tensor([0.0, 0.0, launch_z]) - obj
        initial = (delta * (delta - 2 * obj[..., :2])).sum(-1, keepdim=True) / (
            (origin - obj).norm(dim=-1, keepdim=True)
            + center.norm(dim=-1, keepdim=True)
        )
    ray = Ray(origin, direction, wvln=wavelength, device=lens.device, is_coherent=True)
    ray.opl = initial
    return ray


class GeoLensObjectives:
    """Differentiable lens objectives using a common reference for all colors."""

    def _quality_wavelengths(self, wvlns):
        values = self.design_wavelengths if wvlns is None else wvlns
        waves = tuple(float(w) for w in values)
        if not waves or not all(math.isfinite(w) and 0.1 < w < 10 for w in waves):
            raise ValueError("Expected wavelengths in micrometers in (0.1, 10).")
        return waves

    def loss_mtf(
        self,
        num_ring=5,
        num_arm=1,
        spp=1024,
        wvlns=None,
        depth=None,
        pupil_sampling="uniform",
        **kwargs,
    ):
        """Trace a ring-arm grid and evaluate the geometric MTF deficit.

        Pass frequencies and weighting options to loss_mtf_from_rays. The
        default uniform pupil is shared across wavelengths and fields.
        """
        waves = self._quality_wavelengths(wvlns)
        freqs = mtf_frequencies(
            self,
            kwargs.pop("freqs", None),
            kwargs.pop("nyquist_fractions", (0.125, 0.25, 0.5)),
        )
        caps = ring_mtf_limits(self, waves, freqs, num_ring, depth=depth)
        rays = [
            self.trace2sensor(
                self.sample_ring_arm_rays(
                    num_ring,
                    num_arm,
                    spp,
                    depth=depth,
                    wvln=w,
                    pupil_sampling=pupil_sampling,
                    sample_more_off_axis=False,
                )
            )
            for w in waves
        ]
        return self.loss_mtf_from_rays(
            rays, freqs=freqs, diffraction_limits=caps, **kwargs
        )

    def loss_mtf_from_rays(
        self,
        traced_rays,
        freqs=None,
        nyquist_fractions=(0.125, 0.25, 0.5),
        use_weight_mask=True,
        radial_weight_mask=(2.0, 1.0),
        return_mtf=False,
        *,
        diffraction_limits=None,
    ):
        """Return the geometric MTF deficit from traced sensor bundles.

        Args:
            traced_rays: One Ray per wavelength with origins [..., samples, 3].
            freqs: Positive frequencies in cycles/mm.
            nyquist_fractions: Default frequencies as fractions of Nyquist.
            use_weight_mask: Weight fields by detached primary spot RMS.
            radial_weight_mask: Axis and edge weights or None for uniform rings.
            return_mtf: Also return [..., frequencies, 2] MTF, tangential first.
            diffraction_limits: Optional frozen limits [wavelength, ring, frequency]
                for ring-arm rays. Raw rays lack field and depth information,
                so the default uses nominal F-number. Use loss_mtf for a
                finite-conjugate ring grid with measured working F-numbers.

        Complex OTFs share an origin to retain lateral color and are multiplied
        by the circular diffraction limit before averaging. A missing color
        contributes zero contrast. Lost fields retain their full penalty.
        """
        if not traced_rays:
            raise ValueError("Provide at least one traced wavelength.")
        hits = torch.stack([ray.o[..., :2] for ray in traced_rays])
        valid = torch.stack(
            [ray.is_valid > 0 for ray in traced_rays]
        ) & hits.isfinite().all(-1)
        frequencies = mtf_frequencies(self, freqs, nyquist_fractions).to(hits)
        waves = torch.stack([ray.wvln.reshape(()) for ray in traced_rays]).to(hits)
        primary = (waves - self.primary_wvln).abs().argmin()
        with torch.no_grad():
            rms, center = spot_statistics(hits[primary].detach(), valid[primary])
            directions = image_directions(center, self.r_sensor)
        projected = hits @ directions.transpose(-1, -2)
        otf, count = geometric_otf(projected, valid, frequencies)
        if diffraction_limits is None:
            limit = diffraction_mtf(frequencies, waves[:, None], abs(float(self.fnum)))
            limits = limit.view(len(traced_rays), *([1] * rms.ndim), -1, 1)
        else:
            if rms.ndim != 2 or diffraction_limits.shape != (
                len(waves),
                rms.shape[0],
                len(frequencies),
            ):
                raise ValueError(
                    "Expected diffraction limits [wavelength, ring, frequency]."
                )
            limits = diffraction_limits.to(hits)[:, :, None, :, None]
        mtf = (otf * limits).mean(dim=0).abs().clamp_max(1)
        loss = _mtf_loss(
            mtf, rms, count[primary] == 0, use_weight_mask, radial_weight_mask
        )
        return (loss, mtf) if return_mtf else loss

    def _pupil_quality(
        self, num_ring, num_arm, samples, wvlns, depth, off_axis, scale, freqs=None
    ):
        if self.aper_idx is None:
            raise ValueError("Pupil objectives require a defined stop.")
        if (
            min(num_ring, num_arm, samples) < 1
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError("Sampling counts and pupil scale must be positive.")
        depth = float(self.obj_depth if depth is None else depth)
        if depth <= -INFINITY_DISTANCE:
            depth = math.inf
        waves = self._quality_wavelengths(wvlns)
        primary = min(
            range(len(waves)), key=lambda i: abs(waves[i] - self.primary_wvln)
        )
        kw = {"dtype": torch.float64, "device": self.device}
        ring = torch.linspace(0, 1, num_ring, **kw)
        angle = (ring.sqrt() if off_axis else ring) * self.rfov
        arm = torch.arange(num_arm, **kw) * (2 * math.pi / num_arm)
        tangent = angle.tan()[:, None, None] * torch.stack([arm.cos(), arm.sin()], -1)
        square = self.surfaces[self.aper_idx].is_square
        if square:
            scale = scale / math.sqrt(2)
        if freqs is None:
            sample = uniform_unit_square if square else uniform_unit_disk
            unit = sample(samples, **kw)
        else:
            if samples < 3:
                raise ValueError("num_pupil must be at least three.")
            axis = (torch.arange(samples, **kw) + 0.5) * 2 / samples - 1
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            xy = torch.stack((xx.flatten(), yy.flatten()), -1)
            mask = xy.square().sum(-1) <= 1
            indices = (
                torch.arange(len(xy), device=self.device)
                if square
                else mask.nonzero().flatten()
            )
            unit = xy[indices]
            # Include the exact pupil center as a reference on even grids.
            # It is excluded from the area quadrature.
            unit = F.pad(unit, (0, 0, 0, 1))
        contributions = []
        visibility = []
        for i in [primary] + [i for i in range(len(waves)) if i != primary]:
            ray = _pupil_rays(self, unit, depth, tangent, waves[i], scale)
            traced = self.trace2sensor(ray)
            valid = (
                (traced.is_valid > 0)
                & traced.o.isfinite().all(-1)
                & traced.opl[..., 0].isfinite()
            )
            hit = traced.o[..., :2]
            if i == primary:
                # Identify the stop-centered sample before checking downstream
                # clipping. A surviving marginal ray cannot stand in for it.
                dist = traced.stop_dist
                index = dist.argmin(dim=-1, keepdim=True)
                reference = hit.gather(-2, index[..., None].expand(*index.shape, 2))
                live = valid.gather(-1, index).squeeze(-1) & dist.amin(-1).isfinite()
                reference = torch.where(live[..., None, None], reference, 0.0)
                if freqs is not None:
                    rms, _ = spot_statistics(hit.detach(), valid)
                    directions = image_directions(
                        reference.squeeze(-2).detach(), self.r_sensor
                    )
            n_img = self._image_ior(traced.wvln)
            exit_z = float(self.get_exit_pupil()[0])
            ep = traced.prop_to(exit_z, n=n_img)
            to_image = torch.cat(
                [
                    reference - ep.o[..., :2],
                    (self.d_sensor - exit_z).expand_as(ep.o[..., :1]),
                ],
                -1,
            )
            distance = to_image.norm(dim=-1)
            # A virtual exit pupil beyond the image has a negative final leg.
            path = ep.opl[..., 0] + n_img * (self.d_sensor - exit_z).sign() * distance
            valid = valid & live[..., None] & path.isfinite()
            # Exclude the extra chief used only for reference on a pupil grid.
            samples_valid = valid if freqs is None else valid[..., :-1]
            measured = samples_valid.sum(-1) >= 3
            valid = valid & measured[..., None]
            if i == primary:
                live = live & measured
            weight = valid.sum(-1).clamp_min(1)
            piston = torch.where(valid, path, 0.0).sum(-1) / weight
            opd = torch.where(
                valid, (path - piston[..., None]) / (waves[i] * 1e-3), 0.0
            )
            visibility.append(measured)
            if freqs is None:
                contributions.append(opd.norm(dim=-1) / weight.sqrt())
            else:
                cosine = to_image[..., :2] / distance[..., None].clamp_min(1e-12)
                cosine = torch.where(valid[..., None], cosine, 0.0)
                shifts = (
                    freqs[:, None, None]
                    * directions.unsqueeze(-3)
                    * (waves[i] * 1e-3 / n_img)
                )
                contributions.append(
                    _pupil_otf(
                        unit[:-1],
                        indices,
                        samples,
                        opd[..., :-1].flatten(0, 1),
                        valid[..., :-1].flatten(0, 1),
                        cosine[..., :-1, :].flatten(0, 1),
                        shifts.reshape(num_ring * num_arm, -1, 2),
                    )
                )
        visible = torch.stack(visibility)
        if not bool(visible.any()):
            raise ValueError("No measurable wavefront at the selected fields.")
        if freqs is not None:
            mtf = torch.stack(contributions).mean(0).abs().clamp_max(1)
            return mtf.reshape(num_ring, num_arm, -1, 2), rms, ~live
        if not bool(visible.flatten(1).any(1).all()):
            raise ValueError("A wavelength has no measurable wavefront.")
        errors = torch.stack(contributions)
        worst = errors.amax(dim=(1, 2), keepdim=True)
        errors = torch.where(visible, errors, worst.detach())
        weight = (1 + ring.square()).view(1, -1, 1).expand_as(errors)
        return ((errors * weight).sum() / weight.sum()).to(self.dtype)

    def loss_wavefront_rms(
        self,
        num_ring=5,
        num_arm=1,
        num_rays=1024,
        wvlns=None,
        scale_pupil=1.0,
        depth=None,
        sample_more_off_axis=False,
    ):
        """Compute piston-free RMS wavefront error in waves.

        The reference sphere is centered on the primary chief-ray intercept.
        Wavelengths are in micrometers, depth in mm. All fields share uniform
        samples across the entrance pupil. Empty fields take the worst live
        error for that wavelength. An entirely lost wavelength raises ValueError.
        """
        return self._pupil_quality(
            num_ring, num_arm, num_rays, wvlns, depth, sample_more_off_axis, scale_pupil
        )

    def loss_mtf_pupil(
        self,
        num_ring=5,
        num_arm=1,
        num_pupil=64,
        wvlns=None,
        freqs=None,
        nyquist_fractions=(0.125, 0.25, 0.5),
        use_weight_mask=True,
        radial_weight_mask=(2.0, 1.0),
        depth=None,
        sample_more_off_axis=False,
        return_mtf=False,
    ):
        """Compute a differentiable diffraction MTF deficit from the exit pupil.

        num_pupil is the grid width across the entrance pupil. Increase it
        until the unwrapped OPD is resolved for the aberrations of interest.
        Frequencies and field weights follow loss_mtf_from_rays. With
        return_mtf, also return MTF [rings, arms, frequencies, 2].
        """
        f = mtf_frequencies(self, freqs, nyquist_fractions)
        mtf, rms, lost = self._pupil_quality(
            num_ring, num_arm, num_pupil, wvlns, depth, sample_more_off_axis, 1.0, f
        )
        loss = _mtf_loss(mtf, rms, lost, use_weight_mask, radial_weight_mask).to(
            self.dtype
        )
        return (loss, mtf.to(self.dtype)) if return_mtf else loss
