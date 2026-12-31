"""Polychromatic measurements on fixed nominal ray bundles."""

import math

import torch

from deeplens import Ray
from deeplens.analysis.mtf import diffraction_mtf, geometric_otf
from deeplens.config import EPSILON
from deeplens.geometric_surface import (
    Aperture,
    Aspheric,
    Plane,
    QTypeFreeform,
    Spheric,
    ThinLens,
)
from deeplens.phase_surface import Binary2Phase


def _symmetric(lens):
    """Can we reflect the nominal launch bundle across y=0?"""
    rotational = (
        Aperture,
        Aspheric,
        Plane,
        QTypeFreeform,
        Spheric,
        ThinLens,
        Binary2Phase,
    )
    return all(
        type(face) in rotational
        and face.pos_x == 0
        and face.pos_y == 0
        and torch.equal(face.vec_local, face.vec_global)
        for face in lens.surfaces
    )


def _focus(ray, row, fallback):
    """Find the plane of minimum RMS radius about the fan's own centroid.

    Each transverse hit varies linearly with z as intercept + z * slope.
    Center both terms over the same valid rays so that a displaced image
    does not pull the fitted focus toward the global optical axis.
    """
    o, d = ray.o[row], ray.d[row]
    valid = (ray.is_valid[row] > 0) & (d[:, 2].abs() > EPSILON)
    valid &= torch.isfinite(o).all(-1) & torch.isfinite(d).all(-1)
    count = valid.sum()
    slope = d[:, :2] / torch.where(valid[:, None], d[:, 2:], 1.0)
    intercept = o[:, :2] - o[:, 2:] * slope

    def centered(values):
        clean = torch.where(valid[:, None], values, 0.0)
        mean = clean.sum(0) / count.clamp_min(1)
        return torch.where(valid[:, None], clean - mean, 0.0)

    ds = centered(slope)
    spread = ds.square().sum()
    # Include the axial component of (slope_x, slope_y, 1) so roundoff
    # near the axis cannot turn a parallel fan into a finite focus.
    scale = count + torch.where(valid[:, None], slope, 0.0).square().sum()
    resolved = (count >= 2) & (spread > (4 * torch.finfo(ds.dtype).eps) ** 2 * scale)
    z = -(centered(intercept) * ds).sum() / torch.where(resolved, spread, 1.0)
    return torch.where(resolved, z, fallback)


def _rms_um(xy, valid, radius):
    """Pool all transmitted colors before measuring RMS around one centroid."""
    count = valid.sum((0, 2)).unsqueeze(-1)
    points = torch.where(valid[..., None], xy, 0.0)
    center = points.sum((0, 2)) / count.clamp_min(1)
    offset = torch.where(valid[..., None], points - center[:, None, :], 0.0)
    variance = offset.square().sum((0, 2, 3)).unsqueeze(-1) / count.clamp_min(1)
    return 1000 * torch.where(count > 0, variance.sqrt(), radius)


class OpticalBench:
    """Freeze field angles, pupil draws and nominal F-number across trials.

    The first call to `evaluate` establishes the nominal image heights and
    fallback focus. The fraction list contains each curve point once. Index
    it with `scored` to preserve the requested field order and multiplicity.
    """

    @torch.no_grad()
    def __init__(
        self,
        lens,
        *,
        fields,
        wavelengths,
        depth,
        spp,
        ray_seed,
        compensation,
        frequency,
        pupil_sampling,
    ):
        self.heights = None
        self._sensor = lens.d_sensor.detach().clone()
        self._waves = self._sensor.new_tensor(wavelengths)
        self._primary = min(
            range(len(wavelengths)),
            key=lambda i: abs(wavelengths[i] - lens.primary_wvln),
        )
        self._frequency = None
        if frequency is not None:
            self._frequency = self._sensor.new_tensor([frequency])
            self._caps = diffraction_mtf(self._frequency, self._waves, lens.fnum)[
                :, None, None
            ]

        generator = torch.Generator(device=lens.device).manual_seed(ray_seed)

        def sample(fractions):
            return lens.sample_from_fov(
                0.0,
                [math.degrees(lens.rfov) * f for f in fractions],
                depth=depth,
                num_rays=spp,
                wvln=wavelengths[self._primary],
                generator=generator,
                pupil_sampling=pupil_sampling,
            )

        positive = list(dict.fromkeys(fields))
        self.scored = [positive.index(f) for f in fields]
        self.fractions = positive.copy()
        launch = sample(positive)
        origins, directions = [launch.o], [launch.d]
        self.mirror_sampling = None
        mirror = [i for i, f in enumerate(positive) if f > 0]
        if frequency is not None and mirror:
            opposite = [-positive[i] for i in mirror]
            self.fractions.extend(opposite)
            if _symmetric(lens):
                self.mirror_sampling = "mirrored_pupil"
                sign = launch.o.new_tensor([1.0, -1.0, 1.0])
                origins.append(launch.o[mirror] * sign)
                directions.append(launch.d[mirror] * sign)
            else:
                self.mirror_sampling = "resampled"
                other = sample(opposite)
                origins.append(other.o)
                directions.append(other.d)

        # Extra diagnostic rows must never alter the scored pupil draws.
        self._axis = None
        if compensation == "refocus":
            if 0.0 in positive:
                self._axis = positive.index(0.0)
            else:
                self._axis = -1
                axis = sample([0.0])
                origins.append(axis.o)
                directions.append(axis.d)
        self._launch = launch
        if len(origins) > 1:
            self._launch = Ray(
                torch.cat(origins),
                torch.cat(directions),
                wavelengths[self._primary],
                device=lens.device,
            )

    @torch.no_grad()
    def evaluate(self, lens):
        """Return field values, sensor z [mm] and valid fractions on the lens device.

        Values have shape [field, 2] for tangential and sagittal MTF, or
        [field, 1] for RMS in µm. Rows added solely to focus are excluded.
        """
        # A zero-area opening blocks even an on-axis grid sample, which
        # otherwise passes the inclusive boundary of a spherical surface.
        closed = any(face.r <= 0 for face in lens.surfaces)
        rays = []
        for wavelength in self._waves:
            ray = self._launch.clone()
            ray.wvln = wavelength
            if closed:
                ray.is_valid.zero_()
            else:
                ray, _ = lens.forward_tracing(
                    ray, range(len(lens.surfaces)), record=False
                )
            rays.append(ray)
        primary = rays[self._primary]
        sensor = self._sensor
        if self._axis is not None:
            sensor = _focus(primary, self._axis, self._sensor)
        if not torch.isfinite(sensor) or sensor <= lens.surf_d(-1):
            raise ValueError("Selected sensor plane is inside the optical system.")
        n = len(self.fractions)
        xy = torch.stack([r.prop_to(sensor).o[:n, :, :2] for r in rays])
        valid = torch.stack([r.is_valid[:n] > 0 for r in rays]) & torch.isfinite(
            xy
        ).all(-1)
        if self.heights is None:
            self._sensor = sensor.clone()
            primary.is_valid[:n] = valid[self._primary].to(xy.dtype)
            y = primary.centroid("chief_ray")[:n, 1]
            self.heights = y.masked_fill(~valid[self._primary].any(-1), torch.nan)

        if self._frequency is None:
            value = _rms_um(xy, valid, float(lens.r_sensor))
        else:
            # Sum complex OTFs before taking the magnitude to retain lateral color.
            spectra, counts = geometric_otf(xy, valid, self._frequency)
            live = (counts > 0).sum(0).clamp_min(1)
            otf = (spectra[..., 0, :] * self._caps).sum(0) / live[:, None]
            value = otf.abs().flip(-1)  # x and y to tangential and sagittal
        return value, sensor, valid.to(xy.dtype).mean((0, 2))
