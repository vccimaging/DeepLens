"""Real image-side cone angles measured at the physical aperture stop."""

import math
from copy import copy

import torch

from ..geometric_surface import Aperture, Aspheric, Plane, Spheric, ThinLens
from ..light import Ray
from ..phase_surface import Binary2Phase


def _open_lens(lens):
    """Ignore clear-aperture clipping while retaining the sag and Snell domains."""
    trace = copy(lens)
    trace.surfaces = [copy(s) for s in lens.surfaces]
    for face in trace.surfaces:
        if type(face) not in (
            Aperture,
            Plane,
            ThinLens,
            Spheric,
            Aspheric,
            Binary2Phase,
        ):
            raise NotImplementedError(
                "Working F-number requires centered rotational surfaces."
            )
        if (
            face.pos_x.item()
            or face.pos_y.item()
            or not torch.equal(face.vec_local, face.vec_global)
        ):
            raise NotImplementedError("Working F-number requires centered surfaces.")
        face.is_square = False
        if isinstance(face, (Aspheric, Spheric)):
            face.r = max(float(face.r), face.max_height())
        else:
            face.r = math.inf
    return trace


def _marginal_bundle(lens, wvln, depth, field_slope, ep_z, ep_r, radius, fraction):
    """Solve launch positions for a chief and four marginal stop intercepts per field."""
    pupil = field_slope.new_tensor([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]])
    target = pupil * (fraction * radius)
    field = torch.stack((torch.zeros_like(field_slope), field_slope), -1)[
        :, None, None, :
    ]
    # Unknowns are the two intercept coordinates on the front vertex plane.
    # Starting at a nearby plane avoids cancellation for distant conjugates.
    inv_distance = 0.0 if math.isinf(depth) else -1.0 / depth
    initial = (target * (ep_r / radius) - field[:, :, 0] * ep_z) / (
        1 + ep_z * inv_distance
    )

    def launch(xy):
        slope = field * (1 + ep_z * inv_distance) + xy * inv_distance
        direction = torch.cat((slope, torch.ones_like(slope[..., :1])), -1)
        origin = torch.cat((xy, torch.zeros_like(xy[..., :1])), -1)
        return Ray(origin - direction, direction, wvln, device=lens.device)

    eps = torch.finfo(field_slope.dtype).eps
    tol = 64 * eps * max(1.0, abs(ep_z), radius)
    h = eps ** (1 / 3) * max(1.0, ep_r)
    offsets = target.new_tensor([[0.0, 0.0], [h, 0.0], [0.0, h]])
    xy = initial
    for _ in range(12):
        rays = launch(xy[..., None, :] + offsets)
        hits, _ = lens.trace(rays, surf_range=range(lens.aper_idx + 1))
        center = hits.o[:, :, 0, :2]
        error = target - center
        good = (hits.is_valid[:, :, 0] > 0) & (error.norm(dim=-1) <= tol)
        if bool(good.all()):
            break
        # Each ray has its own 2 x 2 Jacobian. A singular target is retried
        # at a smaller pupil, without moving other converged rays.
        jac = (hits.o[:, :, 1:, :2] - center[..., None, :]).transpose(-1, -2) / h
        delta, info = torch.linalg.solve_ex(jac, error.unsqueeze(-1))
        usable = (info == 0) & (hits.is_valid > 0).all(-1) & ~good
        xy = torch.where(usable[..., None], xy + delta.squeeze(-1), xy)
    ray = launch(xy[..., None, :])
    # Recheck the stop after the last update before tracing the remaining faces.
    ray, _ = lens.trace(ray, surf_range=range(lens.aper_idx + 1))
    error = (ray.o[:, :, 0, :2] - target).norm(dim=-1)
    ok = (error <= tol) & (ray.is_valid[:, :, 0] > 0)
    if lens.aper_idx + 1 < len(lens.surfaces):
        ray, _ = lens.trace(
            ray, surf_range=range(lens.aper_idx + 1, len(lens.surfaces))
        )
    direction = ray.d[:, :, 0]
    ok &= (
        (ray.is_valid[:, :, 0] > 0)
        & (direction[..., 2] > 0)
        & direction.isfinite().all(-1)
    )
    return direction, ok.all(-1)


class GeoLensWorkingFNumber:
    """Measure real-ray working F-numbers without changing the prescription."""

    @torch.no_grad()
    def working_f_number(self, field_deg=0.0, wvln=None, depth=None):
        """Measure the image cone around the chief ray of a circular stop.

        Args:
            field_deg: Scalar or array of meridional angles in degrees, within ±90.
            wvln: Vacuum wavelength in µm, defaulting to the primary wavelength.
            depth: Negative object coordinate in mm or infinity. The default is
                the lens object depth. Finite fields reference the entrance pupil.

        Returns:
            A dictionary of tensors matching the field shape. The tangential
            and sagittal values use the RMS numerical aperture of the ±Y and
            ±X rays. The working F-number uses all four. Clear apertures are
            opened on a copy. If refraction or the surface domain prevents a
            full cone, the numerical apertures are extrapolated linearly from
            the reported pupil fraction. An unmeasurable cone returns NaN
            and fraction zero. Collimated cones are capped at 10000.
        """
        if self.aper_idx is None:
            raise ValueError("Working F-number requires a stop.")
        stop = self.surfaces[self.aper_idx]
        if stop.is_square:
            raise NotImplementedError("Working F-number requires a circular stop.")
        radius = float(stop.r)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("The aperture radius must be positive and finite.")
        fields = torch.as_tensor(field_deg, device=self.device, dtype=self.dtype)
        if not fields.numel() or not bool((fields.abs() < 90).all()):
            raise ValueError("Fields must be finite and within ±90 degrees.")
        depth = float(self.obj_depth if depth is None else depth)
        if not (depth < 0 or math.isinf(depth)):
            raise ValueError("Depth must be negative or infinite.")
        wavelength = float(self.primary_wvln if wvln is None else wvln)
        if not 0.1 < wavelength < 10:
            raise ValueError("Wavelength must lie within (0.1, 10) µm.")
        w = fields.new_tensor(wavelength)
        trace = _open_lens(self)
        ep_z, ep_r = self.calc_pupil_paraxial(reverse=True)
        if depth == ep_z:
            raise ValueError("Object on the entrance pupil has no defined field angle.")
        slopes = fields.flatten().deg2rad().tan()
        fraction = torch.zeros_like(slopes)
        na_sq = fields.new_full((slopes.numel(), 2), float("nan"))
        pending = torch.arange(slopes.numel(), device=fields.device)
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            directions, usable = _marginal_bundle(
                trace, w, depth, slopes[pending], ep_z, ep_r, radius, scale
            )
            sine = torch.linalg.cross(directions[:, :1], directions[:, 1:]).norm(dim=-1)
            na = self._image_ior(w) * (sine / scale).clamp_max(1.0)
            na_sq[pending[usable]] = na[usable].square().reshape(-1, 2, 2).mean(-1)
            fraction[pending[usable]] = scale
            pending = pending[~usable]
            if not pending.numel():
                break

        def number(squared):
            return (0.5 / squared.sqrt()).clamp_max(10000.0).reshape(fields.shape)

        return {
            "working_f_number": number(na_sq.mean(-1)),
            "tangential": number(na_sq[:, 0]),
            "sagittal": number(na_sq[:, 1]),
            "pupil_fraction": fraction.reshape(fields.shape),
        }
