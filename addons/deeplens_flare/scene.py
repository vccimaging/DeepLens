"""Neighboring optical regions and forward-only surface intersections."""

import math
from dataclasses import dataclass
from itertools import combinations

import torch
import torch.nn.functional as F

from deeplens.geometric_surface import Aperture, Aspheric, Plane, Spheric


def interfaces(lens):
    """Validate an unfolded stack and identify its refracting faces."""
    result = []
    for i, face in enumerate(lens.surfaces):
        if type(face) in (Plane, Spheric, Aspheric):
            result.append(i)
        elif type(face) is Aperture:
            if face.mat2.name != "air" or (
                i and lens.surfaces[i - 1].mat2.name != "air"
            ):
                raise NotImplementedError("Only aperture stops in air are supported.")
        else:
            raise NotImplementedError(
                f"Unsupported surface {i}: {type(face).__name__}."
            )
    return result


def ghost_paths(lens):
    """Yield possible two-reflection pairs in visit order, excluding stops."""
    for second, first in combinations(interfaces(lens), 2):
        yield first, second


@dataclass
class Hit:
    """Distances and destination-facing normals for a single candidate boundary."""

    t: torch.Tensor
    normal: torch.Tensor
    clear: torch.Tensor
    failed: torch.Tensor


def _plane(o, d, tol, side):
    dz = d[:, 2]
    t = -o[:, 2] / dz
    return torch.where((side * dz > 0) & (t > tol) & torch.isfinite(t), t, torch.inf)


def _sphere(c, o, d, tol, side):
    """Find the first forward root on the vertex sheet of the sphere."""
    a = c * d.square().sum(-1)
    b = c * (o * d).sum(-1) - d[:, 2]
    constant = c * o.square().sum(-1) - 2 * o[:, 2]
    det = b.square() - a * constant
    q = -b - torch.copysign(det.clamp_min(0).sqrt(), b)
    roots = torch.stack([q / a, constant / q], dim=-1)
    z = o[:, 2:] + roots * d[:, 2:]
    ok = (
        (det[:, None] >= 0)
        & (roots > tol[:, None])
        & (1 - c * z > 0)
        # On this sheet the derivative of the sphere equation has the
        # opposite sign to the ray's projection on the forward normal.
        & (side * (a[:, None] * roots + b[:, None]) < 0)
        & torch.isfinite(roots)
    )
    return torch.where(ok, roots, torch.inf).amin(-1)


def _asphere(face, o, d, tol, side, bounds):
    """Bracket the first exit from this medium inside the cylindrical aperture.

    Bound the search with the conic domain and an absolute sag envelope.
    Refinement uses Newton only inside a sign bracket. A failed refinement
    is reported separately from an aperture miss.
    """
    r2, zmax = bounds
    dx, dy, dz = d.unbind(-1)
    x, y, z = o.unbind(-1)
    speed2 = dx.square() + dy.square()
    mid = -(x * dx + y * dy) / torch.where(speed2 > 0, speed2, 1.0)
    margin = r2 - (x + mid * dx).square() - (y + mid * dy).square()
    half = (margin.clamp_min(0) / speed2).sqrt()
    half = torch.where(speed2 == 0, torch.inf, half)
    low = torch.maximum(tol, mid - half)
    high = mid + half
    if face.is_square:
        # Restrict the bracket itself so an out-of-bounds crossing cannot
        # hide a later root inside a square aperture.
        for origin, slope, extent in ((x, dx, face.w / 2), (y, dy, face.h / 2)):
            first = (-extent - origin) / slope
            last = (extent - origin) / slope
            low = torch.where(
                slope != 0, torch.maximum(low, torch.minimum(first, last)), low
            )
            high = torch.where(
                slope != 0, torch.minimum(high, torch.maximum(first, last)), high
            )
            high = torch.where((slope == 0) & (origin.abs() > extent), -torch.inf, high)
    zlo = (-zmax - z) / dz
    zhi = (zmax - z) / dz
    low = torch.where(dz != 0, torch.maximum(low, torch.minimum(zlo, zhi)), low)
    high = torch.where(dz != 0, torch.minimum(high, torch.maximum(zlo, zhi)), high)
    active = (
        (margin >= 0)
        & (high >= low)
        & torch.isfinite(high)
        & ((dz != 0) | (z.abs() <= zmax))
    )
    low = torch.where(active, low, 0.0)
    high = torch.where(active, high, 0.0)

    def residual(t):
        a = x[:, None] + t * dx[:, None]
        b = y[:, None] + t * dy[:, None]
        return side * (z[:, None] + t * dz[:, None] - face._sag(a, b))

    # Include the point nearest the axis. A short chord near the vertex
    # can have both of its intersections inside a single uniform step.
    pivot = torch.where((mid > low) & (mid < high), mid, (low + high) * 0.5)
    u = torch.linspace(0.0, 1.0, 17, device=o.device, dtype=o.dtype)
    grid = torch.cat(
        (
            low[:, None] + (pivot - low)[:, None] * u,
            pivot[:, None] + (high - pivot)[:, None] * u[1:],
        ),
        dim=1,
    )
    scores = residual(grid)
    crossings = (scores[:, :-1] <= 0) & (scores[:, 1:] >= 0)
    bracket = active & crossings.any(-1)
    invalid = active & ~torch.isfinite(scores).all(-1)
    if not bracket.any():
        return torch.full_like(tol, torch.inf), invalid
    index = crossings.int().argmax(-1, keepdim=True)
    lo = grid.gather(1, index).squeeze(1)
    hi = grid.gather(1, index + 1).squeeze(1)
    # Secant initialization also retains exact roots at either endpoint.
    f0 = scores.gather(1, index).squeeze(1)
    f1 = scores.gather(1, index + 1).squeeze(1)
    t = torch.where(f1 > f0, lo - f0 / (f1 - f0) * (hi - lo), lo)
    for _ in range(48):
        a, b = x + t * dx, y + t * dy
        value = side * (z + t * dz - face._sag(a, b))
        done = (value.abs() <= tol) | ~bracket
        if done.all():
            break
        gx, gy = face._dfdxy(a, b)
        deriv = side * (dz - gx * dx - gy * dy)
        lo = torch.where(value <= 0, t, lo)
        hi = torch.where(value >= 0, t, hi)
        proposal = t - value / deriv
        step = torch.where(
            (proposal >= lo) & (proposal <= hi), proposal, (lo + hi) * 0.5
        )
        t = torch.where(done, t, step)
    ok = bracket & (t > tol) & (residual(t[:, None]).squeeze(-1).abs() <= tol)
    failed = (bracket & ~ok) | invalid
    return torch.where(ok, t, torch.inf), failed


def _asphere_bounds(face):
    """Return squared usable radius and an absolute bound on axial sag."""
    c = float(face.c)
    q = (1 + float(face.k)) * c**2
    r2 = min(face.r**2, 1 / q) if q > 0 else face.r**2
    zmax = abs(c) * r2
    if face.ai2 is not None:
        zmax += abs(float(face.ai2)) * r2
    for j in range(face.ai_degree):
        zmax += abs(float(getattr(face, f"ai{4 + 2 * j}"))) * r2 ** (2 + j)
    if not math.isfinite(zmax) or not math.isfinite(q):
        raise ValueError("Invalid asphere coefficients.")
    return r2, zmax + 1e-6 * max(1.0, zmax)


def field_launch_z(face):
    """Return a launch plane at least 1 mm ahead of the first clear face.

    The first vertex has z=0. A tilted aperture contributes at most
    radius × sin(tilt) to the axial extent, in addition to the sag.
    """
    extent = face.r * float(face.vec_local[:2].norm())
    if isinstance(face, Aspheric):
        extent += _asphere_bounds(face)[1]
    elif isinstance(face, Spheric) and float(face.c) < 0:
        extent += min(face.r, -float(face.c) * face.r**2)
    return -1.0 - extent


class Boundary:
    """One refractor or stop in its own local coordinate frame."""

    def __init__(self, face, z):
        self.face = face
        face._cache_rotation_matrices()
        self.offset = torch.stack([face.pos_x, face.pos_y, z])
        self.rotation = face._R_to_local
        if (
            not math.isfinite(face.r)
            or face.r <= 0
            or not torch.isfinite(self.offset).all()
        ):
            raise ValueError(
                "Each surface needs a positive radius and finite position."
            )
        if not torch.isfinite(face.vec_local).all() or face.vec_local[2] <= 0:
            raise ValueError("Require a forward-oriented surface normal.")
        if isinstance(face, (Spheric, Aspheric)):
            self.c = float(face.c)
            if not math.isfinite(self.c):
                raise ValueError("Surface curvature must be finite.")
        if isinstance(face, Aspheric):
            self.bounds = _asphere_bounds(face)

    def anchor_launch(self, origin, direction):
        """Advance object-space rays to just outside the first face's bounding sphere.

        Project along each ray so even a tilted, decentered or concave face
        remains ahead. Widen before subtracting distant source coordinates.
        """
        face = self.face
        if isinstance(face, Aspheric):
            radius = math.hypot(face.r, self.bounds[1])
        elif isinstance(face, Spheric):
            # Sag on the vertex sheet never exceeds the transverse radius.
            radius = math.sqrt(2) * face.r
        else:
            radius = face.r
        d = direction.double()
        norm2 = d.square().sum(-1)
        projected = ((self.offset.double() - origin.double()) * d).sum(-1)
        shift = ((projected - (radius + 1.0) * norm2.sqrt()) / norm2).clamp_min(0)
        return (origin.double() + shift[:, None] * d).to(origin.dtype), shift

    def hit(self, origin, direction, side):
        face = self.face
        o = origin - self.offset
        d = direction
        if self.rotation is not None:
            o = face._apply_rotation(o, self.rotation)
            d = face._apply_rotation(d, self.rotation)
        tol = (
            32
            * torch.finfo(d.dtype).eps
            * (1 + origin.abs().amax(-1) + o.abs().amax(-1))
        )
        failed = torch.zeros_like(tol, dtype=torch.bool)
        if isinstance(face, Aspheric):
            t, failed = _asphere(face, o, d, tol, side, self.bounds)
        elif isinstance(face, Spheric) and self.c != 0:
            t = _sphere(self.c, o, d, tol, side)
        else:
            t = _plane(o, d, tol, side)
        point = o + torch.where(torch.isfinite(t), t, 0.0)[:, None] * d
        x, y = point[:, 0], point[:, 1]
        if isinstance(face, Plane):
            # Plane.intersect uses an open aperture at the rim.
            clear = (
                (x.abs() < face.w / 2) & (y.abs() < face.h / 2)
                if face.is_square
                else x.square() + y.square() < face.r**2
            )
            normal = face.vec_global.expand_as(d)
        else:
            clear = face.is_within_boundary(x, y)
            dx, dy = face._dfdxy(x, y)
            normal = F.normalize(
                torch.stack((-dx, -dy, torch.ones_like(x)), -1), dim=-1
            )
        # Only a stop has an opaque mask extending past its opening.
        # A refractor ends at its rim and cannot shadow the other boundary.
        if not isinstance(face, Aperture):
            t = torch.where(clear, t, torch.inf)
        normal = side * normal
        approach = (normal * d).sum(-1)
        failed |= torch.isfinite(t) & (~torch.isfinite(approach) | (approach <= 0))
        if self.rotation is not None:
            normal = face._apply_rotation(normal, face._R_to_global)
        return Hit(t, normal, clear, failed)


class OpticalStack:
    """Region i lies between surface i-1 and surface i, with sensor at index M."""

    def __init__(self, lens, ray):
        interfaces(lens)
        if not lens.surfaces:
            raise ValueError("Expected a populated optical stack.")
        local = lens.clone().to(ray.o.device).astype(ray.o.dtype)
        self.indices = [1.0]
        self.boundaries = []
        for i, face in enumerate(local.surfaces):
            gap = float(face.d_next)
            if not math.isfinite(gap) or gap <= 0:
                raise ValueError("Stray tracing requires positive vertex spacings.")
            n = float(face.mat2.ior(ray.wvln))
            if not math.isfinite(n) or n <= 0:
                raise ValueError("Refractive indices must be finite and positive.")
            self.indices.append(n)
            self.boundaries.append(Boundary(face, local.surf_d(i)))
        self.sensor_z = local.d_sensor
        self.sensor_id = len(self.boundaries)

    def hit(self, i, origin, direction, side):
        if i == self.sensor_id:
            t = (self.sensor_z - origin[:, 2]) / direction[:, 2]
            allow = (direction[:, 2] > 0) & (t > 0) & torch.isfinite(t)
            normal = origin.new_tensor([0.0, 0.0, 1.0]).expand_as(direction)
            return Hit(
                torch.where(allow, t, torch.inf), normal, allow, torch.zeros_like(allow)
            )
        return self.boundaries[i].hit(origin, direction, side)
