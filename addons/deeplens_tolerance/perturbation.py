"""Apply manufacturing errors to independent copies of a nominal lens."""

import math
from itertools import pairwise

import torch

from deeplens.geometric_surface import Aspheric, Plane, Spheric


def _overlap_pairs(case):
    """Screen adjacent coaxial refractors for overlap across their common radius."""
    supported = (Plane, Spheric, Aspheric)
    for i, (front, back) in enumerate(pairwise(case.surfaces)):
        if type(front) not in supported or type(back) not in supported:
            continue
        if (
            not torch.equal(front.vec_local, front.vec_global)
            or not torch.equal(back.vec_local, back.vec_global)
            or front.pos_x != back.pos_x
            or front.pos_y != back.pos_y
        ):
            continue
        # Compare both profiles at the same points, including the shared rim.
        r = torch.linspace(
            0, min(front.r, back.r), 64, dtype=case.dtype, device=case.device
        )
        gap = (
            front.d_next
            + back.surface_with_offset(r, 0.0, valid_check=False)
            - front.surface_with_offset(r, 0.0, valid_check=False)
        )
        if not torch.isfinite(gap).all():
            raise ValueError(f"Nonfinite clearance between surfaces {i} and {i + 1}.")
        if (gap < 0).any():
            yield [i, i + 1]


def _tilt(lens, indices, axis, arcmin):
    """Rotate normals and vertices about the first vertex and a global axis."""
    angle = math.radians(arcmin / 60)
    c, s = math.cos(angle), math.sin(angle)
    pivot = lens.surfaces[indices[0]]
    rotation = pivot.vec_local.new_tensor(
        [[1, 0, 0], [0, c, -s], [0, s, c]]
        if axis == "x"
        else [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    )
    z0 = lens.surf_d(indices[0])
    for i in indices:
        face = lens.surfaces[i]
        face.vec_local.copy_(rotation @ face.vec_local)
        if i == indices[0]:
            continue
        offset = torch.stack(
            (face.pos_x - pivot.pos_x, face.pos_y - pivot.pos_y, lens.surf_d(i) - z0)
        )
        dx, dy, dz = rotation @ offset - offset
        face.pos_x.add_(dx)
        face.pos_y.add_(dy)
        # Keep downstream vertices, including the sensor, fixed in space.
        lens.surfaces[i - 1].d_next.add_(dz)
        face.d_next.sub_(dz)


@torch.no_grad()
def perturb(lens, tolerances, errors):
    """Return an independent lens after applying the given additive errors.

    Apply errors in specification order. Tilts follow the right-hand rule
    about the first selected vertex. The pose stores a normal and has no
    independent roll coordinate. Use rigid tilts on rotationally symmetric
    surfaces. Uniform pupil sampling keeps ray generation independent of
    the manufacturing random stream.
    """
    # Pairs that already cross in the nominal lens are not new defects.
    known_overlaps = list(_overlap_pairs(lens))
    case = lens.clone()
    case.pupil_sampling = "uniform"
    for spec, error in zip(tolerances, errors, strict=True):
        if not math.isfinite(error):
            raise ValueError("Manufacturing errors must be finite.")
        indices = spec.indices
        parameter = spec.parameter
        face = case.surfaces[indices[0]]
        if parameter == "d_next_mm":
            face.d_next.add_(error)
        elif parameter == "curvature":
            if not hasattr(face, "c"):
                raise TypeError(f"Surface {indices[0]} has no curvature parameter.")
            face.c.add_(error)
        elif parameter in ("tilt_x_arcmin", "tilt_y_arcmin"):
            axis = "x" if parameter == "tilt_x_arcmin" else "y"
            _tilt(case, indices, axis, error)
        else:
            for i in indices:
                target = case.surfaces[i]
                offset = target.pos_x if parameter == "decenter_x_mm" else target.pos_y
                offset.add_(error)
    _check_spacing(case, known_overlaps)
    case.refresh_optics()
    return case


def _check_spacing(case, known_overlaps=()):
    """Reject invalid axial gaps and sampled overlaps of coaxial profiles."""
    gaps = torch.stack([face.d_next for face in case.surfaces])
    if not (torch.isfinite(gaps) & (gaps >= 0)).all():
        raise ValueError("Perturbation produced an invalid sequential spacing.")
    for pair in _overlap_pairs(case):
        if pair not in known_overlaps:
            raise ValueError(
                f"Invalid sampled clearance between surfaces {pair[0]} and {pair[1]}."
            )
