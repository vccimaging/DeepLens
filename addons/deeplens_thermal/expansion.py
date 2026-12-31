"""Isotropic expansion of refractive surfaces."""

import torch

from deeplens.geometric_surface import Aspheric, Plane, Spheric


def expand_face(face, scale):
    """Preserve the scaled sag identity z'(scale * r) = scale * z(r)."""
    face.r *= scale
    if isinstance(face, (Spheric, Aspheric)):
        face.c.div_(scale)
    if isinstance(face, Aspheric):
        if face.ai2 is not None:
            face.ai2.div_(scale)
        if face.ai_degree:
            terms = []
            for order in range(4, 4 + 2 * face.ai_degree, 2):
                coefficient = getattr(face, f"ai{order}")
                coefficient.mul_(scale ** (1 - order))
                terms.append(coefficient)
            face.ai = torch.stack(terms)


def rim_sags(face, radius, glass_scale, spacer_scale, *, clamp):
    """Return signed reference and expanded sags at the spacer contact [mm].

    A uniformly expanded face satisfies z_hot(r) = g * z_ref(r/g).
    Evaluating on the original shape keeps both contacts in the same frame
    and permits a moving rim outside the optical clear aperture.
    """
    if (
        face.is_square
        or face.pos_x != 0
        or face.pos_y != 0
        or not torch.equal(face.vec_local, face.vec_global)
    ):
        raise ValueError("Rim contact requires centered, untilted circular surfaces.")
    if isinstance(face, Plane) or radius == 0:
        return 0.0, 0.0
    ratio = spacer_scale / glass_scale
    moved_radius = radius * (min(ratio, 1.0) if clamp else ratio)
    x = face.d_next.new_tensor([radius, moved_radius], dtype=torch.float64)
    y = torch.zeros_like(x)
    if not face.is_within_data_range(x, y).all():
        raise ValueError("Spacer contact is outside the surface sag domain.")
    sag = face.surface_with_offset(x, y, valid_check=False)
    if not torch.isfinite(sag).all():
        raise ValueError("Nonfinite spacer contact sag.")
    return float(sag[0]), glass_scale * float(sag[1])
