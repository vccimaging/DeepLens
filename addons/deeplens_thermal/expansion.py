"""Isotropic expansion of refractive surfaces."""

import torch

from deeplens.geometric_surface import Aspheric, Spheric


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
