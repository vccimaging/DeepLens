"""Incoherent power fractions and specular dielectric interactions."""

from dataclasses import dataclass
from numbers import Real

import torch
import torch.nn.functional as F

from deeplens.geometric_surface import Aperture


def fraction(value, name):
    """Validate a scalar incident-power fraction."""
    if torch.is_tensor(value) and value.ndim == 0:
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite fraction in [0, 1].")
    return float(value)


@dataclass(frozen=True)
class Coating:
    """Constant power fractions, or bare Fresnel reflection when R is None."""

    reflectance: float | None
    absorption: float = 0.0


def coatings(surfaces, reflectance, absorption):
    """Resolve one reciprocal coating per interface at the launch wavelength."""
    n = len(surfaces)
    losses = (0.0,) * n if absorption is None else tuple(absorption)
    if isinstance(reflectance, str):
        if reflectance != "fresnel" or any(losses):
            raise ValueError("Bare 'fresnel' interfaces require zero absorption.")
        values = (None,) * n
    else:
        values = tuple(fraction(v, "Reflectance") for v in reflectance)
    if len(values) != n or len(losses) != n:
        raise ValueError("Provide one power fraction per surface.")
    result = []
    for surface, r, a in zip(surfaces, values, losses, strict=True):
        a = fraction(a, "Absorption")
        if (r or 0.0) + a > 1:
            raise ValueError("Reflectance plus absorption cannot exceed one.")
        if isinstance(surface, Aperture):
            if r or a:
                raise ValueError(
                    "An aperture must have zero reflectance and absorption."
                )
            r = 0.0
        result.append(Coating(r, a))
    return tuple(result)


def interact(direction, normal, n1, n2, coating):
    """Return reflected and transmitted directions and R, T for one incident side.

    The normal points into the destination medium. For total internal
    reflection the entire nonabsorbed portion stays in the incident medium.
    """
    ci = (direction * normal).sum(-1).clamp(0, 1)
    reflected = F.normalize(direction - 2 * ci[:, None] * normal, dim=-1)
    # At grazing incidence 1 - cos² can round to one. An index-matched
    # boundary, especially an aperture stop, can never produce TIR.
    if n1 == n2:
        r = ci.new_full(ci.shape, coating.reflectance or 0.0, dtype=torch.float64)
        return reflected, direction, r, 1.0 - (r + coating.absorption)
    eta = n1 / n2
    sin2 = eta**2 * (1 - ci.square())
    tir = sin2 >= 1
    ct = torch.sqrt((1 - sin2).clamp_min(0))
    transmitted = F.normalize(
        eta * direction + (ct - eta * ci)[:, None] * normal, dim=-1
    )
    if coating.reflectance is None:
        rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
        rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
        r = ((rs.square() + rp.square()) / 2).clamp(0.0, 1.0)
    else:
        r = ci.new_full(ci.shape, coating.reflectance, dtype=torch.float64)
    surviving = 1.0 - coating.absorption
    r = torch.where(tir, surviving, r.double())
    return reflected, transmitted, r, 1.0 - (r + coating.absorption)
