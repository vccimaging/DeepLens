"""Radial image projections for centered camera and fisheye lenses."""

import math

import torch


def normalize_projection(projection):
    """Return the canonical projection name for an F-Tan or F-Theta alias."""
    if projection is None:
        return "rectilinear"
    key = (
        str(projection)
        .lower()
        .strip()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )
    if key in ("rectilinear", "perspective", "ftan", "ftantheta"):
        return "rectilinear"
    if key in ("ftheta", "fisheye", "equidistant"):
        return "ftheta"
    raise ValueError("Expected 'rectilinear' (F-Tan) or 'ftheta' (equidistant).")


def image_height_ratio(angle, projection):
    """Ideal radial height divided by focal length at an angle in radians."""
    if normalize_projection(projection) == "ftheta":
        return angle
    return angle.tan() if torch.is_tensor(angle) else math.tan(angle)


def field_angle(ratio, projection):
    """Invert the radial image law. Return field angle in radians."""
    if normalize_projection(projection) == "ftheta":
        return ratio
    return ratio.atan() if torch.is_tensor(ratio) else math.atan(ratio)


def _radial_scale(xy, inverse=False):
    """Convert the radial magnitude while preserving a finite derivative at zero."""
    r2 = xy.square().sum(-1, keepdim=True)
    r = r2.clamp_min(1e-8).sqrt()
    ratio = r.tan() / r if inverse else r.atan() / r
    near = 1 + r2 / 3 if inverse else 1 - r2 / 3
    return xy * torch.where(r2 < 1e-8, near, ratio)


def ideal_image_xy(tan_x, tan_y, foclen, projection):
    """Map Cartesian object slopes to an ideal image vector in mm."""
    slopes = torch.stack((tan_x, tan_y), dim=-1)
    if normalize_projection(projection) == "ftheta":
        slopes = _radial_scale(slopes)
    return slopes * foclen


def object_slopes(image_xy, foclen, projection):
    """Return object slopes for a vector of ideal image coordinates in mm."""
    ratio = image_xy / foclen
    if normalize_projection(projection) == "ftheta":
        if bool((ratio.norm(dim=-1) >= math.pi / 2).any()):
            raise ValueError("F-Theta image point requires a field below 90 degrees.")
        return _radial_scale(ratio, inverse=True)
    return ratio
