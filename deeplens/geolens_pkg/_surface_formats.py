# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Exact conversion of sequential surface coefficients to millimetres or radians."""

import math
from decimal import Decimal, InvalidOperation, localcontext

import torch

from ..geometric_surface import Aspheric
from ..phase_surface import Binary2Phase

ZEMAX_MM = {"MM": 1.0, "CM": 10.0, "IN": 25.4, "METER": 1000.0, "M": 1000.0}
CODEV_MM = {"MM": 1.0, "M": 1.0, "CM": 10.0, "C": 10.0, "I": 25.4, "IN": 25.4}


def _to_float(scaled, name):
    """Reject coefficient loss during conversion from extended-range arithmetic."""
    value = float(scaled)
    if not math.isfinite(value) or abs(Decimal(value) - scaled) > abs(scaled) * Decimal(
        torch.finfo(torch.float64).eps
    ):
        raise ValueError(f"{name} cannot be represented at float64 precision.")
    return value


def scale_radial(value, power, unit_mm):
    """Convert a coefficient of r^power for a sag or optical path in file units."""
    if unit_mm == 1.0 or value == 0:
        return value
    return _to_float(Decimal(value) * Decimal(str(unit_mm)) ** (1 - power), f"a{power}")


def _series(data, first, max_count, name):
    """Unpack sparse coefficients after validating count and trailing data."""
    count = data.get(first)
    if count is None or not 0 <= count <= max_count or count != int(count):
        raise ValueError(
            f"{name} requires an integer XDAT {first} count in 0..{max_count}."
        )
    if any(slot > first + 1 + count and value for slot, value in data.items()):
        raise ValueError(f"{name} has nonzero XDAT beyond the declared term count.")
    return [data.get(i + first + 2, 0) for i in range(int(count))]


def normalized_terms(surface, unit_mm, idx):
    """Expand XASPHERE, even XOSPHERE or Qcon into [a2, a4, ...]."""
    kind = surface["TYPE"]
    where = f"Zemax {kind} surface {idx}"
    data = surface.get("XDAT", {})
    # Preserve the XASPHERE representation's binary64 inputs on round trips.
    if kind == "XASPHERE":
        data = {slot: float(value) for slot, value in data.items()}
    qcon = kind == "QED_TYPE"
    if qcon:
        if data.get(1) != 1:
            raise NotImplementedError(f"{where} requires the Qcon basis (type 1).")
        if "PPAR" in surface or "PZUP" in surface or surface.get("_modified_xdat"):
            raise NotImplementedError(f"{where} has a solve or pickup.")
        if any(slot > 103 for slot in data):
            raise ValueError(f"{where} has invalid Qcon XDAT index.")
        terms = _series(data, 2, 100, where)
        if any(terms[8:]):
            raise NotImplementedError(f"{where} has nonzero Qcon terms above r^18.")
        terms = terms[:8]
    else:
        terms = _series(data, 1, Aspheric.MAX_XASPHERE_TERMS, where)
    radius = data.get(3 if qcon else 2, 0)
    if radius <= 0:
        raise ValueError(f"{where} requires a positive XDAT normalization radius.")
    if kind == "XOSPHERE":
        if any(terms[::2]):
            raise NotImplementedError(f"{where} has nonzero odd radial powers.")
        terms = terms[1::2]
    if kind != "XASPHERE":
        while terms and not terms[-1]:
            terms.pop()
    with localcontext() as ctx:
        ctx.prec = 50
        if qcon:
            # Forbes Qcon uses u⁴ P_m^(0,4)(2u² − 1), u = r / R.
            # Expand the shifted Jacobi basis with exact integer weights.
            terms = [0] + [
                sum(
                    (-1) ** (m - j)
                    * math.comb(m + 4, m - j)
                    * math.comb(m + j + 4, j)
                    * terms[m]
                    for m in range(j, len(terms))
                )
                for j in range(len(terms))
            ]
        mm = Decimal(str(unit_mm))
        scale = Decimal(radius) * mm
        return [
            _to_float(Decimal(value) * mm / scale**power, f"{where} a{power}")
            if value
            else 0.0
            for power, value in zip(range(2, 2 * len(terms) + 1, 2), terms)
        ]


def _binary2(r, d_next, mat2, is_square, radius, order, terms):
    """Build a planar phase without losing order or unrepresentable terms."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("A binary phase requires a positive normalization radius.")
    if not math.isfinite(order) or order != int(order):
        raise ValueError("Diffraction order must be a finite integer.")
    if any(terms[6:]):
        raise NotImplementedError("Binary2Phase supports powers through r^12.")
    coeffs = {f"order{2 * i}": float(value) for i, value in enumerate(terms[:6], 1)}
    phase = Binary2Phase(
        r=r, d_next=d_next, mat2=mat2, is_square=is_square, norm_radii=radius, **coeffs
    )
    for attr, value in coeffs.items():
        stored = getattr(phase, attr).item()
        if not math.isfinite(stored) or not math.isclose(
            value, stored, rel_tol=torch.finfo(d_next.dtype).eps
        ):
            raise ValueError(
                f"Phase {attr} cannot be represented at {d_next.dtype} precision."
            )
    phase.diffraction_order = int(order)
    return phase


def zemax_binary2(surface, unit_mm, r, d_next, mat2, is_square):
    """Convert BINARY_2 coefficients in radians with a physical radius."""
    data = surface.get("XDAT", {})
    terms = _series(data, 1, Aspheric.MAX_XASPHERE_TERMS, "BINARY_2")
    radius = float(data.get(2, 0)) * unit_mm
    return _binary2(r, d_next, mat2, is_square, radius, surface.get("PARM0", 1), terms)


def codev_phase_command(surface, key, values):
    """Parse the radial optical-path polynomial belonging to a DIF DOE."""
    if key == "DIF":
        if values != ["DOE"] or "doe" in surface:
            raise NotImplementedError("Code V command DIF requires a single DOE.")
        surface["doe"] = {"coeffs": {}}
        return
    if "doe" not in surface:
        raise ValueError(f"Code V {key} must follow DIF DOE.")
    doe = surface["doe"]
    if key == "HCO":
        if not values or len(values) % 2:
            raise ValueError("HCO requires pairs of coefficient names and values.")
        for name, raw in zip(values[::2], values[1::2]):
            if (
                not name.startswith("C")
                or not name[1:].isdigit()
                or not 1 <= int(name[1:]) <= 6
            ):
                raise NotImplementedError(f"Unsupported Code V DOE term {name}.")
            try:
                value = Decimal(raw)
            except InvalidOperation as exc:
                raise ValueError(f"Invalid HCO coefficient {raw!r}.") from exc
            if not value.is_finite():
                raise ValueError("HCO requires finite coefficients.")
            doe["coeffs"][int(name[1:])] = value
    elif key == "HCT":
        if values != ["R"]:
            raise NotImplementedError(
                "Only rotational Code V DOE surfaces are supported."
            )
    elif key in ("HWL", "HOR"):
        if len(values) != 1:
            raise ValueError(f"Code V {key} expects one number.")
        doe[key] = float(values[0])


def codev_binary2(surface, r, d_next, mat2, is_square, primary_wvln):
    """Convert a Code V optical path in mm at HWL [nm] to phase [rad]."""
    if surface["curvature"] or surface["conic"] or any(surface["asph_coeffs"].values()):
        raise NotImplementedError("Code V DIF DOE requires a flat substrate.")
    doe = surface["doe"]
    wavelength = doe.get("HWL", primary_wvln * 1000) * 1e-6
    if not math.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Code V HWL must be positive.")
    if not doe["coeffs"]:
        raise ValueError("Code V DIF DOE has no HCO coefficients.")
    terms = [
        _to_float(
            doe["coeffs"].get(i, 0)
            * Decimal(r) ** (2 * i)
            * Decimal(math.tau / wavelength),
            f"DOE C{i}",
        )
        for i in range(1, 7)
    ]
    return _binary2(r, d_next, mat2, is_square, r, doe.get("HOR", 1), terms)


def codev_phase_text(phase, primary_wvln):
    """Emit the equivalent rotational optical-path polynomial in millimetres."""
    text = f"  DIF DOE\n  HOR {phase.diffraction_order}\n  HWL {primary_wvln * 1000}\n  HCT R\n"
    factor = Decimal(float(primary_wvln) * 1e-3 / math.tau)
    radius = Decimal(float(phase.norm_radii))
    for i in range(1, 7):
        a = Decimal(getattr(phase, f"order{2 * i}").item())
        coeff = _to_float(a * factor / radius ** (2 * i), f"DOE C{i}")
        text += f"  HCO C{i} {coeff:.16e}\n"
    return text
