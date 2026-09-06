# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Validate bounded native JSON prescriptions before importing the optical core."""

import json
import math
import re

MAX_PRESCRIPTION_BYTES = 1024 * 1024
MAX_SURFACES = 64


def _number(value):
    """Require a finite JSON number, without coercing strings or booleans."""
    if type(value) not in (int, float):
        raise ValueError("Prescription numeric fields must be finite scalar numbers.")
    try:
        value = float(value)
    except OverflowError:
        raise ValueError("Prescription numeric fields must be finite.") from None
    if not math.isfinite(value):
        raise ValueError("Prescription numeric fields must be finite.")
    return value


def _vector(value, length):
    """Require a flat numeric list of the specified length."""
    if not isinstance(value, list) or len(value) != length:
        raise ValueError("Prescription vector has an unsupported shape.")
    return [_number(item) for item in value]


def _material(value):
    """Allow catalog names and finite positive inline index/Abbe materials."""
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 128
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError(
            "Materials must be bounded catalog names or index/Abbe strings."
        )
    if "/" in value:
        parts = value.split("/")
        try:
            valid = len(parts) == 2 and all(
                math.isfinite(float(part)) and float(part) > 0 for part in parts
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Inline material index and Abbe number must be positive.")
    return value


def _object(pairs):
    """Reject duplicate keys rather than allowing ambiguous prescriptions."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Prescription JSON contains duplicate keys.")
        result[key] = value
    return result


def validate_prescription(raw: bytes) -> dict:
    """Return normalized native JSON for supported centered refractive lenses.

    Accepts Spheric, Aspheric, Plane, Aperture, and Stop surfaces; lengths are
    millimetres and wavelengths micrometres. Geometry uses native ``d_next``
    spacing and curvature/legacy-asphere precedence. Derived scalar metadata
    is accepted but omitted. No optical core, checkpoint, or material file is
    loaded. The caller must write and load the returned dict, not the input.

    Args:
        raw (bytes): UTF-8 JSON prescription, at most one MiB.

    Returns:
        dict: Validated prescription ready for the native GeoLens JSON loader.

    Raises:
        ValueError: Malformed, oversized, unsupported, or inconsistent input.
            Messages never include prescription contents.
    """
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_PRESCRIPTION_BYTES:
        raise ValueError("A prescription must contain at most one MiB of JSON bytes.")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
    except (UnicodeError, ValueError, RecursionError):
        raise ValueError("Prescription must be valid unambiguous UTF-8 JSON.") from None
    root_keys = {
        "surfaces",
        "info",
        "r_sensor",
        "sensor_size",
        "(sensor_size)",
        "sensor_res",
        "primary_wvln",
        "wvln_rgb",
        "obj_depth",
        "enpd",
        "foclen",
        "fnum",
        "d_sensor",
        "(d_sensor)",
    }
    if not isinstance(data, dict) or data.keys() - root_keys:
        raise ValueError("Unsupported prescription fields or document structure.")
    surfaces = data.get("surfaces")
    if not isinstance(surfaces, list) or not 1 <= len(surfaces) <= MAX_SURFACES:
        raise ValueError("A prescription must contain between 1 and 64 surfaces.")
    result = {"surfaces": []}
    if "info" in data:
        if not isinstance(data["info"], str) or len(data["info"]) > 4096:
            raise ValueError("Prescription info must be a bounded text string.")
        result["info"] = data["info"]
    for key in ("foclen", "fnum", "d_sensor", "(d_sensor)"):
        if key in data:
            _number(data[key])
    resolution = data.get("sensor_res", [2000, 2000])
    if (
        not isinstance(resolution, list)
        or len(resolution) != 2
        or any(type(value) is not int or not 1 <= value <= 8192 for value in resolution)
    ):
        raise ValueError("Sensor resolution must contain two integers from 1 to 8192.")
    result["sensor_res"] = resolution
    for key in ("sensor_size", "(sensor_size)"):
        if key in data:
            size = _vector(data[key], 2)
            if min(size) <= 0:
                raise ValueError("Sensor size must be positive.")
    if data.get("r_sensor") is not None:
        radius = _number(data["r_sensor"])
        if radius <= 0:
            raise ValueError("Sensor radius must be positive.")
        result["r_sensor"] = radius
        # Native radius/resolution take precedence; parenthesized size is metadata.
        expected = [
            2 * radius * value / math.hypot(*resolution) for value in resolution
        ]
        if "sensor_size" in data and not all(
            math.isclose(actual, target, rel_tol=1e-4, abs_tol=1e-4)
            for actual, target in zip(data["sensor_size"], expected)
        ):
            raise ValueError("Explicit sensor size conflicts with radius/resolution.")
    else:
        size = _vector(data.get("sensor_size", data.get("(sensor_size)")), 2)
        if size[0] * resolution[1] != size[1] * resolution[0]:
            raise ValueError(
                "Sensor size and resolution must have matching aspect ratios."
            )
        result["sensor_size"] = size
    if "primary_wvln" in data:
        result["primary_wvln"] = _number(data["primary_wvln"])
        if not 0.1 < result["primary_wvln"] < 10:
            raise ValueError("Wavelengths must be between 0.1 and 10 micrometres.")
    if "wvln_rgb" in data:
        result["wvln_rgb"] = _vector(data["wvln_rgb"], 3)
        if any(not 0.1 < value < 10 for value in result["wvln_rgb"]):
            raise ValueError("Wavelengths must be between 0.1 and 10 micrometres.")
    if "obj_depth" in data:
        result["obj_depth"] = _number(data["obj_depth"])
        if result["obj_depth"] >= 0:
            raise ValueError("Object depth must be a finite negative distance.")
    if data.get("enpd") is not None:
        result["enpd"] = _number(data["enpd"])
        if result["enpd"] <= 0:
            raise ValueError("Entrance pupil diameter must be positive.")

    surface_keys = {
        "type",
        "r",
        "l",
        "d_next",
        "c",
        "roc",
        "k",
        "ai",
        "ai2",
        "use_ai2",
        "mat1",
        "mat2",
        "pos_xy",
        "vec_local",
        "is_square",
        "diffraction",
        "is_aperture",
        "device",
        "idx",
        "surf_idx",
        "d",
        "(d)",
        "(c)",
        "(mat2_n)",
        "(mat2_V)",
    }
    for source in surfaces:
        if (
            not isinstance(source, dict)
            or len(source) > 64
            or any(
                key not in surface_keys
                and not re.fullmatch(r"\(?ai(?:[2468]|[12][02468]|3[024])\)?", key)
                for key in source
            )
        ):
            raise ValueError("Unsupported surface fields or structure.")
        kind = source.get("type")
        if kind not in ("Spheric", "Aspheric", "Plane", "Aperture", "Stop"):
            raise ValueError(
                "Only spherical, aspheric, plane, and aperture surfaces are supported."
            )
        for key, value in source.items():
            if key not in {
                "type",
                "mat1",
                "mat2",
                "device",
                "ai",
                "pos_xy",
                "vec_local",
                "use_ai2",
                "is_square",
                "diffraction",
                "is_aperture",
            }:
                _number(value)
        for key in ("use_ai2", "is_square", "is_aperture", "diffraction"):
            if key in source and type(source[key]) is not bool:
                raise ValueError("Surface flags must be JSON booleans.")
        if source.get("device", "cpu") != "cpu":
            raise ValueError("Prescription surfaces cannot select a compute device.")
        if (
            source.get("is_square", False)
            or source.get("diffraction", False)
            or ("pos_xy" in source and _vector(source["pos_xy"], 2) != [0, 0])
            or ("vec_local" in source and _vector(source["vec_local"], 3) != [0, 0, 1])
        ):
            raise ValueError(
                "Only centered, untilted, circular surfaces are supported."
            )
        radius = _number(source.get("r", source.get("l") if kind == "Plane" else None))
        spacing = _number(source.get("d_next"))
        if radius <= 0 or spacing < 0:
            raise ValueError("Surface radii must be positive and spacings nonnegative.")
        surface = {"type": kind, "r": radius, "d_next": spacing}
        if "is_aperture" in source:
            surface["is_aperture"] = source["is_aperture"]
        for key in ("mat1", "mat2"):
            if key in source:
                _material(source[key])
        if kind in ("Aperture", "Stop"):
            if source.get("mat2", "air").lower() not in ("air", "vacuum", "occluder"):
                raise ValueError("Aperture surfaces must transmit into air.")
        else:
            surface["mat2"] = _material(source.get("mat2"))
        if kind in ("Spheric", "Aspheric"):
            curvature = _number(source.get("roc", source.get("c")))
            surface["c"] = _number(
                1 / curvature if "roc" in source and curvature else curvature
            )
        if kind == "Aspheric":
            surface["k"] = _number(source.get("k"))
            coefficients = source.get("ai", [])
            if not isinstance(coefficients, list) or len(coefficients) > 16:
                raise ValueError(
                    "Aspheric coefficients must be a flat list of at most 16 numbers."
                )
            surface["ai"] = [_number(value) for value in coefficients]
            # Preserve the native legacy convention without printing coefficient values.
            surface["use_ai2"] = source.get("use_ai2", True)
        elif "ai" in source or "use_ai2" in source:
            raise ValueError("Aspheric coefficients require an Aspheric surface.")
        result["surfaces"].append(surface)
    total = sum(surface["d_next"] for surface in result["surfaces"])
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Total surface spacing must be finite and positive.")
    return result
