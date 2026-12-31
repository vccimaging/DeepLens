"""Recover nominal lenses from stored Zemax thermal configurations."""

import math
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from deeplens import GeoLens
from deeplens.geometric_surface import Aperture, Plane, Spheric

from .assembly import Assembly
from .environment import REFERENCE_C
from .io import _FIXED, ThermalData, _read


@dataclass(frozen=True)
class ZmxReference:
    """Independent reference and assembly, retaining the original file metadata."""

    lens: GeoLens
    assembly: Assembly
    data: ThermalData
    source_config: int | None
    reference_config: int | None


def _configuration(data, temperature, pressure):
    matches = [
        c.index
        for c in data.configs
        if c.temperature_c == temperature and c.pressure_atm == pressure
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one configuration at {temperature} °C and {pressure} atm."
        )
    return matches[0]


def _geometry(data, lens):
    """Collect stored values only. A thermal pickup's cached value is never executed."""
    table = {}
    environments = set()
    for line in data.native_records:
        key, *args = line.split()
        key = key.upper()
        if key == "GTCE" and len(args) > 1 and all(float(v) == 0 for v in args[1:]):
            continue
        if key in ("TEMP", "PRES"):
            if args[3:] and tuple(map(float, args[3:])) != _FIXED:
                raise ValueError(f"Only fixed {key} environments can be reconstructed.")
            identifier = (key, int(args[1]))
            if identifier in environments or table or int(args[0]) != 0:
                raise ValueError(
                    "Scoped or repeated Zemax environments cannot be reconstructed."
                )
            environments.add(identifier)
            continue
        if key not in ("CRVT", "THIC", "SDIA", "GLSS") or len(args) < 3:
            raise ValueError(f"Unsupported Zemax configuration operand {key}.")
        i, config = map(int, args[:2])
        if not 1 <= i <= len(lens.surfaces) or not 1 <= config <= data.config_count:
            raise ValueError(f"Invalid {key} surface or configuration index.")
        values = table.setdefault((key, i), {})
        if config in values:
            raise ValueError(
                f"Duplicate {key} for surface {i}, configuration {config}."
            )
        flag = int(args[3]) if len(args) > 3 else 0
        if key == "GLSS":
            name = args[2].strip('"').lower()
            if flag not in (0, 1, 2) or name != lens.surfaces[i - 1].mat2.name:
                raise ValueError(
                    f"Cannot restore changing or unresolved GLSS at surface {i}."
                )
            values[config] = name
        else:
            number = float(args[2])
            if flag not in (0, 1, 4) or not math.isfinite(number):
                raise ValueError(f"Invalid or unsupported {key} operand.")
            if (key == "SDIA" and number <= 0) or (key == "THIC" and number < 0):
                raise ValueError(f"Invalid {key} geometry.")
            values[config] = number
    if any(len(values) != data.config_count for values in table.values()):
        raise ValueError("Incomplete Zemax geometry table.")
    return table


def _restore(lens, table, active, reference):
    """Check the selected body even if it already claims to be nominal."""
    for i, face in enumerate(lens.surfaces, 1):
        if face.is_square or type(face) not in (Spheric, Plane, Aperture):
            raise ValueError(
                "Reconstruction requires circular standard spherical or plane faces."
            )
        for key in ("THIC", "CRVT", "SDIA"):
            values = table.get((key, i))
            if values is None:
                # A plane in air may carry only its axial spacing.
                glass_boundary = face.mat2.name != "air" or (
                    i > 1 and lens.surfaces[i - 2].mat2.name != "air"
                )
                if (
                    key == "THIC"
                    or isinstance(face, Spheric)
                    or (key == "SDIA" and glass_boundary)
                ):
                    raise ValueError(f"Missing {key} at surface {i}.")
                continue
            if key == "CRVT" and not hasattr(face, "c"):
                if any(values.values()):
                    raise ValueError(f"Cannot restore a curved surface from plane {i}.")
                continue
            attr = {"THIC": "d_next", "CRVT": "c", "SDIA": "r"}[key]
            current = getattr(face, attr)
            if not math.isclose(
                float(current), values[active], rel_tol=1e-9, abs_tol=1e-12
            ):
                raise ValueError(
                    f"Stored {key} disagrees with the active configuration on surface {i}."
                )
            value = values[reference]
            if (
                key == "THIC"
                and value == 0
                and (face.mat2.name != "air" or i == len(lens.surfaces))
            ):
                raise ValueError(f"Invalid reference thickness on surface {i}.")
            if active == reference:
                continue  # Preserve full body precision after checking rounded operands.
            if key == "SDIA":
                face.r = value
            else:
                current.fill_(value)


@torch.no_grad()
def load_zmx_reference(
    path, *, gap_model="rim_clamped", mechanical_radii_mm=(), device="cpu"
) -> ZmxReference:
    """Load a nominal 20 °C, 1 atm prescription and its air-gap coefficients.

    For a non-reference body, require a single reference configuration,
    explicit stored geometry and invariant glass types. An omitted active
    index is inferred only from a unique match to the file environment.
    No solves run. The input file and returned source metadata stay unchanged.
    An MPS device request uses CPU to preserve the float64 reference geometry.
    """
    data, _, text, _, _ = _read(path)
    if data.file_format != "zmx" or data.temperature_c is None:
        raise ValueError("Expected a Zemax file with an explicit ENVD.")
    lines = [line.split() for line in text.splitlines() if line.strip()]
    if [
        row[1].upper() for row in lines if row[0].upper() == "UNIT" and len(row) > 1
    ] != ["MM"]:
        raise ValueError("Thermal reconstruction requires explicit Zemax UNIT MM.")
    if any(row[0].upper() == "MODE" and row[1:] != ["SEQ"] for row in lines):
        raise ValueError("Expected a sequential Zemax lens.")
    surfaces = [int(row[1]) for row in lines if row[0].upper() == "SURF"]
    if len(surfaces) < 3 or surfaces != list(range(len(surfaces))):
        raise ValueError("Expected consecutive SURF numbers from object to image.")
    hot = (data.temperature_c, data.pressure_atm) != (REFERENCE_C, 1.0)
    active = reference = None
    if hot or data.configs or data.config_count not in (None, 1):
        if data.config_count != len(data.configs):
            raise ValueError("Incomplete Zemax environment table.")
        reference = _configuration(data, REFERENCE_C, 1.0)
        active = _configuration(data, data.temperature_c, data.pressure_atm)
        if data.active_config is not None and active != data.active_config:
            raise ValueError("Active configuration conflicts with ENVD.")
    if hot and not data.adjust_index:
        raise ValueError("Stored non-reference ENVD must enable index adjustment.")
    if device is not None and torch.device(device).type == "mps":
        device = "cpu"
    lens = GeoLens(device=device, dtype=torch.float64, extended_formats=True)
    lens.pupil_sampling = "uniform"
    # Parse the same decoded snapshot as the metadata reader, including ANSI sources.
    with TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "prescription.zmx"
        snapshot.write_text(text, encoding="utf-8")
        lens.read_lens_zmx(str(snapshot))
    if len(lens.surfaces) != len(surfaces) - 2:
        raise ValueError("Zemax and DeepLens surface indices disagree.")
    table = _geometry(data, lens)
    if table and reference is None:
        raise ValueError("Missing configuration environment for stored geometry.")
    if hot or table:
        _restore(lens, table, active, reference)
    lens.post_computation()
    nominal = replace(data, temperature_c=REFERENCE_C, pressure_atm=1.0)
    assembly = Assembly.from_thermal_data(
        nominal, lens, gap_model=gap_model, mechanical_radii_mm=mechanical_radii_mm
    )
    return ZmxReference(lens, assembly, data, active, reference)
