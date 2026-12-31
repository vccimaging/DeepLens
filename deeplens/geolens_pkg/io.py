# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Lens file IO for geometric lens systems.

Provides read/write support for three lens prescription formats:

- DeepLens native JSON (.json): `read_lens_json`, `write_lens_json`.
- Zemax sequential (.zmx): `read_lens_zmx`, `write_lens_zmx`.
- Code V sequential (.seq): `read_lens_seq`, `write_lens_seq`.

All lengths are in millimetres [mm] and wavelengths in micrometres [µm],
except field-of-view angles in the .zmx/.seq files, which are in degrees.
"""

import json
import math
from decimal import Decimal, InvalidOperation

import torch

from ..config import DEPTH
from ..geometric_surface import (
    Aperture,
    Aspheric,
    Cubic,
    Plane,
    QTypeFreeform,
    Spheric,
    ThinLens,
)
from ..material import Material
from ..phase_surface import Binary2Phase, Phase
from ..projection import normalize_projection
from ._surface_formats import (
    CODEV_MM,
    ZEMAX_MM,
    codev_binary2,
    codev_phase_command,
    codev_phase_text,
    normalized_terms,
    scale_radial,
    zemax_binary2,
)


def _check_asphere_precision(terms, dtype, first_order=2, *, radius=None):
    """Refuse physical coefficients whose conversion loses the requested precision.

    With a clear radius, a term adding at most 1e-6 mm of sag there is
    accepted even if the dtype cannot hold its digits.
    """
    eps = torch.finfo(dtype).eps
    log_radius = math.log(max(1.0, float(radius))) if radius is not None else 0.0
    log_limit = math.log(torch.finfo(dtype).max)
    cast = torch.tensor(terms, dtype=dtype, device="cpu").tolist()
    for i, (value, stored) in enumerate(zip(terms, cast, strict=True)):
        # A coefficient may fit while its sag contribution at the rim overflows.
        power = first_order + 2 * i
        if (
            log_radius
            and stored
            and math.isfinite(stored)
            and math.log(abs(stored)) + power * log_radius > log_limit
        ):
            raise ValueError(
                f"Aspheric a{power} overflows {dtype} at the clear aperture."
            )
        if not math.isfinite(stored) or not math.isclose(value, stored, rel_tol=eps):
            # A term worth at most 1e-6 mm of sag at the rim is round-off, as
            # for exports: its lost digits cannot move the surface.
            if (
                radius is not None
                and float(radius) > 0
                and value != 0
                and math.isfinite(stored)
                and math.log(abs(value)) + power * math.log(float(radius))
                <= math.log(1e-6)
            ):
                continue
            hint = " Retry with dtype=torch.float64." if dtype != torch.float64 else ""
            raise ValueError(
                f"Aspheric a{first_order + 2 * i} = {value} cannot be represented "
                f"at {dtype} precision.{hint}"
            )


def _square_radius(x_half, y_half):
    """Convert equal rectangular half-widths to DeepLens's half-diagonal."""
    if x_half is None or x_half != y_half or not math.isfinite(x_half) or x_half <= 0:
        raise NotImplementedError(
            "Only square apertures with equal positive half-widths are supported, "
            f"got {x_half} and {y_half} mm."
        )
    return math.hypot(x_half, y_half)


def _material_metadata_agrees(material, metadata):
    """Check a redundant JSON material record against the loaded medium."""
    if not isinstance(metadata, dict):
        return True
    nd = metadata.get("nd")
    if material.name == "air" and type(nd) in (int, float):
        if not math.isclose(nd, 1.0, abs_tol=1e-6):
            return False

    name = metadata.get("name")
    if not isinstance(name, str) or name.strip().lower() == material.name:
        return True
    # Only differing spellings need alias or inline n/V resolution.
    try:
        other = Material(name.strip())
    except (NotImplementedError, ValueError):
        return False
    if material.name == other.name:
        return True
    return (
        material.name.count("/") == other.name.count("/") == 1
        and material.dispersion == other.dispersion == "cauchy"
        and (material.n, material.V) == (other.n, other.V)
    )


def _seq_commands(lines):
    """Yield line numbers and Code V commands, keeping quoted text intact."""
    continued = ""
    for line_num, line in enumerate(lines, 1):
        if continued and (not line.strip() or line.lstrip().startswith("!")):
            continue
        line = continued + line
        continued = ""
        quote = None
        start = 0
        for i, char in enumerate(line):
            if quote is not None:
                if char == quote:
                    quote = None
            elif char in "'\"":
                quote = char
            elif char == "!":
                line = line[:i]
                break
            elif char == ";":
                yield line_num, line[start:i].strip().upper()
                start = i + 1

        tail = line[start:].strip()
        if quote is None and tail.endswith("&"):
            continued = tail[:-1] + " "
        elif tail:
            yield line_num, tail.upper()
    if continued:
        raise ValueError("Incomplete Code V continuation at end of file.")


class GeoLensIO:
    """Mixin providing lens-file I/O for `GeoLens`.

    Adds read/write methods for three lens prescription formats: DeepLens
    native JSON, Zemax sequential (.zmx), and Code V sequential (.seq). The
    JSON format is primary and human-readable, with parenthesised keys (e.g.
    `"(d_sensor)"`) marking optimisable parameters. This class is not
    instantiated directly; it is mixed into `GeoLens`, and its methods read
    from and write to the host lens's state (`surfaces`, `d_sensor`,
    `r_sensor`, `enpd`, `rfov_eff`, etc.).
    """

    def _file_spectrum(self, waves, primary_index):
        """Apply one-based wavelength indices after parsing the active records."""
        if not waves:
            return
        if not 1 <= primary_index <= len(waves):
            raise ValueError("Primary wavelength index is outside the active band.")
        self.set_design_wavelengths(waves, waves[primary_index - 1])

    def _export_spectrum(self, *, reverse=False):
        """Return the active wavelength list and one-based reference index."""
        if self._design_wavelengths is None:
            return list(reversed(self.wvln_rgb)) if reverse else list(self.wvln_rgb), 2
        waves = list(self.design_wavelengths)
        if self.primary_wvln not in waves:
            raise ValueError(
                "Sequential export requires a primary wavelength in the design band. "
                "Use JSON to preserve an independent primary."
            )
        return waves, waves.index(self.primary_wvln) + 1

    @staticmethod
    def _resolve_zmx_glass(glass_record):
        """Resolve a Zemax GLAS record, using embedded model values as fallback."""
        parts = glass_record.split()
        name = parts[0]
        if name.upper() == "___BLANK":
            # Constant index requires both Vd and the partial dispersion to vanish.
            if float(parts[4]) == 0:
                if len(parts) > 5 and float(parts[5]) != 0:
                    raise NotImplementedError(
                        "Zemax glass with zero Vd and nonzero partial dispersion."
                    )
                return f"{parts[3]}/1e38"
            return f"{parts[3]}/{parts[4]}"

        normalized_name = name.lower()
        try:
            # Preserve catalog dispersion whenever the named glass is known.
            Material(normalized_name)
            return normalized_name
        except (NotImplementedError, ValueError):
            # ValueError: a name with "/" that is not a numeric n/V pair.
            pass

        # Zemax model-glass records carry nd/Vd in fields four and five. These
        # values are a safer fallback than guessing a vendor catalog alias.
        if len(parts) >= 5:
            try:
                nd = float(parts[3])
                vd = float(parts[4])
            except ValueError:
                pass
            else:
                if math.isfinite(nd) and nd > 1.0 and math.isfinite(vd) and vd > 0:
                    return f"{nd}/{vd}"

        return normalized_name

    def _set_sensor_from_data(self, data):
        """Set JSON sensor geometry, deriving radius from a legacy size."""
        sensor_res = data.get("sensor_res", (2000, 2000))
        r_sensor = data.get("r_sensor")

        if r_sensor is None:
            sensor_size = data.get("sensor_size", data.get("(sensor_size)"))
            if not isinstance(sensor_size, (list, tuple)) or len(sensor_size) != 2:
                raise ValueError(
                    "Lens data must define a positive r_sensor or a two-value sensor_size."
                )
            try:
                sensor_size = tuple(float(value) for value in sensor_size)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Lens data sensor_size values must be finite positive numbers."
                ) from exc
            if any(not math.isfinite(value) or value <= 0 for value in sensor_size):
                raise ValueError(
                    "Lens data sensor_size values must be finite positive numbers."
                )

            self.r_sensor = math.hypot(*sensor_size) / 2.0
            self.to(self.device)
            try:
                self.set_sensor(sensor_size=sensor_size, sensor_res=sensor_res)
            except AssertionError as exc:
                raise ValueError(
                    "Lens data sensor_size and sensor_res must have matching aspect ratios."
                ) from exc
            return

        try:
            r_sensor = float(r_sensor)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Lens data r_sensor must be a finite positive number."
            ) from exc
        if not math.isfinite(r_sensor) or r_sensor <= 0:
            raise ValueError("Lens data r_sensor must be a finite positive number.")

        self.r_sensor = r_sensor
        self.to(self.device)
        self.set_sensor_res(sensor_res=sensor_res)

    def read_lens_zmx(self, filename="./test.zmx"):
        """Load the lens from a Zemax .zmx sequential lens file.

        Parses STANDARD, EVENASPH, XASPHERE, even XOSPHERE, QED_TYPE
        (Qcon through r^18), PARAXIAL in air, and flat BINARY_2 through r^12.
        Use `extended_formats=True` on the lens to convert centimetres, inches
        and metres to mm. Also reads square SQAP apertures, glasses,
        field definitions (YFLN, in degrees), and entrance pupil settings
        (ENPD/FLOA; any other aperture type, e.g. FNUM, floats the pupil on
        the stop). Populates `self.surfaces`, `self.d_sensor` [mm],
        `self.r_sensor` [mm], `self.enpd`, `self.float_enpd`, and
        `self.rfov_eff` [rad]. A missing or zero surface DIAM uses a 1 mm
        semi-diameter unless an explicit square aperture determines the size.

        Args:
            filename (str, optional): Path to the .zmx file. Both UTF-8 and
                UTF-16 encodings are accepted. Defaults to './test.zmx'.

        Returns:
            self (GeoLens): The updated lens (for chaining).

        Raises:
            ValueError: If XASPHERE records are incomplete or invalid, or a
                physical coefficient loses precision in the requested dtype.
            NotImplementedError: If the surface type or coefficient record
                cannot be represented.
        """
        self._load_prescription(filename, type(self)._parse_lens_zmx)
        return self

    def _parse_lens_zmx(self, filename):
        """Read the Zemax surface and field records into an empty lens."""
        try:
            with open(filename, "r", encoding="utf-8-sig") as file:
                lines = file.readlines()
        except UnicodeDecodeError:
            with open(filename, "r", encoding="utf-16") as file:
                lines = file.readlines()

        # Zemax UNIT is global. Convert lengths once, before surface construction.
        unit_mm = None
        for line in lines:
            parts = line.split()
            if parts and parts[0].upper() == "UNIT":
                declared = parts[1].upper() if len(parts) >= 2 else "<missing>"
                scale = ZEMAX_MM.get(declared)
                if not self.extended_formats and declared != "MM":
                    raise ValueError(
                        f"Unsupported Zemax length unit {declared!r}; only MM is supported."
                    )
                if scale is None:
                    raise ValueError(f"Unsupported Zemax length unit {declared!r}.")
                if unit_mm is not None and unit_mm != scale:
                    raise ValueError("Conflicting Zemax length units.")
                unit_mm = scale
        unit_mm = unit_mm or 1.0

        if self.extended_formats:
            waves, indexed, primary, count = [], {}, 1, None
            for line in lines:
                tokens = line.split()
                if not tokens:
                    continue
                key, values = tokens[0].upper(), tokens[1:]
                if key == "SURF":
                    break
                if key == "WAVL":
                    waves = list(map(float, values))
                elif key == "WAVM" and len(values) >= 2:
                    indexed[int(values[0])] = float(values[1])
                elif key == "PWAV" and values:
                    primary = int(values[0])
                elif key == "FTYP" and len(values) >= 4:
                    count = int(values[3])
            if indexed:
                waves = [indexed[i] for i in sorted(indexed)][:count]
            self._file_spectrum(waves, primary)

        # Without ENPD (e.g. an FNUM aperture), the stop sets the pupil.
        self.enpd = None
        self.float_enpd = True

        # Iterate through the lines and extract SURF dict
        surfs_dict = {}
        current_surf = None
        for line in lines:
            # Strip leading/trailing whitespace for consistent parsing
            stripped_line = line.strip()

            if stripped_line.startswith("SURF"):
                current_surf = int(stripped_line.split()[1])
                surfs_dict[current_surf] = {}

            elif current_surf is not None and stripped_line != "":
                surface = surfs_dict[current_surf]
                key, *fields = stripped_line.split(maxsplit=1)
                if key in {"PARM", "XDAT"}:
                    try:
                        number, raw = fields[0].split()[:2]
                        slot = int(number)
                        value = float(raw)
                        if not math.isfinite(value) or (
                            value == 0 and Decimal(raw) != 0
                        ):
                            raise ValueError
                    except (IndexError, ValueError, InvalidOperation) as exc:
                        raise ValueError(
                            f"Invalid {key} record on Zemax {surface.get('TYPE', '')} "
                            f"surface {current_surf}: {stripped_line}"
                        ) from exc
                    if key == "XDAT":
                        records = surface.setdefault("XDAT", {})
                        if (
                            not 1 <= slot <= Aspheric.MAX_XASPHERE_TERMS + 2
                            or slot in records
                        ):
                            raise ValueError(
                                f"Invalid or repeated XDAT {slot} on Zemax surface {current_surf}."
                            )
                        records[slot] = Decimal(raw)
                        # Qcon coefficients must be literals. Only the standard
                        # unmodified XDAT suffix can accompany a value.
                        flags = fields[0].split()[2:]
                        if flags and (
                            len(flags) not in (5, 6)
                            or flags[5:] not in ([], ['""'])
                            or [float(x) for x in flags[:5]]
                            != [0.0, 0.0, 1.0, 0.0, 0.0]
                        ):
                            surface["_modified_xdat"] = True
                    else:
                        surface[f"PARM{slot}"] = value
                elif key in ("PPAR", "PZUP"):
                    surface[key] = True
                elif fields:
                    if (
                        key.upper() == "GLAS"
                        and fields[0].split()[0].upper() == "MIRROR"
                    ):
                        raise NotImplementedError("Unsupported Zemax MIRROR surface.")
                    surface[key] = fields[0]
                elif key == "STOP":
                    surface["STOP"] = True

            elif stripped_line.startswith("FLOA") or stripped_line.startswith("ENPD"):
                if stripped_line.startswith("FLOA"):
                    self.float_enpd = True
                    self.enpd = None
                else:
                    self.float_enpd = False
                    self.enpd = float(stripped_line.split()[1]) * unit_mm

            elif stripped_line.startswith("YFLN"):
                # Parse field of view from YFLN line (field coordinates in degrees)
                # YFLN format: YFLN 0.0 <0.707*rfov_deg> <0.99*rfov_deg>
                parts = stripped_line.split()
                if len(parts) > 1:
                    field_values = [abs(float(x)) for x in parts[1:] if float(x) != 0.0]
                    if field_values:
                        # The largest field value is typically 0.99 * rfov_deg
                        max_field_deg = max(field_values) / 0.99
                        self.rfov_eff = (
                            max_field_deg * math.pi / 180.0
                        )  # Convert to radians

        distance = (
            float(surfs_dict.get(0, {}).get("DISZ", "INFINITY").split()[0]) * unit_mm
        )
        if 0 < distance < 1e9:
            self.obj_depth = -distance

        self.float_foclen = False
        self.float_rfov = False
        # Set default rfov_eff if not parsed from file
        if not hasattr(self, "rfov_eff"):
            self.rfov_eff = None

        lens_surface_types = {
            surf_dict.get("TYPE")
            for surf_idx, surf_dict in surfs_dict.items()
            if 0 < surf_idx < current_surf
        }
        unsupported_surface_types = sorted(
            "<missing>" if surface_type is None else surface_type
            for surface_type in lens_surface_types
            if surface_type
            not in {
                "STANDARD",
                "EVENASPH",
                "XASPHERE",
                "XOSPHERE",
                "QED_TYPE",
                "PARAXIAL",
                "BINARY_2",
            }
        )
        if unsupported_surface_types:
            raise NotImplementedError(
                "Unsupported Zemax surface types: "
                + ", ".join(unsupported_surface_types)
            )

        # Reject coefficient records that the selected surface model cannot
        # represent instead of silently discarding prescription semantics.
        for surf_idx, surf_dict in surfs_dict.items():
            if not (0 < surf_idx < current_surf):
                continue
            surface_type = surf_dict.get("TYPE")
            for key, value in surf_dict.items():
                if not key.startswith("PARM"):
                    continue
                slot = int(key.removeprefix("PARM"))
                supported = (
                    (surface_type == "EVENASPH" and 1 <= slot <= 8)
                    or (
                        surface_type == "PARAXIAL"
                        and (slot == 1 or (slot == 2 and value == 1))
                    )
                    or (surface_type == "BINARY_2" and slot == 0)
                )
                if value != 0 and not supported:
                    raise NotImplementedError(
                        f"Zemax {surface_type} surface {surf_idx} uses unsupported "
                        f"coefficient {key}={value}."
                    )

        # Read the extracted data from each SURF
        self.surfaces = []
        mat1_name = "air"
        for surf_idx, surf_dict in surfs_dict.items():
            if surf_idx > 0 and surf_idx < current_surf:
                # Lens surface parameters
                if "GLAS" in surf_dict:
                    mat2_name = self._resolve_zmx_glass(surf_dict["GLAS"])
                else:
                    mat2_name = "air"

                # A zero DIAM is automatic, like an omitted semi-diameter.
                surf_r = float(surf_dict.get("DIAM", "0").split()[0]) * unit_mm or 1.0
                is_square = "SQAP" in surf_dict
                if is_square:
                    x_half, y_half = map(float, surf_dict["SQAP"].split()[:2])
                    surf_r = _square_radius(x_half, y_half) * unit_mm
                surf_c = float(surf_dict.get("CURV", "0").split()[0]) / unit_mm
                surf_d_next = float(surf_dict.get("DISZ", "0").split()[0]) * unit_mm
                surf_conic = float(surf_dict.get("CONI", 0.0))

                # Create surface object
                d_next_tensor = torch.as_tensor(surf_d_next, dtype=self.dtype)
                is_stop = bool(surf_dict.get("STOP", False))
                kind = surf_dict["TYPE"]
                if kind in ("PARAXIAL", "BINARY_2") and (surf_c or surf_conic):
                    raise NotImplementedError(
                        f"Zemax {kind} requires a flat substrate."
                    )
                if kind == "PARAXIAL":
                    if mat1_name != "air" or mat2_name != "air":
                        raise NotImplementedError(
                            "Zemax PARAXIAL requires air on both sides."
                        )
                    focal = surf_dict.get("PARM1", 0.0) * unit_mm
                    s = ThinLens(
                        r=surf_r, d_next=d_next_tensor, f=focal, is_square=is_square
                    )
                    if not math.isfinite(s.f.item()) or s.f.item() == 0:
                        raise ValueError(
                            "Zemax PARAXIAL requires a finite nonzero focal length."
                        )
                elif kind == "BINARY_2":
                    s = zemax_binary2(
                        surf_dict, unit_mm, surf_r, d_next_tensor, mat2_name, is_square
                    )
                elif kind == "STANDARD":
                    if surf_conic != 0.0:
                        # Zemax permits a conic constant on STANDARD surfaces.
                        # Preserve it with the equivalent zero-polynomial asphere.
                        s = Aspheric(
                            c=surf_c,
                            r=surf_r,
                            d_next=d_next_tensor,
                            ai=[],
                            k=surf_conic,
                            mat2=mat2_name,
                            is_square=is_square,
                        )
                    elif surf_c == 0.0 and mat2_name == mat1_name == "air":
                        s = (
                            Aperture(
                                r=surf_r, d_next=d_next_tensor, is_square=is_square
                            )
                            if is_stop
                            else Plane(
                                r=surf_r,
                                d_next=d_next_tensor,
                                mat2="air",
                                is_square=is_square,
                            )
                        )
                    else:
                        s = Spheric(
                            c=surf_c,
                            r=surf_r,
                            d_next=d_next_tensor,
                            mat2=mat2_name,
                            is_square=is_square,
                        )

                else:
                    if kind == "EVENASPH":
                        terms = [
                            scale_radial(
                                surf_dict.get(f"PARM{slot}", 0.0), 2 * slot, unit_mm
                            )
                            for slot in range(1, 9)
                        ]
                    else:
                        terms = normalized_terms(surf_dict, unit_mm, surf_idx)
                    _check_asphere_precision(terms, self.dtype, radius=surf_r)
                    s = Aspheric(
                        c=surf_c,
                        r=surf_r,
                        d_next=d_next_tensor,
                        k=surf_conic,
                        ai=terms[1:],
                        ai2=terms[0] if terms else None,
                        mat2=mat2_name,
                        is_square=is_square,
                    )

                s.is_aperture = is_stop
                self.surfaces.append(s)
                mat1_name = mat2_name

            elif surf_idx == current_surf:
                # A plain image can sit in glass. A terminal glass interface
                # with thickness or a curved exit face is still a lens surface.
                terminal_glass = surf_dict.get("GLAS", "AIR").split()[0].lower()
                thickness = float(surf_dict.get("DISZ", "0").split()[0])
                curvature = float(surf_dict.get("CURV", "0").split()[0])
                if (mat1_name != "air" and curvature != 0) or (
                    thickness != 0 and (mat1_name != "air" or terminal_glass != "air")
                ):
                    raise ValueError("Zemax prescription is missing its image surface.")
                self.r_sensor = float(surf_dict["DIAM"].split()[0]) * unit_mm

            else:
                pass

    def write_lens_zmx(self, filename="./test.zmx"):
        """Write the lens to a Zemax .zmx sequential lens file.

        Exports surfaces (STANDARD, EVENASPH, XASPHERE, PARAXIAL or
        BINARY_2) in mm. Qcon and even XOSPHERE use the equivalent radial
        polynomial. Also writes materials, field definitions
        (YFLN at 0, 0.707, and 0.99 of the effective half-FoV, in degrees),
        RGB wavelengths, and entrance-pupil settings in Zemax OpticStudio
        format. An extra image (sensor) surface is appended.

        Args:
            filename (str, optional): Output file path. Defaults to './test.zmx'.

        Raises:
            NotImplementedError: If a surface is tilted, decentered or has no
                Zemax form.
            ValueError: If an asphere contains a nonfinite coefficient,
                exceeds 240 XASPHERE terms, or an explicit design band
                excludes the primary wavelength.
        """
        lens_zmx_str = ""
        if self.float_enpd:
            enpd_str = "FLOA"
        else:
            enpd_str = f"ENPD {self.enpd}"
        # Catalogs Zemax must load to resolve the named glasses (MISC always).
        gcat = {s.mat2.zmx_catalog() for s in self.surfaces} - {None} | {"MISC"}
        # Head string. Top-level directives are written at column 0 (not
        # indented to the surrounding Python block) so the emitted Zemax header
        # has no leading whitespace; the SURF 0 sub-keywords are indented to
        # match the per-surface blocks emitted by ``zmx_str``.
        waves, reference = self._export_spectrum(reverse=True)
        wave_list = " ".join(f"{w:.12g}" for w in waves)
        distance = -self.obj_depth if self.obj_depth != DEPTH else "INFINITY"
        head_str = f"""VERS 190513 80 123457 L123457
MODE SEQ
NAME
PFIL 0 0 0
LANG 0
UNIT MM X W X CM MR CPMM
{enpd_str}
ENVD 2.0E+1 1 0
GFAC 0 0
GCAT {" ".join(sorted(gcat))}
XFLN 0. 0. 0.
YFLN 0.0 {0.707 * math.degrees(self.rfov_eff)} {0.99 * math.degrees(self.rfov_eff)}
WAVL {wave_list}
RAIM 0 0 1 1 0 0 0 0 0
PUSH 0 0 0 0 0 0
SDMA 0 1 0
FTYP 0 0 3 {len(waves)} 0 0 0
ROPD 2
PICB 1
PWAV {reference}
POLS 1 0 1 0 0 1 0
GLRS 1 0
GSTD 0 100.000 100.000 100.000 100.000 100.000 100.000 0 1 1 0 0 1 1 1 1 1 1
NSCD 100 500 0 1.0E-3 5 1.0E-6 0 0 0 0 0 0 1000000 0 2
COFN QF "COATING.DAT" "SCATTER_PROFILE.DAT" "ABG_DATA.DAT" "PROFILE.GRD"
COFN COATING.DAT SCATTER_PROFILE.DAT ABG_DATA.DAT PROFILE.GRD
SURF 0
    TYPE STANDARD
    CURV 0.0
    DISZ {distance}
"""
        lens_zmx_str += head_str

        # Surface string
        for i, s in enumerate(self.surfaces):
            if isinstance(s, ThinLens):
                if i and self.surfaces[i - 1].mat2.name != "air":
                    raise NotImplementedError(
                        "Zemax PARAXIAL requires air on both sides."
                    )
                focal = s.f.item()
                if not math.isfinite(focal) or focal == 0:
                    raise ValueError(
                        "Zemax PARAXIAL requires a finite nonzero focal length."
                    )
                surf_str = (
                    f"SURF {i + 1}\n    TYPE PARAXIAL\n    CURV 0\n"
                    f"    PARM 1 {focal}\n    PARM 2 1\n    DISZ {s.d_next.item()}\n"
                    f"{s._zmx_aperture(i + 1)}\n"
                )
            else:
                surf_str = s.zmx_str(surf_idx=i + 1, d_next=s.d_next)
            if getattr(s, "is_aperture", False) and not isinstance(s, Aperture):
                lines = surf_str.splitlines(keepends=True)
                insert_at = min(2, len(lines))
                lines.insert(insert_at, "    STOP\n")
                surf_str = "".join(lines)
            lens_zmx_str += surf_str

        # Sensor (image) surface, formatted like the per-surface zmx_str blocks:
        # the SURF line at column 0 with its sub-keywords indented.
        sensor_str = f"""SURF {i + 2}
    TYPE STANDARD
    CURV 0.
    DISZ 0.0
    DIAM {self.r_sensor}
"""
        lens_zmx_str += sensor_str

        # Write lens zmx string into file
        with open(filename, "w") as f:
            f.writelines(lens_zmx_str)
        print(f"Lens written to {filename}")

    # ====================================================================================
    # CODE V Format (.seq)
    # ====================================================================================
    def read_lens_seq(self, filename="./test.seq"):
        """Load the lens from a Code V .seq sequential file.

        Use `extended_formats=True` on the lens to allow RDM N curvature
        mode, convert inch or centimetre prescriptions and retain explicit
        CIR baffles even when the medium does not change. Rotational
        DIF DOE records on flat substrates are supported through r^12 in mm.
        Parses spherical, conic (CON, or any surface with K) and aspheric
        surfaces (ASP, or any surface with an A-J coefficient; conic K and
        the 4th- to 20th-order coefficients A-H, J, mapped to `Aspheric`'s
        `ai = [a4, ..., a20]`), entrance pupil diameter (EPD), field angles
        (YAN, in degrees), aperture stop (STO, on an air gap or a refractive
        surface), and the image surface (SI). A surface's RDY, CUY, THI or
        GLA line overrides its S-line radius, thickness or glass, and a THI
        under SO sets the object distance. Commands are
        case-insensitive and read by their first three letters (TITLE is TIT,
        STOP is STO), any whitespace separates their words, and lines ending
        in `&` continue on the next non-comment line. Outside quoted text, `;` separates
        commands and `!` starts a comment. A surface using a private glass
        (PRV ... END) is rejected even if a bundled glass shares its name.
        `CIR CLR r` is read as `CIR r`, and `CIR EDG r`
        (the mechanical edge) is skipped. Equal REX and REY half-widths set a
        square clear aperture. A surface without a clear aperture takes half
        the EPD, wherever the file gives it. A file without EPD (e.g. one that
        gives FNO) floats the pupil on the stop. Populates `self.surfaces`,
        `self.d_sensor` [mm], `self.r_sensor` [mm], `self.enpd`,
        `self.float_enpd`, and, from an off-axis YAN, `self.rfov_eff` [rad].
        `self.r_sensor` is the CIR under SI. Without one it is the image
        height of the last field command: the largest YIM, or $f \\tan\\theta$
        for the largest YAN $\\theta$ and the paraxial focal length $f$, so
        the effective FoV is that YAN. With neither, or a YAN of 90 deg or
        more, it defaults to 18 mm.
        Progress is printed to stdout.

        Args:
            filename (str, optional): Path to the .seq file. Both UTF-8 and
                Latin-1 encodings are accepted. Defaults to './test.seq'.

        Returns:
            self (GeoLens): The updated lens (for chaining).

        Raises:
            ValueError: If a private glass catalog (PRV) is not closed by END,
                the file has no image surface (SI), a surface has
                no CIR semi-aperture and the file no EPD to default it to, an
                aspheric command is not A-H, J letters each followed by a
                number, or the length unit is unsupported or inconsistent.
            NotImplementedError: If a glass is private or missing from the catalogs,
                the file uses curvature mode without `extended_formats`, STO carries a
                qualifier (`STO S3`) or does not follow a lens surface's S
                line, RDY, CUY, THI or GLA carries a qualifier (`THI S3 5`)
                or does not follow an SO or S line, a CIR under a surface
                carries a qualifier other than CLR or EDG (`CIR OBS 1`,
                `CIR HOL 1`, `CIR S3 6`), SI carries ASP or an
                A-J coefficient, or the file anywhere holds a shape or
                position no DeepLens surface here holds: a mirror (REFL
                glass, or a REFL or TIR mode in RMD or after the S-line
                glass), SPS, XTO, YTO, RDX, CUX,
                unsupported diffraction geometry, or a nonzero XDE, YDE, ZDE, ADE, BDE or CDE.
        """
        self._load_prescription(filename, type(self)._parse_lens_seq)
        return self

    def _parse_lens_seq(self, filename):
        """Read the CODE V surface and field records into an empty lens."""
        print(f"\n{'=' * 60}")
        print(f"Start reading CODE V file: {filename}")
        print(f"{'=' * 60}\n")

        # Read .seq file
        try:
            with open(filename, "r", encoding="utf-8-sig") as file:
                lines = file.readlines()
            print(f"File read successfully (UTF-8)")
        except UnicodeDecodeError:
            with open(filename, "r", encoding="latin-1") as file:
                lines = file.readlines()
            print(f"File read successfully (Latin-1)")
        print(f"Total lines: {len(lines)}\n")

        # ============ Step 1: Parse file structure ============
        surfaces = []
        current_surface = {}
        surface_index = 0
        asph_keys = ("A", "B", "C", "D", "E", "F", "G", "H", "J")
        # The last field command and its largest value: ("YAN", deg) or
        # ("YIM", mm), or None when it has no off-axis field.
        field = None
        # Without EPD (e.g. an FNO aperture), the stop sets the pupil.
        self.enpd = None
        self.float_enpd = True

        print("Beginning to parse surface data...\n")

        unit_mm = 1.0
        declared_unit = None
        file_waves, primary_index = [], 1
        curvature_mode = False
        private_glasses = set()
        private_catalog_line = None  # the line of a PRV block not yet closed
        for line_num, line in _seq_commands(lines):
            words = line.split()
            if not words:
                continue
            command, values = words[0][:3], words[1:]
            # Match PRV and END as whole words so ENDURA remains a glass name.
            # PWL lists the catalog wavelengths, not a glass.
            if private_catalog_line is not None or words[0] == "PRV":
                if words[0] == "END":
                    private_catalog_line = None
                elif private_catalog_line is None:
                    private_catalog_line = line_num
                elif words[0] != "PWL":
                    private_glasses.add(words[0].strip("'\""))
                continue
            if self.extended_formats and command == "WL":
                file_waves = [float(w) / 1000 for w in values]
                continue
            if self.extended_formats and command == "REF" and values:
                primary_index = int(values[0])
                continue
            if command in ("DIM", "DDM"):
                unit = values[0] if len(values) == 1 else "<invalid>"
                scale = CODEV_MM.get(unit)
                if scale is None or (not self.extended_formats and scale != 1.0):
                    raise ValueError(
                        f"Unsupported Code V length unit {command} {unit} on line {line_num}."
                    )
                if declared_unit is not None and scale != declared_unit:
                    raise ValueError("Conflicting Code V length units.")
                if scale != unit_mm and (
                    surfaces
                    or current_surface
                    or self.enpd is not None
                    or (field and field[0] == "YIM")
                ):
                    raise ValueError(
                        "Declare non-mm Code V units before prescription lengths."
                    )
                declared_unit = unit_mm = scale
                continue
            if command == "RDM":
                if values not in ([], ["Y"], ["YES"], ["N"], ["NO"]):
                    raise ValueError(f"Invalid Code V radius mode {line!r}.")
                curvature_mode = values in (["N"], ["NO"])
                if curvature_mode and not self.extended_formats:
                    raise NotImplementedError(
                        f"Code V curvature mode ({line}, line {line_num}) requires extended_formats=True."
                    )
                continue
            # Every command not handled below (TITLE, WL, REF, XAN, ...) is
            # ignored.
            # Read entrance pupil diameter
            if command == "EPD":
                self.enpd = float(values[0]) * unit_mm
                self.float_enpd = False
                print(
                    f"[Line {line_num}] EPD={self.enpd} -> default radius={self.enpd / 2.0}"
                )
                continue
            # Read field of view angle
            if command == "YAN":
                angles = [abs(float(x)) for x in values if float(x) != 0.0]
                field = ("YAN", max(angles)) if angles else None
                if angles:
                    # Only rfov_eff [rad]: calc_fov later sets every FoV, and
                    # self.hfov there is the full horizontal FoV in radians.
                    self.rfov_eff = math.radians(max(angles))
                    print(f"[Line {line_num}] Max field of view={max(angles)} deg")
                continue
            # Read image height field
            if command == "YIM":
                heights = [abs(float(x)) * unit_mm for x in values if float(x) != 0.0]
                field = ("YIM", max(heights)) if heights else None
                continue
            # Object surface
            if command == "SO":
                thickness = float(values[1]) * unit_mm if len(values) > 1 else 1e10

                current_surface = {
                    "type": "OBJECT",
                    "thickness": thickness,
                    "index": surface_index,
                }
                surfaces.append(current_surface)
                print(f"[Line {line_num}] Object surface: T={thickness}")
                surface_index += 1
                current_surface = {}
                continue
            # Standard surface
            if command == "S":
                # Save the previous surface
                if current_surface:
                    surfaces.append(current_surface)
                    surface_index += 1

                shape = float(values[0]) if values else 0.0
                thickness = float(values[1]) * unit_mm if len(values) > 1 else 0.0
                material = values[2] if len(values) > 2 else "AIR"
                # A refract mode after the glass, as in RMD, can make a mirror.
                if any(v in ("REFL", "TIR") for v in values[3:]):
                    raise NotImplementedError(
                        f"Code V command {line!r} (line {line_num}) is not supported."
                    )

                curvature = (
                    (shape if curvature_mode else 1.0 / shape) / unit_mm
                    if shape
                    else 0.0
                )
                current_surface = {
                    "type": "STANDARD",
                    "curvature": curvature,
                    "thickness": thickness,
                    "material": material,
                    "index": surface_index,
                    "diameter": None,  # CIR, else EPD / 2 once the file is read
                    "conic": 0.0,
                    "asph_coeffs": {},
                    "is_stop": False,
                }

                print(
                    f"[Line {line_num}] Surface{surface_index}: C={curvature:.6f}, T={thickness}, Mat={material}"
                )
                continue
            # Image surface - do not append yet, wait for CIR
            if command == "SI":
                if current_surface:
                    surfaces.append(current_surface)
                    surface_index += 1

                thickness = float(values[0]) * unit_mm if values else 0.0

                current_surface = {
                    "type": "IMAGE",
                    "thickness": thickness,
                    "diameter": None,  # Set to None first, wait for CIR line to update
                    "index": surface_index,
                }
                print(f"[Line {line_num}] Image surface")
                continue
            # A bare STO marks the lens surface whose S line it follows. With
            # a surface qualifier (STO S3), in the header, or under SI it
            # would mark the wrong surface or none, and an air-gap stop would
            # then be dropped as a dummy surface.
            if command == "STO" and (
                values or not current_surface or current_surface["type"] == "IMAGE"
            ):
                raise NotImplementedError(
                    f"Code V command {line!r} (line {line_num}) is not "
                    "supported; only a bare STO under a lens surface's S line is."
                )
            if command in ("DIF", "HOR", "HWL", "HCT", "HCO", "HCC"):
                if (
                    not current_surface
                    or current_surface["type"] == "IMAGE"
                    or unit_mm != 1.0
                ):
                    raise NotImplementedError(
                        f"Code V command {line!r} requires a lens surface in mm."
                    )
                codev_phase_command(current_surface, command, values)
                continue
            # A shape or position the surfaces below cannot hold is refused
            # rather than dropped, wherever it appears (in the header and
            # under SO too, where no lens surface is open): special surfaces
            # (SPS), toroids and anamorphic curvatures (XTO, YTO, RDX, CUX),
            # a nonzero decenter or tilt, and a
            # mirror (RMD REFL or TIR).
            decentered = False
            if command in ("XDE", "YDE", "ZDE", "ADE", "BDE", "CDE"):
                try:
                    decentered = any(float(v) != 0.0 for v in values)
                except ValueError:  # a qualifier, e.g. a surface range
                    decentered = True
            mirror = command == "RMD" and any(v in ("REFL", "TIR") for v in values)
            if decentered or mirror or command in ("SPS", "XTO", "YTO", "RDX", "CUX"):
                raise NotImplementedError(
                    f"Code V command {line!r} (line {line_num}) is not supported."
                )
            # Y radius, Y curvature, thickness and glass given after the S
            # line. Under SO, THI is the object distance, as in ray-optics;
            # the object's radius and glass are ignored, as SO's own are.
            if command in ("RDY", "CUY", "THI", "GLA"):
                try:
                    (value,) = values
                    if command != "GLA":
                        value = float(value)
                        if command == "THI":
                            value *= unit_mm
                        elif command == "CUY":
                            value /= unit_mm
                        elif command == "RDY":
                            value *= unit_mm
                except ValueError as exc:
                    raise NotImplementedError(
                        f"Code V command {line!r} (line {line_num}) is not "
                        "supported; only a single value is."
                    ) from exc
                if not current_surface:
                    if not surfaces or surfaces[-1]["type"] != "OBJECT":
                        raise NotImplementedError(
                            f"Code V command {line!r} (line {line_num}) is not "
                            "supported; it must follow an SO or S line."
                        )
                    if command == "THI":
                        surfaces[-1]["thickness"] = value
                elif command == "THI":
                    current_surface["thickness"] = value
                elif command == "GLA":
                    current_surface["material"] = value
                else:
                    if command == "RDY":
                        value = 1.0 / value if value else 0.0
                    current_surface["curvature"] = value
                continue
            # Handle surface attributes (CIR, STO, ASP, K, A~J, etc.)
            if current_surface:
                # The image surface is flat; an aspheric one is refused
                # rather than turned into a lens surface.
                if current_surface["type"] == "IMAGE" and (
                    command == "ASP" or command in asph_keys
                ):
                    raise NotImplementedError(
                        f"Code V command {line!r} (line {line_num}) is not "
                        "supported; the image surface (SI) cannot be aspheric."
                    )

                # CIR [CLR | EDG | OBS | HOL] r. CLR is the clear aperture, as
                # a bare CIR is. EDG is the lens's mechanical edge, which
                # clips no rays, so it is skipped (ray-optics keeps it apart
                # from the clear aperture). An obscuration or hole (OBS, HOL),
                # or a surface or zoom qualifier, has no DeepLens equivalent.
                if command in ("CIR", "REX", "REY"):
                    qualifier = values[:-1]
                    if qualifier == ["EDG"]:
                        continue
                    try:
                        radius = float(values[-1]) * unit_mm
                    except (IndexError, ValueError):
                        radius = None
                    if radius is None or qualifier not in ([], ["CLR"]):
                        raise NotImplementedError(
                            f"Code V command {line!r} (line {line_num}) is not "
                            "supported; expected an unqualified, CLR or EDG aperture."
                        )
                    if command == "CIR":
                        current_surface["diameter"] = radius
                    elif current_surface["type"] == "IMAGE":
                        raise NotImplementedError(
                            "Rectangular image apertures are unsupported."
                        )
                    else:
                        current_surface[command] = radius

                elif command == "STO":
                    current_surface["is_stop"] = True
                    print(f"[Line {line_num}]   → Aperture stop flag")

                elif command == "ASP":
                    current_surface["type"] = "ASPHERIC"
                    print(f"[Line {line_num}]   → Aspheric surface")

                elif command == "K":
                    current_surface["conic"] = float(values[0])
                    print(f"[Line {line_num}]   → K={current_surface['conic']}")

                # The coefficients A-H, J (Code V has no I), one or more
                # "letter value" pairs per command. A coefficient makes the
                # surface aspheric even without ASP.
                elif command in asph_keys:
                    current_surface["type"] = "ASPHERIC"
                    for i in range(0, len(words), 2):
                        pair = words[i : i + 2]
                        if pair[0] not in asph_keys or len(pair) < 2:
                            raise ValueError(
                                f"Code V command {line!r} (line {line_num}) is "
                                "not A-H, J letters each followed by a value."
                            )
                        key, raw = pair
                        try:
                            value = float(raw)
                            if not math.isfinite(value) or (
                                value == 0 and Decimal(raw) != 0
                            ):
                                raise ValueError
                        except ValueError as exc:
                            raise ValueError(
                                f"Code V aspheric coefficient {key} {raw!r} "
                                f"(line {line_num}) is not a number."
                            ) from exc
                        power = 4 + 2 * asph_keys.index(key)
                        current_surface["asph_coeffs"][key] = scale_radial(
                            value, power, unit_mm
                        )
                        print(f"[Line {line_num}]   → {key}={value}")

        self._file_spectrum(file_waves, primary_index)
        # Save the last surface
        if current_surface:
            surfaces.append(current_surface)

        # Without END the block swallowed every command after PRV, so the
        # missing SI or EPD that would be reported next is not the cause.
        if private_catalog_line is not None:
            raise ValueError(
                f"Code V private glass catalog (PRV, line {private_catalog_line}) "
                "is not closed by END."
            )
        if not any(surface["type"] == "IMAGE" for surface in surfaces):
            raise ValueError("Code V lens file is missing its image surface (SI).")

        print(f"\nParsing complete, total {len(surfaces)} surfaces\n")

        # ============ Step 2: Create surface objects ============
        print(f"{'=' * 60}")
        print("Start creating surface objects:")
        print(f"{'=' * 60}\n")

        self.surfaces = []
        d = 0.0  # Cumulative distance from the first optical surface to the current surface
        previous_material = "air"
        pending_gap = 0.0
        finite_object = False
        image_r = None

        for surf in surfaces:
            surf_idx = surf["index"]
            surf_type = surf["type"]

            print(f"{'=' * 50}")
            print(f"Processing surface{surf_idx} ({surf_type}), current d={d:.4f}")

            # Handle object surface
            if surf_type == "OBJECT":
                obj_thickness = surf["thickness"]
                if obj_thickness < 1e9:  # Finite object distance
                    finite_object = True
                    self.obj_depth = -float(obj_thickness)
                    print(
                        f"   Object surface thickness={obj_thickness} → obj_depth={self.obj_depth:.4f}"
                    )
                else:
                    print("   Object surface at infinity")
                previous_material = "air"
                continue

            # Handle image surface
            if surf_type == "IMAGE":
                image_r = surf.get("diameter")  # the CIR under SI, if any
                print(f"   Image plane position: d_sensor={d:.4f}")
                break

            # Get surface parameters
            current_material = surf.get("material", "AIR")
            if current_material and current_material.strip("'\"") in private_glasses:
                raise NotImplementedError(
                    f"Code V surface {surf_idx} uses unsupported private glass "
                    f"{current_material} (PRV)."
                )
            if current_material in ["AIR", "0.0", "", None]:
                current_material = "air"
            else:
                current_material = current_material.lower()
            if current_material == "refl":
                raise NotImplementedError(
                    f"Code V surface {surf_idx} is a mirror (REFL), which is "
                    "not supported."
                )

            c = surf.get("curvature", 0.0)
            r = surf.get("diameter")
            is_square = "REX" in surf or "REY" in surf
            if is_square:
                if r is not None:
                    raise NotImplementedError(
                        "Cannot combine circular and square apertures."
                    )
                r = _square_radius(surf.get("REX"), surf.get("REY"))
            elif r is None and self.enpd is not None:
                r = self.enpd / 2.0
            thickness = surf.get("thickness", 0.0)
            d_next = torch.as_tensor(thickness, dtype=self.dtype)
            is_stop = surf.get("is_stop", False)
            if r is None:
                raise ValueError(
                    f"Code V surface {surf_idx} has no CIR semi-aperture, and the "
                    "file has no EPD to default it to."
                )

            print(f"   C={c:.6f}, R_aperture={r:.4f}, T={d_next:.4f}")
            print(f"   Material: {previous_material} → {current_material}")
            print(f"   is_stop={is_stop}")

            # Create surface object. A surface that cannot be built (e.g. an
            # unknown glass) raises, rather than leaving a lens without it.
            created = None
            if "doe" in surf:
                created = codev_binary2(
                    surf, r, d_next, current_material, is_square, self.primary_wvln
                )
            elif is_stop and current_material == "air" and previous_material == "air":
                created = Aperture(r=r, d_next=d_next, is_square=is_square)
                print(f"   Created pure aperture: Aperture(r={r:.4f}, d={d:.4f})")

            # An explicit aperture can clip rays even without a medium change.
            elif (
                current_material != previous_material
                or is_square
                or (self.extended_formats and surf["diameter"] is not None)
            ):
                k = surf.get("conic", 0.0)
                if (
                    current_material == previous_material
                    and not c
                    and not k
                    and surf_type == "STANDARD"
                ):
                    created = Plane(
                        r=r, d_next=d_next, mat2=current_material, is_square=is_square
                    )
                elif surf_type == "STANDARD" and k == 0.0:
                    created = Spheric(
                        c=c,
                        r=r,
                        d_next=d_next,
                        mat2=current_material,
                        is_square=is_square,
                    )
                    status = " (stop surface)" if is_stop else ""
                    print(
                        f"   Created spherical surface{status}: Spheric(c={c:.6f}, r={r:.4f}, d={d:.4f}, mat2='{current_material}')"
                    )

                else:
                    # An ASP surface, or a conic (CON) one: K without ASP.
                    asph_coeffs = surf.get("asph_coeffs", {})

                    # Code V's A-H, J are the ρ⁴ to ρ²⁰ terms, the same
                    # orders as Aspheric's ai = [a4, a6, ..., a20].
                    ai = []
                    if surf_type == "ASPHERIC":
                        ai = [asph_coeffs.get(key, 0.0) for key in asph_keys]
                        _check_asphere_precision(
                            ai, self.dtype, first_order=4, radius=r
                        )

                    created = Aspheric(
                        c=c,
                        r=r,
                        d_next=d_next,
                        ai=ai,
                        k=k,
                        mat2=current_material,
                        is_square=is_square,
                    )
                    status = " (stop surface)" if is_stop else ""
                    print(
                        f"   Created aspheric surface{status}: Aspheric(c={c:.6f}, r={r:.4f}, d={d:.4f}, k={k}, mat2='{current_material}')"
                    )
                    if any(ai):
                        print(
                            f"      Aspheric coefficients: A={ai[0]:.2e}, B={ai[1]:.2e}, C={ai[2]:.2e}, D={ai[3]:.2e}"
                        )

            else:
                print(f"   Skipped (same material on both sides and no stop flag)")

            if created is not None:
                if pending_gap != 0.0 and self.surfaces:
                    self.surfaces[-1].d_next += pending_gap
                elif pending_gap != 0.0 and finite_object:
                    # Air ahead of the first surface is object distance.
                    self.obj_depth -= pending_gap
                pending_gap = 0.0
                created.is_aperture = is_stop
                self.surfaces.append(created)
            else:
                pending_gap += thickness

            # Key: accumulate distance at the end of the loop
            d += thickness
            print(f"   After accumulation: d={d:.4f}")
            previous_material = current_material

        if pending_gap != 0.0 and self.surfaces:
            self.surfaces[-1].d_next += pending_gap

        # A Code V export usually has a bare SI line, with no CIR (so do all
        # of ray-optics' sample exports). The sensor radius is then the image
        # height of the file's largest field: a YIM directly, or a YAN through
        # the paraxial focal length, which makes the effective FoV calc_fov
        # derives (atan(r_sensor / f)) that YAN.
        if image_r is not None:
            self.r_sensor = image_r
        elif field is not None and field[0] == "YIM":
            self.r_sensor = field[1]
        elif field is not None and field[1] < 90.0:
            self.to(self.device)
            foclen = abs(self.calc_foclen())
            # calc_foclen caches efl, foclen and bfl. Until post_computation
            # initializes the pupil, set_sensor_res must skip calc_fov.
            del self.efl, self.foclen, self.bfl
            self.r_sensor = foclen * self.image_height_ratio(math.radians(field[1]))
        else:
            self.r_sensor = 18.0
            print(
                "   SI has no CIR and the file no off-axis YIM or YAN below 90 "
                "deg; r_sensor defaults to 18 mm."
            )

        print(f"\n{'=' * 60}")
        print(f"   Done! Created {len(self.surfaces)} objects")
        print(f"   d_sensor={self.d_sensor:.4f}")
        print(f"   r_sensor={self.r_sensor:.4f}")
        print(f"{'=' * 60}\n")

    def write_lens_seq(self, filename="./test.seq"):
        """Write the lens to a Code V .seq sequential file.

        Exports refractive surfaces (spheric, flat `Plane`, and aspheric with
        conic K and the 4th- to 20th-order coefficients A-H, J), planar
        `Binary2Phase` surfaces as rotational DIF DOE records, pure apertures as `STO` air surfaces, the `STO` flag of a refractive stop,
        materials, field angles (YAN at 0, 0.707, and 0.99 of the effective
        half-FoV, in degrees), the design band (WL in nm, REF indexes the
        primary) or the RGB triplet (reference 2), entrance pupil diameter (for a
        floating pupil, the paraxial one the stop gives), and the image
        surface in Code V format.

        Args:
            filename (str, optional): Output file path. Defaults to './test.seq'.

        Returns:
            self (GeoLens): The updated lens (for chaining).

        Raises:
            ValueError: An explicit design band excludes the primary wavelength.
            NotImplementedError: If a surface is tilted or decentered, or the
                lens has a surface type the writer
                cannot express, e.g. `QTypeFreeform`, `Cubic` or `ThinLens`,
                or an aspheric term Code V's ASP has no coefficient for (the
                legacy ρ² `a2`, or a22 and up) that adds more than 1e-6 mm of
                sag at its semi-aperture.
        """

        import datetime

        current_date = datetime.datetime.now().strftime("%d-%b-%Y")
        # Code V has no floating pupil, so export the paraxial entrance pupil
        # diameter that the stop size gives.
        enpd = 2 * float(self.entr_pupilr_parax) if self.float_enpd else self.enpd
        waves, reference = self._export_spectrum()
        wl = " ".join(f"{1000 * w:.12g}" for w in waves)
        weights = " ".join(
            "2" if i == reference else "1" for i in range(1, len(waves) + 1)
        )
        distance = -self.obj_depth if self.obj_depth != DEPTH else 1e13

        head_str = f"""RDM;LEN       "VERSION: 2023.03       LENS VERSION: 89       Creation Date:  {current_date}"
    TITLE 'Lens Design'
    EPD   {enpd}
    DIM   M
    WL    {wl}
    REF   {reference}
    WTW   {weights}
    INI   '   '
    XAN   0.0 0.0 0.0
    YAN   0.0  {0.707 * math.degrees(self.rfov_eff)} {0.99 * math.degrees(self.rfov_eff)}
    WTF   1.0 1.0 1.0
    VUY   0.0 0.0 0.0
    VLY   0.0 0.0 0.0
    DOR   1.15 1.05
    SO    0.0 {distance}
    """

        lens_seq_str = head_str

        for idx, surf in enumerate(self.surfaces):
            d_next = surf.d_next.item()

            # get_name() gives an optimised glass as its current "n/V", as the
            # JSON writer does; `name` would still be the starting glass.
            material_name = surf.mat2.get_name()
            material_str = "" if material_name == "air" else f" {material_name.upper()}"

            surf_type = surf.__class__.__name__
            if surf_type not in (
                "Aperture",
                "Spheric",
                "Aspheric",
                "Plane",
                "Binary2Phase",
            ):
                raise NotImplementedError(
                    f"Code V export does not support {surf_type} surfaces."
                )
            surf._check_export_pose(idx)
            aperture = (
                f"  REX {surf.w / 2}\n  REY {surf.h / 2}\n"
                if surf.is_square
                else f"  CIR {surf.r}\n"
            )
            if surf_type == "Aperture":
                surf_str = f"S     0.0 {d_next}\n"
                surf_str += "  CCY 0; THC 0\n"
                surf_str += "  STO\n"
                surf_str += aperture
                lens_seq_str += surf_str
                continue

            is_aspheric = surf_type == "Aspheric"
            is_stop_surface = getattr(surf, "is_aperture", False)

            if isinstance(surf, Binary2Phase):
                surf_str = f"S     0.0 {d_next}{material_str}\n" + aperture
                if is_stop_surface:
                    surf_str += "  STO\n"
                surf_str += codev_phase_text(surf, self.primary_wvln)
            elif is_aspheric:
                # Code V's ASP has A-J (a4 to a20) but no ρ² term. Refuse a
                # legacy a2 or a22+ rather than drop it, unless its sag is
                # round-off (e.g. pancake's 2e-14 a2).
                surf._check_export_orders(range(4, 22, 2), "Code V", f"surface {idx}")

                if abs(surf.c) > 1e-10:
                    radius = 1.0 / surf.c
                else:
                    radius = 0.0

                k = surf.k if hasattr(surf, "k") else 0.0

                surf_str = f"S     {radius} {d_next}{material_str}\n"
                surf_str += f"  CCY 0; THC 0\n"
                surf_str += aperture
                if is_stop_surface:
                    surf_str += f"  STO\n"
                surf_str += f"  ASP\n"
                surf_str += f"  K   {k}\n"

                # Code V's A-H, J are the ρ⁴ to ρ²⁰ terms, i.e. ai4 ... ai20.
                for key, i in zip("ABCDEFGHJ", range(surf.ai_degree)):
                    coeff = getattr(surf, f"ai{2 * (i + 2)}").item()
                    surf_str += f"  {key}   {coeff:.16e}\n"

            else:
                # A Plane has no curvature attribute.
                if surf_type == "Spheric" and abs(surf.c) > 1e-10:
                    radius = 1.0 / surf.c
                else:
                    radius = 0.0

                surf_str = f"S     {radius} {d_next}{material_str}\n"
                surf_str += f"  CCY 0; THC 0\n"

                if is_stop_surface:
                    surf_str += f"  STO\n"

                surf_str += aperture

            lens_seq_str += surf_str

        sensor_str = f"SI    0.0 0.0\n"
        sensor_str += f"  CIR {self.r_sensor}\n"
        lens_seq_str += sensor_str
        lens_seq_str += "GO \n"

        with open(filename, "w") as f:
            f.write(lens_seq_str)

        print(f"Lens written to CODE V file: {filename}")
        return self

    # ====================================================================================
    # JSON lens file I/O
    # ====================================================================================
    def read_lens_json(self, filename="./test.json"):
        """Read the lens from a DeepLens native JSON file.

        Loads the surface list, sensor geometry, entrance pupil, and lens info,
        rebuilding each surface from its `type` field via `init_from_dict`.
        Absolute surface positions and `self.d_sensor` are derived from the
        per-surface `d_next` prefix sums.
        Sets `self.r_sensor` [mm], `self.enpd`, and `self.float_enpd`, then
        configures the sensor resolution from `sensor_res` (default
        2000 x 2000).

        Args:
            filename (str, optional): Path to the JSON lens file. Defaults to './test.json'.

        Raises:
            Exception: If a surface `type` is not implemented in this loader.

        Note:
            After loading, the lens is moved to `self.device`.
        """
        self._load_prescription(filename, type(self)._parse_lens_json)

    def _parse_lens_json(self, filename):
        """Read a native JSON prescription into an empty lens."""
        self.surfaces = []
        with open(filename, "r") as f:
            data = json.load(f)
            for idx, surf_dict in enumerate(data["surfaces"]):
                surf_dict = dict(surf_dict)
                # Absolute `d`/`(d)` values are informational compatibility
                # metadata only. Runtime geometry comes solely from d_next.
                surf_dict["surf_idx"] = idx
                surf_dict["d_next"] = torch.as_tensor(
                    surf_dict["d_next"], dtype=self.dtype
                )

                if surf_dict["type"] == "Aperture":
                    s = Aperture.init_from_dict(surf_dict)

                elif surf_dict["type"] == "Aspheric":
                    _check_asphere_precision(
                        surf_dict.get("ai", []),
                        self.dtype,
                        first_order=2 if surf_dict.get("use_ai2", True) else 4,
                        radius=surf_dict.get("r"),
                    )
                    s = Aspheric.init_from_dict(surf_dict)

                elif surf_dict["type"] == "Cubic":
                    s = Cubic.init_from_dict(surf_dict)

                # elif surf_dict["type"] == "GaussianRBF":
                #     s = GaussianRBF.init_from_dict(surf_dict)

                # elif surf_dict["type"] == "NURBS":
                #     s = NURBS.init_from_dict(surf_dict)

                elif surf_dict["type"] == "Phase":
                    s = Phase.init_from_dict(surf_dict)

                elif surf_dict["type"] == "Binary2Phase":
                    s = Binary2Phase.init_from_dict(surf_dict)

                elif surf_dict["type"] == "Plane":
                    s = Plane.init_from_dict(surf_dict)

                elif surf_dict["type"] == "QTypeFreeform":
                    s = QTypeFreeform.init_from_dict(surf_dict)

                # elif surf_dict["type"] == "PolyEven":
                #     s = PolyEven.init_from_dict(surf_dict)

                elif surf_dict["type"] == "Stop":
                    s = Aperture.init_from_dict(surf_dict)

                elif surf_dict["type"] == "Spheric":
                    s = Spheric.init_from_dict(surf_dict)

                elif surf_dict["type"] == "ThinLens":
                    s = ThinLens.init_from_dict(surf_dict)

                else:
                    raise Exception(
                        f"Surface type {surf_dict['type']} is not implemented in GeoLens.read_lens_json()."
                    )

                if not _material_metadata_agrees(s.mat2, surf_dict.get("mat2_data")):
                    raise ValueError(f"Surface {idx}: mat2 and mat2_data disagree.")
                s.is_aperture = bool(surf_dict.get("is_aperture", False))
                self.surfaces.append(s)

        self.lens_info = data.get("info", "None")
        primary_wvln = torch.as_tensor(
            data.get("primary_wvln", self.primary_wvln), dtype=torch.float64
        )
        wvln_rgb = torch.as_tensor(
            data.get("wvln_rgb", self.wvln_rgb), dtype=torch.float64
        )
        obj_depth = torch.as_tensor(
            data.get("obj_depth", self.obj_depth), dtype=torch.float64
        )
        if primary_wvln.numel() != 1 or not (0.1 < primary_wvln.item() < 10.0):
            raise ValueError(
                "primary_wvln must be a scalar satisfying 0.1 < wavelength < 10 µm."
            )
        if wvln_rgb.shape != (3,) or not bool(
            ((wvln_rgb > 0.1) & (wvln_rgb < 10.0)).all().item()
        ):
            raise ValueError("wvln_rgb must contain three wavelengths in (0.1, 10) µm.")
        if obj_depth.numel() != 1 or not (
            math.isfinite(obj_depth.item()) and obj_depth.item() < 0.0
        ):
            raise ValueError("obj_depth must be a finite negative distance [mm].")
        self.primary_wvln = primary_wvln.item()
        self.obj_depth = obj_depth.item()
        if "design_wavelengths" in data:
            self.set_design_wavelengths(
                data["design_wavelengths"], data.get("primary_wvln")
            )
        if "wvln_rgb" in data:
            self.wvln_rgb = wvln_rgb.tolist()
        self.projection = normalize_projection(data.get("projection", self.projection))
        self.enpd = data.get("enpd", None)
        self.float_enpd = True if self.enpd is None else False
        self.float_foclen = False
        self.float_rfov = False
        self._set_sensor_from_data(data)

    def write_lens_json(self, filename="./test.json"):
        """Write the lens to a DeepLens native JSON file.

        Saves lens info, focal length [mm], F-number, entrance pupil diameter,
        sensor radius/size [mm] and resolution, and all surfaces (each via
        `surf_dict`) with their per-surface spacing `d_next` [mm]. The header
        uses the paraxial focal length and the measured entrance pupil. Validate
        all numbers before opening the destination to protect prior checkpoints.

        Args:
            filename (str, optional): Path for the output JSON file. Defaults to './test.json'.
        """
        data = {}
        data["info"] = self.lens_info if hasattr(self, "lens_info") else "None"
        target = self.foclen
        try:
            self.calc_foclen()
            foclen = self.efl
        except ValueError:  # afocal: no paraxial focal length to report
            foclen = target
        finally:
            self.foclen = target
        data["foclen"] = foclen
        data["fnum"] = foclen / (2 * float(self.entr_pupilr))
        data["primary_wvln"] = self.primary_wvln
        data["wvln_rgb"] = list(self.wvln_rgb)
        data["obj_depth"] = self.obj_depth
        if self.projection != "rectilinear":
            data["projection"] = self.projection
        if self._design_wavelengths is not None:
            data["design_wavelengths"] = list(self.design_wavelengths)
        if self.float_enpd is False:
            data["enpd"] = self.enpd
        data["r_sensor"] = self.r_sensor
        data["(d_sensor)"] = self.d_sensor.item()
        data["(sensor_size)"] = list(self.sensor_size)
        data["sensor_res"] = list(self.sensor_res)
        data["surfaces"] = []
        for i, s in enumerate(self.surfaces):
            surf_dict = {"idx": i}
            surf_dict.update(s.surf_dict())
            if getattr(s, "is_aperture", False):
                surf_dict["is_aperture"] = True
            surf_dict["d_next"] = s.d_next.item()

            data["surfaces"].append(surf_dict)

        payload = json.dumps(data, indent=4, allow_nan=False)
        with open(filename, "w", encoding="utf-8") as f:
            f.write(payload)
        print(f"Lens written to {filename}")
