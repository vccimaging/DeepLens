"""Expansion of glass elements, spacers and the sensor mount."""

import math
from dataclasses import dataclass
from typing import Literal

from deeplens.geometric_surface import Aperture, Aspheric, Plane, Spheric

from .environment import MAX_WAVE_UM, MIN_WAVE_UM, REFERENCE_C, finite
from .expansion import expand_face, rim_sags
from .thermo_optic import ThermalGlass, thermal_records


def _scale(cte, delta):
    scale = 1 + cte * delta
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Thermal scale factors must be finite and positive.")
    return scale


def _pairs(pairs, label):
    """Validate once and detach the frozen assembly from caller-owned sequences."""
    values = {}
    for i, value in pairs:
        if type(i) is not int or i < 0 or i in values:
            raise ValueError(f"{label} requires unique nonnegative surface indices.")
        values[i] = finite(value, label)
    return tuple(values.items())


def _glass_records(faces):
    """Validate the sequential stack and identify each solid segment."""
    records = {}
    for i, face in enumerate(faces):
        if type(face) not in (Aperture, Aspheric, Plane, Spheric):
            raise ValueError(f"Unsupported thermal surface {i}, {type(face).__name__}.")
        if isinstance(face.mat2, ThermalGlass):
            raise ValueError("Start each thermal case from the reference prescription.")
        if not math.isfinite(face.r) or face.r <= 0:
            raise ValueError(f"Invalid clear radius at surface {i}.")
        gap = float(face.d_next)
        if not math.isfinite(gap) or gap < 0:
            raise ValueError(f"Invalid axial thickness at surface {i}.")
        if face.mat2.name == "air":
            continue
        if (
            isinstance(face, Aperture)
            or gap == 0
            or i == len(faces) - 1
            or isinstance(faces[i + 1], Aperture)
        ):
            raise ValueError(
                f"Glass at surface {i} needs positive thickness and a refractive exit face."
            )
        records[i] = thermal_records(face.mat2)
    return records


@dataclass(frozen=True)
class Assembly:
    """Axial expansion about vertex zero with coefficients in ppm/K.

    A numeric mount coefficient sets the total first-vertex-to-sensor length.
    With None the sensor follows the last gap. Gap coefficients and mechanical
    radii are (zero-based surface index, value) pairs. Each gap follows its
    indexed surface. Mechanical radii default to the nominal clear radii.
    """

    spacer_cte_ppm_k: float = 0.0
    mount_cte_ppm_k: float | None = 0.0
    gap_cte_ppm_k: tuple[tuple[int, float], ...] = ()
    gap_model: Literal["vertex", "rim_clamped", "rim_moving"] = "vertex"
    mechanical_radii_mm: tuple[tuple[int, float], ...] = ()

    def __post_init__(self):
        finite(self.spacer_cte_ppm_k, "Spacer CTE")
        if self.mount_cte_ppm_k is not None:
            finite(self.mount_cte_ppm_k, "Mount CTE")
        if self.gap_model not in ("vertex", "rim_clamped", "rim_moving"):
            raise ValueError("Unknown thermal gap model.")
        object.__setattr__(self, "gap_cte_ppm_k", _pairs(self.gap_cte_ppm_k, "Gap CTE"))
        object.__setattr__(
            self,
            "mechanical_radii_mm",
            _pairs(self.mechanical_radii_mm, "Mechanical radius"),
        )
        if self.mechanical_radii_mm and self.gap_model == "vertex":
            raise ValueError("Mechanical radii require a rim contact model.")
        if any(r < 0 for _, r in self.mechanical_radii_mm):
            raise ValueError("Mechanical radii must be nonnegative.")

    @classmethod
    def from_thermal_data(
        cls, data, lens, *, gap_model="rim_clamped", mechanical_radii_mm=()
    ):
        """Use explicit Zemax TCED entries as independent air-gap coefficients.

        The supplied lens must be the corresponding 20 °C, 1 atm prescription
        in file surface order. This maps coefficients only, without executing
        configuration solves. A stored non-reference state must be restored
        independently before constructing an assembly from its spacings.
        """
        if data.file_format != "zmx":
            raise ValueError("Expected thermal data from a Zemax file.")
        if data.temperature_c != REFERENCE_C or data.pressure_atm != 1:
            raise ValueError("Expected a 20 °C, 1 atm reference prescription.")
        assembly = cls(
            mount_cte_ppm_k=None,
            gap_model=gap_model,
            gap_cte_ppm_k=tuple(
                (row.surface - 1, row.cte_ppm_k) for row in data.surface_tce
            ),
            mechanical_radii_mm=mechanical_radii_mm,
        )
        assembly._check_indices(lens.surfaces)
        return assembly

    def _check_indices(self, faces):
        for i, _ in self.gap_cte_ppm_k:
            if i >= len(faces) or faces[i].mat2.name != "air":
                raise ValueError(f"Gap CTE requires an air spacing at surface {i}.")
            if i == len(faces) - 1 and self.mount_cte_ppm_k is not None:
                raise ValueError("A final gap CTE requires mount_cte_ppm_k=None.")
        if any(i >= len(faces) for i, _ in self.mechanical_radii_mm):
            raise ValueError("Mechanical radius index outside the lens.")

    def _air_gaps(self, faces, scales, solids, delta):
        """Measure spacers on the original profiles before scaling any face."""
        overrides = dict(self.gap_cte_ppm_k)
        radii = dict(self.mechanical_radii_mm)
        gaps = {}
        end = len(faces) if self.mount_cte_ppm_k is None else len(faces) - 1

        def contact(j, scale):
            if j == len(faces):
                return 0.0, 0.0  # Flat sensor.
            return rim_sags(
                faces[j],
                radii.get(j, faces[j].r),
                scales[j],
                scale,
                clamp=self.gap_model == "rim_clamped",
            )

        for i in range(end):
            if i in solids:
                continue
            scale = _scale(overrides.get(i, self.spacer_cte_ppm_k), delta)
            gap = float(faces[i].d_next)
            if self.gap_model == "vertex":
                gaps[i] = gap * scale
                continue

            left, hot_left = contact(i, scale)
            right, hot_right = contact(i + 1, scale)
            length = gap + right - left
            if length < 0:
                raise ValueError(f"Negative edge spacing at surface {i}.")
            gaps[i] = length * scale + hot_left - hot_right
        return gaps

    def _expand(self, case, temperature_c, pressure_atm):
        """Validate and transform an isolated copy of the reference prescription."""
        faces = case.surfaces
        if not faces:
            raise ValueError("Thermal analysis requires a populated lens.")
        waves = (*case.design_wavelengths, case.primary_wvln)
        if not all(MIN_WAVE_UM <= w <= MAX_WAVE_UM for w in waves):
            raise ValueError(
                f"Thermal wavelengths must be in [{MIN_WAVE_UM}, {MAX_WAVE_UM}] µm."
            )
        self._check_indices(faces)
        records = _glass_records(faces)
        delta = (temperature_c - REFERENCE_C) * 1e-6
        solids = {i: _scale(cte, delta) for i, (cte, _) in records.items()}
        # A cemented interface belongs to the following solid. At an exit
        # into air the preceding solid sets the surface shape.
        scales = [solids.get(i, solids.get(i - 1, 1.0)) for i in range(len(faces))]
        gaps = self._air_gaps(faces, scales, solids, delta)
        if self.mount_cte_ppm_k is not None:
            sensor_z = float(case.d_sensor) * _scale(self.mount_cte_ppm_k, delta)

        for i, (_, td) in records.items():
            face = faces[i]
            if delta or pressure_atm != 1:
                face.mat2 = ThermalGlass(
                    face.mat2, td, temperature_c, pressure_atm, face.d_next
                )
        case._check_material_wavelengths(waves)
        if delta:
            for i, face in enumerate(faces):
                if scales[i] != 1:
                    expand_face(face, scales[i])
                if i in solids:
                    face.d_next.mul_(solids[i])
                elif i in gaps:
                    face.d_next.fill_(gaps[i])
            if self.mount_cte_ppm_k is not None:
                case.d_sensor = sensor_z
        for i, face in enumerate(faces):
            gap = float(face.d_next)
            if not math.isfinite(gap) or gap < 0:
                raise ValueError(f"Invalid expanded gap at surface {i}.")
        if float(faces[-1].d_next) <= 0:
            raise ValueError("Thermal expansion leaves no gap to the sensor.")
