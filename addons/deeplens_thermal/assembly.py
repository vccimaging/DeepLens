"""Expansion of glass elements, spacers and the sensor mount."""

import math
from dataclasses import dataclass

from deeplens.geometric_surface import Aperture, Aspheric, Plane, Spheric

from .environment import MAX_WAVE_UM, MIN_WAVE_UM, REFERENCE_C, finite
from .expansion import expand_face
from .thermo_optic import ThermalGlass, thermal_records


@dataclass(frozen=True)
class Assembly:
    """Axial model with vertex zero fixed and expansion coefficients in ppm/K.

    The spacer coefficient scales internal air gaps. The mount coefficient
    scales the distance from the first vertex to the sensor, with the final
    air gap absorbing the difference. Lateral alignment, tilts, separate
    aperture stops and sensor size stay fixed.
    """

    spacer_cte_ppm_k: float = 0.0
    mount_cte_ppm_k: float = 0.0

    def __post_init__(self):
        finite(self.spacer_cte_ppm_k, "Spacer CTE")
        finite(self.mount_cte_ppm_k, "Mount CTE")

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
        delta = (temperature_c - REFERENCE_C) * 1e-6
        spacer_scale = 1 + self.spacer_cte_ppm_k * delta
        mount_scale = 1 + self.mount_cte_ppm_k * delta
        if not all(math.isfinite(x) and x > 0 for x in (spacer_scale, mount_scale)):
            raise ValueError(
                "Mount and spacer scale factors must be finite and positive."
            )
        sensor_z = float(case.d_sensor) * mount_scale
        for i, face in enumerate(faces):
            if type(face) not in (Aperture, Aspheric, Plane, Spheric):
                raise ValueError(
                    f"Unsupported thermal surface {i}, {type(face).__name__}."
                )
            if isinstance(face.mat2, ThermalGlass):
                raise ValueError(
                    "Start each thermal case from the reference prescription."
                )
            if not math.isfinite(face.r) or face.r <= 0:
                raise ValueError(f"Invalid clear radius at surface {i}.")
            gap = float(face.d_next)
            if not math.isfinite(gap) or gap < 0:
                raise ValueError(f"Invalid axial thickness at surface {i}.")
            if face.mat2.name == "air":
                if i < len(faces) - 1 and spacer_scale != 1:
                    face.d_next.mul_(spacer_scale)
                continue
            if (
                isinstance(face, Aperture)
                or gap == 0
                or i == len(faces) - 1
                or faces[i + 1].mat2.name != "air"
                or isinstance(faces[i + 1], Aperture)
            ):
                raise ValueError(
                    f"Expected an air-spaced glass element at surface {i}."
                )
            cte, td = thermal_records(face.mat2)
            if delta or pressure_atm != 1:
                face.mat2 = ThermalGlass(
                    face.mat2, td, temperature_c, pressure_atm, face.d_next
                )
            if delta:
                scale = 1 + cte * delta
                face.d_next.mul_(scale)
                expand_face(face, scale)
                expand_face(faces[i + 1], scale)
        case._check_material_wavelengths(waves)
        if delta:
            case.d_sensor = sensor_z
        last_gap = float(faces[-1].d_next)
        if not math.isfinite(last_gap) or last_gap <= 0:
            raise ValueError("Thermal expansion leaves no gap to the sensor.")
