"""Expansion of glass elements, spacers and the sensor mount."""

import math
import warnings
from dataclasses import dataclass
from typing import Literal

from deeplens.geometric_surface import Aperture, Aspheric, Plane, Spheric

from .environment import MAX_WAVE_UM, MIN_WAVE_UM, REFERENCE_C, finite
from .expansion import expand_face, rim_sags
from .thermo_optic import (
    ThermalGlass,
    ThermalMaterialData,
    _overrides,
    get_thermal_material,
)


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


def _glass_records(faces, overrides):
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
        records[i] = get_thermal_material(face.mat2, overrides)
        if records[i].uncertainty_note:
            warnings.warn(records[i].uncertainty_note, UserWarning, stacklevel=3)
    return records


@dataclass(frozen=True)
class BarrelGroup:
    """Housing spanning complete elements from start_surface through end_surface.

    Indices are zero-based and inclusive. Stacked spacers use the assembly
    gap model. A datum fixes the front-to-front or rear-to-rear pitch of
    adjacent elements to the expansion of the housing.
    """

    start_surface: int
    end_surface: int
    cte_ppm_k: float
    seat: Literal["stacked", "front_datum", "rear_datum"] = "stacked"

    def __post_init__(self):
        if (
            type(self.start_surface) is not int
            or type(self.end_surface) is not int
            or not 0 <= self.start_surface < self.end_surface
        ):
            raise ValueError("Expected an increasing barrel surface interval.")
        if self.seat not in ("stacked", "front_datum", "rear_datum"):
            raise ValueError("Unknown barrel seat.")
        finite(self.cte_ppm_k, "Barrel CTE")


@dataclass(frozen=True)
class SensorMount:
    """Mount the sensor relative to an expanded surface vertex or rim."""

    cte_ppm_k: float
    anchor_surface: int = 0
    anchor_contact: Literal["vertex", "rim"] = "vertex"

    def __post_init__(self):
        if type(self.anchor_surface) is not int or self.anchor_surface < 0:
            raise ValueError("Expected a nonnegative sensor anchor index.")
        if self.anchor_contact not in ("vertex", "rim"):
            raise ValueError("Unknown sensor mount contact.")
        finite(self.cte_ppm_k, "Sensor mount CTE")


def _datum_gap(faces, solids, i, scale, seat):
    # On the front datum keep the pitch across the solid on the left
    # and its gap. The rear datum includes the solid on the right.
    j, step = (i - 1, -1) if seat == "front_datum" else (i + 1, 1)
    gap = float(faces[i].d_next) * scale
    while j in solids:
        gap += float(faces[j].d_next) * (scale - solids[j])
        j += step
    return gap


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
    material_overrides: tuple[tuple[str, ThermalMaterialData], ...] = ()

    barrel_groups: tuple[BarrelGroup, ...] = ()
    sensor_mount: SensorMount | None = None

    def __post_init__(self):
        groups = tuple(self.barrel_groups)
        if any(not isinstance(g, BarrelGroup) for g in groups):
            raise TypeError("Expected BarrelGroup instances.")
        if any(a.end_surface >= b.start_surface for a, b in zip(groups, groups[1:])):
            raise ValueError("Barrel groups must be ordered and disjoint.")
        object.__setattr__(self, "barrel_groups", groups)
        if self.sensor_mount is not None:
            if not isinstance(self.sensor_mount, SensorMount):
                raise TypeError("Expected a SensorMount.")
            if self.mount_cte_ppm_k is not None:
                raise ValueError(
                    "Use one sensor constraint. Set mount_cte_ppm_k=None for SensorMount."
                )
        object.__setattr__(
            self,
            "material_overrides",
            tuple(_overrides(self.material_overrides).items()),
        )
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
        if self.gap_model == "vertex" and self.mechanical_radii_mm:
            mount = self.sensor_mount
            if mount is None or mount.anchor_contact != "rim":
                raise ValueError("Mechanical radii require a rim contact model.")
            if any(i != mount.anchor_surface for i, _ in self.mechanical_radii_mm):
                raise ValueError(
                    "Vertex gaps accept a radius only at the sensor rim anchor."
                )
        if any(r < 0 for _, r in self.mechanical_radii_mm):
            raise ValueError("Mechanical radii must be nonnegative.")

    @classmethod
    def from_groups(cls, groups, *, sensor_mount=None, **kwargs):
        """Build a grouped assembly with independent gaps or a sensor flange."""
        return cls(
            mount_cte_ppm_k=None,
            barrel_groups=tuple(groups),
            sensor_mount=sensor_mount,
            **kwargs,
        )

    def _group_gaps(self, faces, solids):
        mapping = {}
        for group in self.barrel_groups:
            start, end = group.start_surface, group.end_surface
            if end >= len(faces) or start - 1 in solids or end in solids:
                raise ValueError(
                    "A barrel group must span complete elements within the lens."
                )
            gaps = [i for i in range(start, end) if i not in solids]
            if not gaps:
                raise ValueError("A barrel group must span at least one air gap.")
            for i in gaps:
                mapping[i] = group
        if any(i in mapping for i, _ in self.gap_cte_ppm_k):
            raise ValueError(
                "An air gap cannot have both a barrel and an individual CTE."
            )
        if self.sensor_mount is not None:
            anchor = self.sensor_mount.anchor_surface
            if anchor >= len(faces) or (anchor in solids and anchor - 1 in solids):
                raise ValueError("Invalid or buried sensor anchor.")
        return mapping

    def _sensor_gap(self, faces, scales, gaps, solids, delta):
        mount = self.sensor_mount
        anchor = mount.anchor_surface
        scale = _scale(mount.cte_ppm_k, delta)
        # Work in the anchor frame so upstream translation cancels.
        distance = math.fsum(float(face.d_next) for face in faces[anchor:])
        correction = 0.0
        if mount.anchor_contact == "rim":
            face = faces[anchor]
            radius = dict(self.mechanical_radii_mm).get(anchor, face.r)
            cold, hot = rim_sags(
                face,
                radius,
                scales[anchor],
                scale,
                clamp=self.gap_model != "rim_moving",
            )
            if cold >= distance:
                raise ValueError("Sensor must lie beyond its rim anchor.")
            correction = hot - cold * scale
        downstream = math.fsum(
            float(faces[i].d_next) * solids[i] if i in solids else gaps[i]
            for i in range(anchor, len(faces) - 1)
        )
        return distance * scale + correction - downstream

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
            if i == len(faces) - 1 and (
                self.mount_cte_ppm_k is not None or self.sensor_mount is not None
            ):
                raise ValueError(
                    "A final gap CTE requires an independently spaced sensor."
                )
        if any(i >= len(faces) for i, _ in self.mechanical_radii_mm):
            raise ValueError("Mechanical radius index outside the lens.")

    def _spacers(self, faces, solids):
        """Resolve the expansion coefficient and contact model for each free gap."""
        overrides = dict(self.gap_cte_ppm_k)
        groups = self._group_gaps(faces, solids)
        independent = self.mount_cte_ppm_k is None and self.sensor_mount is None
        end = len(faces) if independent else len(faces) - 1
        for i in range(end):
            if i in solids:
                continue
            group = groups.get(i)
            cte = group.cte_ppm_k if group else overrides.get(i, self.spacer_cte_ppm_k)
            mode = group.seat if group and group.seat != "stacked" else self.gap_model
            yield i, cte, mode

    def _rim_contact_surfaces(self, faces):
        """Identify the surfaces whose alignment the mechanical model relies on."""
        self._check_indices(faces)
        solids = {i for i, face in enumerate(faces) if face.mat2.name != "air"}
        contacts = set()
        for i, _, mode in self._spacers(faces, solids):
            if mode in ("rim_moving", "rim_clamped"):
                contacts.add(i)
                if i + 1 < len(faces):
                    contacts.add(i + 1)
        if self.sensor_mount and self.sensor_mount.anchor_contact == "rim":
            contacts.add(self.sensor_mount.anchor_surface)
        return contacts

    def _air_gaps(self, faces, scales, solids, delta):
        """Measure spacers on the original profiles before scaling any face."""
        radii = dict(self.mechanical_radii_mm)
        gaps = {}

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

        for i, cte, mode in self._spacers(faces, solids):
            scale = _scale(cte, delta)
            if mode in ("front_datum", "rear_datum"):
                gaps[i] = _datum_gap(faces, solids, i, scale, mode)
                continue
            gap = float(faces[i].d_next)
            if mode == "vertex":
                gaps[i] = gap * scale
                continue

            left, hot_left = contact(i, scale)
            right, hot_right = contact(i + 1, scale)
            length = gap + right - left
            if length < 0:
                raise ValueError(f"Negative edge spacing at surface {i}.")
            gaps[i] = length * scale + hot_left - hot_right
        if self.sensor_mount is not None:
            gaps[len(faces) - 1] = self._sensor_gap(faces, scales, gaps, solids, delta)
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
        records = _glass_records(faces, self.material_overrides)
        delta = (temperature_c - REFERENCE_C) * 1e-6
        solids = {i: _scale(data.cte_ppm_k, delta) for i, data in records.items()}
        # A cemented interface belongs to the following solid. At an exit
        # into air the preceding solid sets the surface shape.
        scales = [solids.get(i, solids.get(i - 1, 1.0)) for i in range(len(faces))]
        gaps = self._air_gaps(faces, scales, solids, delta)
        if self.mount_cte_ppm_k is not None:
            sensor_z = float(case.d_sensor) * _scale(self.mount_cte_ppm_k, delta)

        for i, data in records.items():
            face = faces[i]
            if delta or pressure_atm != 1:
                face.mat2 = ThermalGlass(
                    face.mat2, data, temperature_c, pressure_atm, face.d_next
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
