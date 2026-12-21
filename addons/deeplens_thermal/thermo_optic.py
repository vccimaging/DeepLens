"""Catalog glass dispersion relative to the air in a thermal case."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from importlib.resources import files

import torch

from deeplens import Material
from deeplens.config import WVLN_C, WVLN_F, WVLN_d
from deeplens.material.materials import MATERIAL_data, PLASTIC_data

from .environment import MAX_WAVE_UM, MIN_WAVE_UM, REFERENCE_C, air_index, finite


@cache
def _catalog(catalog):
    """Read thermal fields once per bundled AGF, keeping each NM record separate."""
    source = files("deeplens.material").joinpath(f"{catalog}.AGF")
    text = source.read_text(
        encoding="utf-16" if catalog in ("CDGM", "PLASTIC2022") else "utf-8"
    )
    records = {}
    record = None
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "NM":
            record = {}
            records[fields[1].lower()] = record
        elif record is not None and fields[0] in ("ED", "TD"):
            record[fields[0]] = tuple(map(float, fields[1:]))
    return records


@dataclass(frozen=True)
class ThermalMaterialData:
    """Thermal response about 20 °C, with either AGF TD or a relative index slope.

    dn_dt is the linear change per kelvin of index relative to air at 1 atm,
    applied uniformly over the source material's dispersion curve.
    """

    cte_ppm_k: float
    dn_dt: float | None = None
    td: tuple[float, ...] | None = None
    source: str = "User supplied"
    uncertainty_note: str | None = None

    def __post_init__(self):
        finite(self.cte_ppm_k, "Material CTE")
        if (self.td is None) == (self.dn_dt is None):
            raise ValueError("Supply exactly one of dn_dt and AGF td.")
        if self.td is not None:
            values = tuple(finite(t, "AGF TD") for t in self.td)
            if len(values) != 7 or values[-1] != REFERENCE_C or not any(values[:5]):
                raise ValueError(
                    "Expected a nonzero seven-term AGF TD record at 20 °C."
                )
            object.__setattr__(self, "td", values)
        else:
            finite(self.dn_dt, "dn_dt")


_PMMA = ThermalMaterialData(
    70.0,
    dn_dt=-1.2e-4,
    source="Kasarov, Kasarova & Sultanova (2022), Table 2, PMMA",
    uncertainty_note="Generic PMMA estimate. The d-line slope measured over 0–50 °C "
    "is applied to all wavelengths. Verify the grade and operating range.",
)


def _overrides(values):
    items = values.items() if isinstance(values, Mapping) else values
    result = {}
    for name, data in items:
        if (
            not isinstance(name, str)
            or not name.strip()
            or name.strip().lower() in result
        ):
            raise ValueError("Thermal overrides require unique material names.")
        if not isinstance(data, ThermalMaterialData):
            raise TypeError("Expected ThermalMaterialData for each override.")
        result[name.strip().lower()] = data
    return result


def get_thermal_material(glass, overrides=()) -> ThermalMaterialData:
    """Resolve a name or Material using the same catalog as nominal dispersion."""
    if isinstance(glass, str):
        glass = Material(glass)
    name = glass.name
    entry = _overrides(overrides).get(name)
    if entry is not None:
        return entry
    if glass.dispersion == "optimizable":
        raise ValueError(f"No supported AGF thermal data for {name!r}.")
    if name == "pmma":
        return _PMMA
    # PLASTIC2022 is bundled locally and deliberately absent from zmx_catalog.
    if name in PLASTIC_data and MATERIAL_data.get(name) is PLASTIC_data[name]:
        catalog = "PLASTIC2022"
    else:
        catalog = glass.zmx_catalog()
    if catalog not in ("SCHOTT", "CDGM", "PLASTIC2022") and not (
        catalog == "MISC" and name in ("acrylic", "coc", "polycarb", "polystyr", "san")
    ):
        raise ValueError(f"No supported AGF thermal data for {name!r}.")
    record = _catalog(catalog).get(name, {})
    ed, td = record.get("ED", ()), record.get("TD", ())
    if len(ed) < 5 or not ed[0] or ed[4] or not all(map(math.isfinite, ed)):
        raise ValueError(f"Missing or unsupported AGF ED record for {name!r}.")
    try:
        return ThermalMaterialData(ed[0], td=td, source=f"{catalog}.AGF / {name}")
    except ValueError as exc:
        raise ValueError(f"Missing or unsupported AGF TD record for {name!r}.") from exc


class ThermalGlass(Material):
    """Evaluate the source glass at the reference-air wavelength before heating."""

    def __init__(self, glass, data, temperature_c, pressure_atm, like):
        # Keep the supplied dispersion, including any manufacturing deviations.
        self._reference = glass
        self.name = glass.name
        self.dispersion = glass.dispersion
        self.device, self.dtype = like.device, like.dtype
        self.thermal_data = data
        self.temperature_c = temperature_c
        self.pressure_atm = pressure_atm
        self.wvln_range = (MIN_WAVE_UM, MAX_WAVE_UM)
        self._validated_wavelengths = set()

    @cached_property
    def n(self):
        """Evaluate the d-line only when the caller requests glass metadata."""
        return float(
            self.ior(torch.tensor(WVLN_d, device=self.device, dtype=torch.float64))
        )

    @cached_property
    def V(self):
        """Compute the Abbe number without imposing visible lines on every trace."""
        nf, nc = self.ior(
            torch.tensor([WVLN_F, WVLN_C], device=self.device, dtype=torch.float64)
        ).tolist()
        if nf == nc:
            raise ValueError(f"Undefined thermal Abbe number for {self.name!r}.")
        return (self.n - 1) / (nf - nc)

    def _reference_wave(self, wave):
        # A relative slope already includes the air change at 1 atm.
        t_ref = REFERENCE_C if self.thermal_data.td is not None else self.temperature_c
        air_ref = air_index(wave, t_ref, 1.0)
        air = air_index(wave, self.temperature_c, self.pressure_atm)
        return wave * air / air_ref, air_ref, air

    def covers_wavelength(self, wvln):
        """Check both the thermal band and the source glass at reference pressure."""
        if not super().covers_wavelength(wvln):
            return False
        ref_wave, _, _ = self._reference_wave(float(wvln))
        return self._reference.covers_wavelength(ref_wave)

    def ior(self, wvln):
        """Return relative index for a wavelength in system air, in µm."""
        if not torch.is_tensor(wvln):
            wvln = torch.as_tensor(wvln, device=self.device, dtype=self.dtype)
        if not wvln.is_floating_point():
            wvln = wvln.to(self.dtype)
        self._validate_wavelength(wvln)
        # Small index changes and the air correction need extra precision.
        ref_wave, air_ref, air = self._reference_wave(wvln.double())
        n = self._reference.ior(ref_wave)
        dn = self._index_change(n, ref_wave, air_ref)
        relative = ((n * air_ref + dn) / air).to(wvln.dtype)
        if not torch.isfinite(relative).all() or (relative <= 0).any():
            raise ValueError(f"Invalid thermal index for {self.name!r}.")
        return relative

    def _index_change(self, n, ref_wave, air_ref):
        if self.thermal_data.dn_dt is not None:
            return (
                air_ref * self.thermal_data.dn_dt * (self.temperature_c - REFERENCE_C)
            )
        d0, d1, d2, e0, e1, pole, t0 = self.thermal_data.td
        dt = self.temperature_c - t0
        dn = (
            (n.square() - 1)
            / (2 * n)
            * dt
            * (
                d0
                + dt * (d1 + dt * d2)
                + (e0 + dt * e1) / (ref_wave.square() - pole * abs(pole))
            )
        )
        return dn

    def get_name(self):
        """Prevent a thermal case from being exported as nominal glass."""
        raise ValueError(
            "Export the reference lens and retain thermal settings separately."
        )

    zmx_glass = get_name
