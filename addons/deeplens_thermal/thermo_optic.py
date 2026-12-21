"""Catalog glass dispersion relative to the air in a thermal case."""

import math
from functools import cache, cached_property
from importlib.resources import files

import torch

from deeplens import Material
from deeplens.config import WVLN_C, WVLN_F, WVLN_d

from .environment import MAX_WAVE_UM, MIN_WAVE_UM, REFERENCE_C, air_index


@cache
def _catalog(catalog):
    """Read thermal fields once per bundled AGF, keeping each NM record separate."""
    source = files("deeplens.material").joinpath(f"{catalog}.AGF")
    text = source.read_text(encoding="utf-16" if catalog == "CDGM" else "utf-8")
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


def thermal_records(glass):
    """Return first-range expansion in ppm/K and the seven AGF thermal fields."""
    catalog = glass.zmx_catalog()
    if catalog not in ("SCHOTT", "CDGM"):
        raise ValueError(f"No supported AGF thermal data for {glass.name!r}.")
    record = _catalog(catalog).get(glass.name, {})
    ed, td = record.get("ED", ()), record.get("TD", ())
    if (
        len(ed) < 5
        or not ed[0]
        or ed[4]
        or len(td) != 7
        or not any(td[:5])
        or td[-1] != REFERENCE_C
        or not all(map(math.isfinite, (*ed, *td)))
    ):
        raise ValueError(
            f"Missing or unsupported AGF ED/TD records for {glass.name!r}."
        )
    return ed[0], td


class ThermalGlass(Material):
    """Evaluate the source glass at the reference-air wavelength before heating."""

    def __init__(self, glass, td, temperature_c, pressure_atm, like):
        # Keep the supplied dispersion, including any manufacturing deviations.
        self._reference = glass
        self.name = glass.name
        self.dispersion = glass.dispersion
        self.device, self.dtype = like.device, like.dtype
        self.td = td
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
        air_ref = air_index(wave, REFERENCE_C, 1.0)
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
        d0, d1, d2, e0, e1, pole, t0 = self.td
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
        relative = ((n * air_ref + dn) / air).to(wvln.dtype)
        if not torch.isfinite(relative).all() or (relative <= 0).any():
            raise ValueError(f"Invalid thermal index for {self.name!r}.")
        return relative

    def get_name(self):
        """Prevent a thermal case from being exported as nominal glass."""
        raise ValueError(
            "Export the reference lens and retain thermal settings separately."
        )

    zmx_glass = get_name
