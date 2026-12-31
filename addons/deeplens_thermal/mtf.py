"""Thermal MTF on an immutable set of nominal object directions."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from .environment import MAX_WAVE_UM, MIN_WAVE_UM, finite


@dataclass(frozen=True)
class ThermalMTFResult:
    """An infinity-conjugate MTF measurement on a fixed nominal field grid.

    The array layout of tan and sag is [field, frequency]. image_height_mm
    is the primary-wavelength centroid radius on the reference sensor.
    actual_height_mm reports the displaced centroid at this temperature.
    field_valid requires all positive-weight colors and a resolved fit.
    on_sensor separately tests centroid coverage of the sensor image circle.
    """

    temperature_c: float
    adjustment_mm: float
    freq_lpmm: np.ndarray
    relative_fov: np.ndarray
    fov_deg: np.ndarray
    image_height_mm: np.ndarray
    actual_height_mm: np.ndarray
    tan: np.ndarray
    sag: np.ndarray
    field_valid: np.ndarray
    on_sensor: np.ndarray
    field_wavelengths_fitted: np.ndarray
    active_wavelength_count: int
    method: str
    diff_limit_model: str

    @property
    def all_valid(self):
        """Whether every requested field has measurable MTF in both orientations."""
        return bool(self.field_valid.all())


def _vector(values, name):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    a = np.atleast_1d(np.asarray(values, dtype=float)).copy()
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite vector.")
    a.setflags(write=False)
    return a


@torch.no_grad()
def _heights(lens, angles, spp):
    rays = lens.sample_from_fov(
        0.0,
        angles.tolist(),
        wvln=lens.primary_wvln,
        num_rays=spp,
        pupil_sampling="uniform",
    )
    hits = lens.trace2sensor(rays)
    xy = hits.o[..., :2].double()
    live = (hits.is_valid > 0) & torch.isfinite(xy).all(-1)
    count = live.sum(-1)
    centroid = (
        torch.where(live[..., None], xy, 0.0).sum(-2) / count.clamp_min(1)[:, None]
    )
    return centroid.norm(dim=-1).masked_fill(count == 0, math.nan).cpu().numpy()


class _MTFGrid:
    """Freeze field angles, reference heights, wavelengths and spatial frequencies."""

    def __init__(
        self, lens, *, freq_lpmm, relative_fov, wavelengths_um, weights, spp, method
    ):
        self.fields = _vector(relative_fov, "relative_fov")
        self.freq = _vector(freq_lpmm, "freq_lpmm")
        self.waves = _vector(
            lens.design_wavelengths if wavelengths_um is None else wavelengths_um,
            "wavelengths_um",
        )
        self.weights = _vector(
            np.ones_like(self.waves) if weights is None else weights, "weights"
        )
        if np.any((self.fields < 0) | (self.fields > 1)) or np.any(self.freq < 0):
            raise ValueError(
                "Use relative fields in [0, 1] and nonnegative frequencies."
            )
        if (
            self.weights.shape != self.waves.shape
            or (self.weights < 0).any()
            or not self.weights.any()
        ):
            raise ValueError("Supply nonnegative spectral weights with a positive sum.")
        if (
            type(spp) is not int
            or spp < 1
            or method not in ("geometric", "diffraction")
        ):
            raise ValueError(
                "Use positive integer spp and geometric or diffraction MTF."
            )
        self.spp = spp
        self.method = method
        self.active_waves = self.waves[self.weights > 0]
        if np.any(
            (self.active_waves < MIN_WAVE_UM) | (self.active_waves > MAX_WAVE_UM)
        ):
            raise ValueError(
                f"Active thermal wavelengths must be within [{MIN_WAVE_UM}, {MAX_WAVE_UM}] µm."
            )
        lens._check_material_wavelengths(self.active_waves)
        self.active = len(self.active_waves)
        # Freeze the grid on a deterministic copy. A lens loaded with random
        # pupil sampling gets a slightly different rfov on every load.
        reference = lens.clone()
        if reference.device.type == "mps":
            reference.to("cpu")
        reference.pupil_sampling = "uniform"
        reference.refresh_optics()
        half = math.degrees(float(reference.rfov))
        if not 0 < half < 90:
            raise ValueError("The reference has no usable field of view.")
        self.angles = _vector(half * self.fields, "field angles")
        self.heights = _heights(reference, self.angles, spp)
        self.heights.setflags(write=False)

    @torch.no_grad()
    def measure(self, case, temperature, adjustment):
        case._check_material_wavelengths(self.active_waves)
        half = math.degrees(float(case.rfov))
        if not 0 < half < 90 or not math.isfinite(case.fnum) or case.fnum <= 0:
            raise ValueError("Unmeasurable thermal field or F-number.")
        # Re-express the original directions in the changed lens coordinates.
        # A fraction above one must never be clipped back to the new edge.
        data = case.mtf_polychromatic(
            relative_fov_list=self.angles / half,
            wvln_list=self.waves,
            weights=self.weights,
            depth=math.inf,
            freq=self.freq.copy(),
            method=self.method,
            spp=self.spp,
            pupil_sampling="uniform",
        )
        actual = _heights(case, self.angles, self.spp)
        fitted = np.asarray(data["field_wavelengths_fitted"])
        tan, sag = data["tan"], data["sag"]
        valid = (
            np.asarray(data["field_fit_ok"], dtype=bool)
            & (fitted == self.active)
            & np.isfinite(self.heights)
            & np.isfinite(actual)
            & np.isfinite(tan).all(axis=1)
            & np.isfinite(sag).all(axis=1)
        )
        return ThermalMTFResult(
            temperature_c=temperature,
            adjustment_mm=adjustment,
            freq_lpmm=self.freq,
            relative_fov=self.fields,
            fov_deg=self.angles,
            image_height_mm=self.heights,
            actual_height_mm=actual,
            tan=np.where(valid[:, None], tan, np.nan),
            sag=np.where(valid[:, None], sag, np.nan),
            field_valid=valid,
            on_sensor=actual <= float(case.r_sensor),
            field_wavelengths_fitted=fitted,
            active_wavelength_count=self.active,
            method=data["method"],
            diff_limit_model=data["diff_limit_model"],
        )


def _temperatures(temperatures_c):
    values = tuple(finite(t, "Temperature") for t in temperatures_c)
    if not values:
        raise ValueError("At least one temperature is required.")
    return values
