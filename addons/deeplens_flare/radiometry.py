"""Absolute direct, ghost and sensor-return power on the physical detector."""

import math
from dataclasses import dataclass

import torch

from .coating import Coating, coatings, fraction
from .sampling import MonteCarloStats, Sampler
from .scene import OpticalStack, interfaces
from .transport import Packet, propagate


@dataclass(frozen=True)
class PowerBalance:
    """Terminal power in launch units. Truncated power is still in flight."""

    incident: float
    direct_detected: float
    stray_detected: float
    absorbed: float
    blocked: float
    escaped: float
    detector_miss: float
    truncated: float
    unresolved: float

    @property
    def residual(self):
        """Return signed unaccounted power including all terminal categories."""
        return self.incident - math.fsum(
            [
                self.direct_detected,
                self.stray_detected,
                self.absorbed,
                self.blocked,
                self.escaped,
                self.detector_miss,
                self.truncated,
                self.unresolved,
            ]
        )

    @property
    def incomplete(self):
        """Whether a path limit or numerical failure left unmeasured power."""
        return self.truncated > 0 or self.unresolved > 0

    @property
    def stray_to_direct_ratio(self):
        """Return stray over direct power, undefined for a dark direct image."""
        return (
            self.stray_detected / self.direct_detected
            if self.direct_detected
            else math.nan
        )


@dataclass(frozen=True)
class PathContribution:
    """Power and hit count for one ordered reflection signature."""

    reflections: tuple[int | str, ...]
    power: float
    hits: int

    @property
    def kind(self):
        if not self.reflections:
            return "direct"
        return "sensor_return" if "sensor" in self.reflections else "lens_ghost"


@dataclass(frozen=True)
class TraceSettings:
    """Optical conditions, branch policy and stopping limits."""

    mode: str
    wavelength_um: float
    max_reflections: int
    max_interactions: int
    coatings: tuple[Coating, ...]
    sensor: Coating
    chunk_size: int


@dataclass(frozen=True)
class StrayLightResult:
    """Detected power per pixel and disjoint power accounting."""

    direct: torch.Tensor
    stray: torch.Tensor
    power_balance: PowerBalance
    paths: tuple[PathContribution, ...]
    settings: TraceSettings
    uncertainty: MonteCarloStats | None
    interactions: int
    peak_packets: int

    @property
    def total(self):
        return self.direct + self.stray

    @property
    def counts_by_order(self):
        """Number of positive-power detector hits by reflection order."""
        counts = {}
        for path in self.paths:
            order = len(path.reflections)
            counts[order] = counts.get(order, 0) + path.hits
        return counts


class _Collector:
    def __init__(self, lens, ray, sampler=None, output=None):
        self.lens = lens
        self.sampler = sampler
        self.output = output
        self.loss = {
            k: ray.o.new_zeros((), dtype=torch.float64)
            for k in (
                "absorbed",
                "blocked",
                "escaped",
                "detector_miss",
                "truncated",
                "unresolved",
            )
        }
        self.paths = {}
        self.peak_packets = self.interactions = 0
        if output is None:
            cols, rows = lens.sensor_res
            self.maps = ray.o.new_zeros((2, rows, cols), dtype=torch.float64)

    def detect(self, path, pixels, power, slot):
        kind = int(bool(path))
        self.maps[kind].view(-1).index_add_(0, pixels, power)
        if path not in self.paths:
            self.paths[path] = [power.new_zeros(()), 0]
        self.paths[path][0] += power.sum()
        self.paths[path][1] += power.numel()
        if self.sampler is not None:
            # Maps already average repetitions. Undo that factor for each
            # realization before evaluating the standard error.
            n = self.sampler.totals.shape[1]
            self.sampler.totals[kind].index_add_(0, self.rep[slot], power * n)

    def record(self, slot, o, d, power, opl):
        out = self.output
        indices = self.source[slot]
        out.o.reshape(-1, 3)[indices] = o
        out.d.reshape(-1, 3)[indices] = d
        out.en.reshape(-1)[indices] = power.to(out.en.dtype)
        out.is_valid.reshape(-1)[indices] = 1
        if out.is_coherent:
            out.opl.reshape(-1)[indices] = opl

    def result(self, incident, histories, settings):
        paths = tuple(
            sorted(
                (
                    PathContribution(key, float(v), n)
                    for key, (v, n) in self.paths.items()
                ),
                key=lambda path: -path.power,
            )
        )
        stats = None
        if self.sampler is not None:
            stats = self.sampler.stats(
                histories, sum(p.hits for p in paths if p.reflections)
            )
        direct, stray = self.maps
        balance = PowerBalance(
            incident,
            float(direct.sum()),
            float(stray.sum()),
            **{k: float(v) for k, v in self.loss.items()},
        )
        return StrayLightResult(
            direct,
            stray,
            balance,
            paths,
            settings,
            stats,
            self.interactions,
            self.peak_packets,
        )


def _launch(ray):
    if ray.o.dtype not in (torch.float32, torch.float64):
        raise ValueError("Use float32 or float64 ray coordinates.")
    if ray.o.shape != ray.d.shape or ray.is_valid.shape != ray.o.shape[:-1]:
        raise ValueError("Ray origin, direction and validity batch shapes must match.")
    power = ray.en.reshape(-1)
    valid = ray.is_valid.reshape(-1)
    if (
        ray.en.shape != (*ray.o.shape[:-1], 1)
        or not (torch.isfinite(power) & (power >= 0)).all()
    ):
        raise ValueError("Expected one finite nonnegative power per ray.")
    if not ((valid == 0) | (valid == 1)).all():
        raise ValueError("The validity mask must be binary.")
    live = (valid > 0) & (power > 0)
    if (
        not torch.isfinite(ray.o.reshape(-1, 3)[live]).all()
        or not torch.isfinite(ray.d.reshape(-1, 3)[live]).all()
        or not (ray.d.reshape(-1, 3)[live, 2] > 0).all()
    ):
        raise ValueError("Launch finite forward rays from object space.")
    return live.nonzero(as_tuple=True)[0]


def _run(lens, ray, settings, repetitions, seed, target=None):
    launch = _launch(ray)
    stack = OpticalStack(lens, ray)
    sampler = (
        Sampler(seed, repetitions, ray.o.device)
        if settings.mode == "monte_carlo"
        else None
    )
    output = None
    if target is not None:
        output = ray.clone()
        # Recording uses flattened launch indices even for transposed inputs.
        for attr in ("o", "d", "is_valid", "en", "opl"):
            setattr(output, attr, getattr(output, attr).contiguous())
        output.is_valid.zero_()
        output.en.zero_()
    collector = _Collector(lens, ray, sampler, output)
    n = launch.numel()
    histories = n * repetitions
    power = ray.en.reshape(-1)[launch].double()
    size = settings.chunk_size
    if sampler is not None:
        size = min(size, max(1, 2**20 // settings.max_interactions))
    for start in range(0, histories, size):
        count = min(size, histories - start)
        slot = torch.arange(count, device=ray.o.device)
        source = (start + slot) % n
        collector.source = idx = launch[source]
        collector.rep = (start + slot) // n
        packet = Packet(
            ray.o.reshape(-1, 3)[idx],
            ray.d.reshape(-1, 3)[idx],
            power[source] / repetitions,
            slot,
            0,
            (),
            0,
            ray.opl.reshape(-1)[idx] if target is not None else None,
        )
        draws = (
            sampler.draws(count, settings.max_interactions)
            if sampler is not None
            else None
        )
        propagate(
            stack,
            packet,
            settings.coatings,
            settings.sensor,
            settings,
            collector,
            draws,
            target,
        )
    if output is not None:
        return output
    return collector.result(float(power.sum()), histories, settings)


@torch.no_grad()
def stray_light(
    lens,
    ray,
    *,
    reflectance,
    mode="split",
    absorption=None,
    sensor_reflectance=0.0,
    sensor_absorption=0.0,
    max_reflections=2,
    max_interactions=None,
    seed=None,
    repetitions=1,
    chunk_size=8192,
):
    """Trace incoherent power through an ordered stack and onto its sensor.

    Args:
        lens: An unfolded GeoLens with positive vertex spacings.
        ray: Object-space Ray. Each valid lane carries incident power in en.
        reflectance: Power fraction per face, zero at aperture stops, or
            "fresnel" to calculate unpolarized dielectric reflectance.
        mode: "split" follows both branches. "monte_carlo" samples one.
        absorption: Optional incident fractions absorbed at constant coatings.
        sensor_reflectance: Fraction returned from the sensor.
        sensor_absorption: Undetected, nonreflected fraction at the sensor.
        max_reflections: Maximum reflections, including detector and TIR events.
        max_interactions: Independent cap on surface and detector encounters.
        seed: Local Monte Carlo seed. A generated seed is recorded if omitted.
        repetitions: Number of independent Monte Carlo copies per launch.
        chunk_size: Maximum simultaneous launch histories per root packet.

    Returns:
        StrayLightResult with absolute direct and stray pixel maps, ranked
        reflection paths and an energy balance. No input object is modified.
    """
    if mode not in ("split", "monte_carlo"):
        raise ValueError("mode must be 'split' or 'monte_carlo'.")
    if type(max_reflections) is not int or max_reflections < 0:
        raise ValueError("max_reflections must be a nonnegative integer.")
    if max_interactions is None:
        max_interactions = (len(lens.surfaces) + 1) * (max_reflections + 1)
    for name, v in (
        ("max_interactions", max_interactions),
        ("chunk_size", chunk_size),
        ("repetitions", repetitions),
    ):
        if type(v) is not int or v < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if mode == "split" and (repetitions != 1 or seed is not None):
        raise ValueError("seed and repetitions apply only to Monte Carlo.")
    if any(not math.isfinite(x) or x <= 0 for x in lens.sensor_size) or any(
        type(n) is not int or n < 1 for n in lens.sensor_res
    ):
        raise ValueError("Invalid sensor dimensions.")
    sensor = Coating(
        fraction(sensor_reflectance, "Sensor reflectance"),
        fraction(sensor_absorption, "Sensor absorption"),
    )
    if sensor.reflectance + sensor.absorption > 1:
        raise ValueError("Sensor reflectance plus absorption cannot exceed one.")
    settings = TraceSettings(
        mode,
        float(ray.wvln),
        max_reflections,
        max_interactions,
        coatings(lens.surfaces, reflectance, absorption),
        sensor,
        chunk_size,
    )
    return _run(lens, ray, settings, repetitions, seed)


@torch.no_grad()
def trace_path(lens, ray, *, reflectance, reflections=()):
    """Return the direct or specified two-reflection ray bundle before sensor clipping."""
    indices = interfaces(lens)
    reflections = tuple(reflections)
    if reflections and (
        len(reflections) != 2
        or any(type(i) is not int or i not in indices for i in reflections)
        or reflections[0] <= reflections[1]
    ):
        raise ValueError("Expected two refracting surface indices in descending order.")
    settings = TraceSettings(
        "split",
        float(ray.wvln),
        len(reflections),
        (len(lens.surfaces) + 1) * (len(reflections) + 1),
        coatings(lens.surfaces, reflectance, None),
        Coating(0.0),
        8192,
    )
    return _run(lens, ray, settings, 1, None, reflections)


def flare_image(lens, ray, *, reflectance):
    """Return direct and up-to-two-reflection ghost maps on an absorbing detector."""
    result = stray_light(lens, ray, reflectance=reflectance)
    return result.direct, result.stray
