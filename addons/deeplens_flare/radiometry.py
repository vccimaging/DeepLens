"""Absolute direct, ghost and sensor-return power on the physical detector."""

import math
import secrets
from dataclasses import dataclass, replace
from numbers import Real

import torch

from .coating import Coating, coatings, fraction
from .sampling import MonteCarloStats, Sampler
from .scene import OpticalStack, field_launch_z, interfaces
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


def _run(lens, ray, settings, repetitions, seed, target=None, *, automatic=False):
    if ray.o.device.type == "mps":
        # Power bookkeeping and the launch translation require float64.
        ray = ray.clone(device="cpu")
    launch = _launch(ray)
    if automatic:
        histories = launch.numel() * repetitions
        settings = replace(
            settings, chunk_size=min(settings.chunk_size, max(1, histories))
        )
    while True:
        try:
            return _trace_packets(
                lens, ray, launch, settings, repetitions, seed, target
            )
        except torch.cuda.OutOfMemoryError:
            if not automatic or settings.chunk_size <= 8192:
                raise
        # Restart with the same launch and seed, discarding partial power tallies.
        settings = replace(settings, chunk_size=max(8192, settings.chunk_size // 2))


def _trace_packets(lens, ray, launch, settings, repetitions, seed, target):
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
    for start in range(0, histories, size):
        count = min(size, histories - start)
        slot = torch.arange(count, device=ray.o.device)
        source = (start + slot) % n
        collector.source = idx = launch[source]
        collector.rep = (start + slot) // n
        direction = ray.d.reshape(-1, 3)[idx]
        origin, shift = stack.boundaries[0].anchor_launch(
            ray.o.reshape(-1, 3)[idx], direction
        )
        opl = None
        if target is not None and ray.is_coherent:
            opl = (ray.opl.reshape(-1)[idx] + shift).to(ray.opl.dtype)
        packet = Packet(
            origin,
            direction,
            power[source] / repetitions,
            slot,
            0,
            (),
            0,
            opl,
        )
        propagate(
            stack,
            packet,
            settings.coatings,
            settings.sensor,
            settings,
            collector,
            history_start=start,
            target=target,
        )
    if output is not None:
        return output
    return collector.result(float(power.sum()), histories, settings)


_CUDA_SPLIT_PACKET = 2**20
_CUDA_MC_RAYS = 2**24
_CPU_MC_RAYS = 2**16
_SPLIT_RAYS = 2**16


def _packet_size(device, dtype, mode):
    """Estimate a CUDA packet bound from working memory for aspheric tracing."""
    free, total = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    available = min(total, free + cached)
    # Both modes need temporary asphere grids. Splitting also retains
    # reflected packets while their transmitted siblings are traced.
    limit, bytes_per_ray = (
        (_CUDA_SPLIT_PACKET, 3072) if mode == "split" else (_CUDA_MC_RAYS, 2048)
    )
    if dtype == torch.float64:
        bytes_per_ray *= 2
    capacity = max(1, int(0.9 * available) // bytes_per_ray)
    return min(limit, 1 << (capacity.bit_length() - 1))


@torch.no_grad()
def stray_light_field(
    lens,
    fov_x=0.0,
    fov_y=0.0,
    *,
    reflectance,
    mode="split",
    num_rays=None,
    wvln=None,
    **options,
):
    """Trace one collimated field with a uniform pupil and unit launch power.

    Args:
        lens: A GeoLens with an initialized entrance pupil.
        fov_x: Horizontal field angle in degrees.
        fov_y: Vertical field angle in degrees.
        reflectance: Per-surface power fractions or "fresnel".
        mode: "split" or "monte_carlo".
        num_rays: Distinct pupil samples. Defaults to 65,536 for splitting,
            16,777,216 for CUDA Monte Carlo and 65,536 for CPU Monte Carlo.
        wvln: Wavelength in µm. Defaults to the lens primary wavelength.
        **options: Additional stray_light settings, including seed and chunk_size.

    Returns:
        StrayLightResult for this field. Packet size does not alter the pupil grid.
    """
    if mode not in ("split", "monte_carlo"):
        raise ValueError("mode must be 'split' or 'monte_carlo'.")
    if any(
        isinstance(a, bool) or not isinstance(a, Real) or not -90 < a < 90
        for a in (fov_x, fov_y)
    ):
        raise ValueError("Supply one pair of field angles in degrees within ±90.")
    if num_rays is None:
        if mode == "split":
            num_rays = _SPLIT_RAYS
        else:
            num_rays = _CUDA_MC_RAYS if lens.device.type == "cuda" else _CPU_MC_RAYS
    if type(num_rays) is not int or num_rays < 1:
        raise ValueError("num_rays must be a positive integer.")
    ray = lens.sample_from_fov(
        float(fov_x),
        float(fov_y),
        num_rays=num_rays,
        wvln=wvln,
        pupil_sampling="uniform",
    )
    # The nominal z=-1 mm sampling plane can lie inside the first element.
    # Only a generated collimated field can be extended upstream freely.
    launch_z = field_launch_z(lens.surfaces[0])
    if launch_z < -1.0:
        ray.prop_to(launch_z)
    ray.en.fill_(1.0 / num_rays)
    return stray_light(lens, ray, reflectance=reflectance, mode=mode, **options)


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
    chunk_size=None,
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
        chunk_size: Maximum launch histories per packet. CUDA selects up to
            1,048,576 for splitting or 16,777,216 for Monte Carlo, subject to
            available memory. On allocation failure, automatic CUDA traces
            restart with half the active packet size down to 8,192. Other
            devices default to 8,192. Explicit sizes disable automatic retries.

    Returns:
        StrayLightResult with absolute direct and stray pixel maps, ranked
        reflection paths and an energy balance. MPS inputs use CPU tracing
        and return CPU maps to preserve float64 power. Inputs are unchanged.
    """
    if mode not in ("split", "monte_carlo"):
        raise ValueError("mode must be 'split' or 'monte_carlo'.")
    if type(max_reflections) is not int or max_reflections < 0:
        raise ValueError("max_reflections must be a nonnegative integer.")
    if max_interactions is None:
        max_interactions = (len(lens.surfaces) + 1) * (max_reflections + 1)
    automatic = chunk_size is None and ray.o.is_cuda
    if chunk_size is None:
        chunk_size = (
            _packet_size(ray.o.device, ray.o.dtype, mode) if automatic else 8192
        )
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
    if mode == "monte_carlo" and seed is None:
        seed = secrets.randbits(63)
    return _run(lens, ray, settings, repetitions, seed, automatic=automatic)


@torch.no_grad()
def trace_path(lens, ray, *, reflectance, reflections=()):
    """Return the direct or chosen two-reflection bundle before sensor clipping.

    MPS launches return a CPU ray, matching the power tracer.
    """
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
