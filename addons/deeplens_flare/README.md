# Stray light in a sequential camera

Use `addons.deeplens_flare` from a DeepLens checkout. The add-on follows specular reflections through an ordered stack of lenses, stops and a planar detector. It measures incoherent power. Both modes use the same intersections, media, coatings and detector grid.

- **Ray splitting** (`mode="split"`, the default) follows every nonzero reflected and transmitted branch up to the limits. Use it for weak ghosts or a deterministic reference.
- **Monte Carlo** (`mode="monte_carlo"`) samples one outgoing branch at each encounter. Use it to explore many possible reflection sequences at a fixed number of launches. Rare paths may need many repetitions.

## Start with one field

```python
import torch
from deeplens import GeoLens
from deeplens.geometric_surface import Aperture
from addons.deeplens_flare import stray_light_field

device = "cuda" if torch.cuda.is_available() else "cpu"
lens = GeoLens("datasets/lenses/cellphone/cellphone68deg.json", device=device)
lens.set_sensor_res((128, 128))
R = [0.0 if isinstance(s, Aperture) else 0.01 for s in lens.surfaces]
options = dict(fov_y=12.0, wvln=0.55, reflectance=R, sensor_reflectance=0.05)
split = stray_light_field(lens, **options)
mc = stray_light_field(lens, mode="monte_carlo", seed=42, **options)
print(mc.uncertainty.histories, mc.settings.chunk_size)
```

Each call samples one collimated field in degrees with a uniform entrance-pupil grid and one unit of incident power. The field helper places the launch plane upstream of the first clear face, including its sag and tilt. Call it separately for each field angle. The starting counts are 65,536 rays for splitting, 16,777,216 for Monte Carlo on CUDA, and 65,536 for Monte Carlo on CPU or MPS. Use `num_rays` to set the pupil count. The higher Monte Carlo count on CUDA helps sample weak reflections. Check convergence at the detector resolution of interest.

`chunk_size` limits how many launch histories are processed together. On CUDA, splitting uses up to 1,048,576 per packet and Monte Carlo uses up to 16,777,216. Both limits adapt to available memory, ray precision and the number of live histories. The default 65,536-ray split field fits in a single CUDA packet when memory permits. Increasing the packet limit alone adds no rays to the field.

If a CUDA transport allocation fails, automatic tracing discards partial results and restarts with smaller packets down to 8,192. The source and any Monte Carlo seed stay fixed. CPU and MPS default to 8,192. Set an explicit size to disable automatic sizing and retry. The input bundle and detector maps must fit independently of packet size. Reduce `num_rays` if the launch itself is too large.

## How the two methods handle a coating

For incident power P, a surface absorbs P × A. Splitting follows both nonzero branches with powers P × R and P × T. Monte Carlo selects reflection with probability R / (R + T) and transmission otherwise. The selected branch carries P × (R + T). A fully absorbing surface ends the ray.

For example, when R = 0.01, T = 0.98 and A = 0.01, a unit-power split ray produces reflected and transmitted powers of 0.01 and 0.98. A sampled ray continues with power 0.99 and reflects with probability 0.01 / 0.99. Both methods therefore give the same expected reflected power. Splitting resolves weak paths even when a small Monte Carlo sample misses them entirely.

Use `stray_light(lens, rays, ...)` for an existing bundle, finite sources, or custom incident power. It preserves the supplied sample count and weights.

## Check a plane-parallel plate

```python
import torch

from deeplens import GeoLens, Ray
from deeplens.geometric_surface import Plane
from addons.deeplens_flare import stray_light

plate = GeoLens(device="cpu", dtype=torch.float64)
plate.surfaces = [Plane(5, 3, "n-bk7"), Plane(5, 2, "air")]
plate.astype(torch.float64)
plate.set_sensor((8.0, 4.0), (64, 32))

# One unit of incident power, on axis, 1 mm before the plate, at 550 nm.
ray = Ray(torch.tensor([[0., 0., -1.]], dtype=torch.float64), [[0., 0., 1.]], 0.55)
settings = dict(reflectance=[0.01, 0.01], max_reflections=2)
split = stray_light(plate, ray, **settings)
mc = stray_light(plate, ray, mode="monte_carlo", seed=42, repetitions=4096, **settings)
print(split.power_balance)
print(mc.uncertainty)
```

At normal incidence, splitting yields direct power `0.99² = 0.9801` and first-ghost power `0.99² × 0.01² = 0.00009801`. The ghost reflects at surface 1 and then surface 0. With no clipping, increasing the reflection cap gives a transmitted series converging to `0.9801 / (1 − 0.01²)`.

At this reflectance, 4,096 independent histories have about a 67% chance of seeing no first ghost. A zero Monte Carlo image alone cannot rule out stray light.

## Inspect an off-axis camera

```python
import torch
from deeplens import GeoLens
from addons.deeplens_flare import stray_light

lens = GeoLens(device="cpu", dtype=torch.float64)
lens.pupil_sampling = "uniform"
lens.read_lens("datasets/lenses/cellphone/cellphone68deg.json")
lens.set_sensor_res((128, 128))
rays = lens.sample_from_fov(0., 12., num_rays=1024, wvln=0.55)
rays.en.fill_(1 / rays.is_valid.numel())

options = dict(reflectance="fresnel", sensor_reflectance=0.05, max_reflections=2)
result = stray_light(lens, rays, **options)
sampled = stray_light(
    lens, rays, mode="monte_carlo", seed=42, repetitions=32, **options
)
print(result.power_balance.stray_to_direct_ratio)
for path in result.paths[:5]:
    print(path.kind, path.reflections, path.power, path.hits)
print(sampled.uncertainty.stray_se)
```

This example launches a collimated field at 12° across the entrance pupil. Each sample carries an equal fraction of one unit of power. The 5% sensor reflectance is illustrative. Adjust pixel sampling with `set_sensor_res` before tracing. For a source with known irradiance, assign each ray its share of power over the illuminated area, accounting for the sampling density and incidence angle.

The following example displays weak ghosts on a common logarithmic scale.

```python
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

peak = float(result.total.max())
if peak > 0:
    norm = LogNorm(vmin=peak * 1e-7, vmax=peak)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, title, power in zip(axes, ("Direct", "Stray", "Total"),
                                (result.direct, result.stray, result.total)):
        image = ax.imshow(power.cpu().numpy(), norm=norm)
        ax.set_title(title)
    fig.colorbar(image, ax=axes, label="Power per pixel")
    plt.show()
```

## Optical model

- Supply a forward `Ray` bundle at one wavelength in µm. Origins are global coordinates in mm, in object space before the first interface. The nominal sampler places collimated rays at z = −1 mm. For a concave or tilted front face, use `stray_light_field` or position the supplied rays ahead of the entire illuminated surface. The low-level tracer only advances supplied rays in free space and retains that distance for optical path diagnostics. Only valid, positive-power lanes contribute to incident power. The analysis leaves the input lens, rays and global random stream unchanged.
- Set `reflectance` to one reciprocal power fraction per surface or `"fresnel"` for bare unpolarized dielectrics. For constant coatings, `absorption` is an optional sequence of incident power fractions. The remainder transmits. Under total internal reflection the nonabsorbed fraction reflects. Both coating fractions must be zero at independent stops.
- At the sensor, `sensor_reflectance` returns power to the stack, `sensor_absorption` accounts for undetected losses, and the rest is detected. Both parameters default to zero. A reflected ray may return to the detector several times.
- Each ray carries a region between neighboring interfaces. Transmission crosses the boundary and reflection stays in the incident medium. Both boundaries are tested for forward intersections on the physical sag sheet. Stops clip on every visit. Refracting surfaces end at their clear apertures. A ray that misses both bounding faces of an internal region is blocked by the assumed black surround. Rays never skip a missed interface to enter another medium.
- The supported stack has strictly positive vertex spacings, circular or square plane, spherical or even-aspheric refractors, and separate aperture stops in air. Keep surfaces physically ordered across the illuminated region. A positive axial spacing alone does not guarantee edge clearance. For tilted and decentered surfaces the intersections use the local frame. Aspheres use a finite bracket scan followed by safeguarded refinement. Very tightly spaced roots, tangencies, overlapping surfaces and degenerate coincident interfaces require independent checks.
- There is no barrel or baffle geometry, bulk scattering, diffraction, polarization, interference or differentiation through the discrete paths. The model predicts power from the supplied launch. A pupil-only source excludes mechanical bypass light. For multiple wavelengths, run each wavelength separately and add power maps with the source spectral weights applied once.

## Results and uncertainty

`result.direct`, `result.stray` and `result.total` are absolute power per pixel, indexed by row and column, summed across the ray batch. Positive x points right and positive y points up. The left and bottom bounds are included. The right and top bounds are excluded. Divide by pixel area to obtain irradiance in power per mm². No map is normalized independently.

`result.paths` ranks detected contributions by power. An empty reflection tuple means direct light. Integer entries are zero-based surface indices. A tuple containing `"sensor"` identifies a sensor return. The remaining reflected paths are lens ghosts. `counts_by_order` counts detected histories, including every Monte Carlo repetition. Path power and maps average across repetitions.

`result.power_balance` tracks every terminal contribution. The incident power should equal direct detection, stray detection, absorption, blocking, escape into object space, detector misses, truncation and unresolved power combined. `residual` is the signed accounting error. `incomplete` flags any truncated or numerically unresolved power. A small residual does not imply convergence. Increase `max_reflections` (default 2) and `max_interactions` independently to check convergence. Sensor and total internal reflections count toward both limits. The default interaction budget is the number of surfaces plus one, multiplied by the reflection limit plus one. `stray_to_direct_ratio` is NaN when no direct power reaches the detector.

In Monte Carlo mode the interaction books absorption once and samples reflection with probability `R / (R + T)`. The selected ray carries the full surviving power `P × (R + T)`. This avoids double weighting. Each independent repetition traces the complete source. `direct_se` and `stray_se` estimate the standard error of total detected power across repetitions, conditional on the supplied pupil samples. They are unset for one repetition or a class with no hits. After zero stray hits, `zero_hit_upper95` bounds the mean event probability. It is not an upper power bound for unequal ray weights. Use multiple repetitions and inspect the hit count.

`chunk_size` bounds the launch histories per packet. Packets share a reflection signature and are expanded depth first. The number of possible paths still grows quickly with the reflection budget. Branch draws use Philox4x32-10 on the tracing device with a seed, a global history index across repetitions and an interaction depth. Each active history draws as needed, without a precomputed random table. For replay, use the same seed, launch order and physical settings. Seeds from the previous CPU random-table implementation select a different sequence. Outputs accumulate in float64 on the ray device. Apple MPS launches use a CPU copy for tracing and return CPU maps or diagnostic rays because MPS lacks float64. Floating-point reductions may differ slightly with chunking or device.

The convenience functions `ghost_paths(lens)`, `trace_path(lens, ray, reflectance=..., reflections=(1, 0))`, `sensor_power(lens, ray)` and `flare_image(lens, ray, reflectance=...)` expose two-reflection enumeration, prescribed ray hits, detector binning and direct/ghost maps respectively. A coherent input to `trace_path` retains optical path length for diagnostics. The power maps always add incoherently.

See the [dielectric reflection and transmission model](https://pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF) for the branching probabilities.
