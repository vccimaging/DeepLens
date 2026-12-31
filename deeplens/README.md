# `deeplens` Package Structure

This document outlines the file structure of the `deeplens` package.

## Top-Level

-   **`__init__.py`**: Package entry point. Exports `init_device()` and the public classes (`DeepObj`, `Material`, `Ray`, `ComplexWave`, propagation helpers, and all lens types).

-   **`base.py`**: Defines `DeepObj`, the base class providing `to(device)`, `astype(dtype)`, and `clone()` via tensor introspection.

-   **`config.py`**: Optics configuration constants (DEPTH, SPP_*, PSF_KS, WAVE_RGB, EPSILON, etc.).

-   **`loss.py`**: PSF-related loss functions for optical optimization.

-   **`utils.py`**: General-purpose utilities (image I/O, batch metrics like PSNR/SSIM, normalization, video creation, logging, seeding, and optics helpers such as `interp1d`, `grid_sample_xy`, `foc_dist_balanced`, `wave_rgb`, `diff_float`, `diff_quantize`).

## Lens Classes

-   **`lens.py`**: Base class `Lens` for all lens systems.
-   **`geolens.py`**: `GeoLens` — refractive lens systems (differentiable ray tracing).
-   **`diffraclens.py`**: `DiffractiveLens` — paraxial diffractive lens systems.
-   **`hybridlens.py`**: `HybridLens` — hybrid refractive-diffractive systems.
-   **`defocuslens.py`**: `DefocusLens` — defocus (circle-of-confusion) model.
-   **`psfnetlens.py`**: `PSFNetLens` — neural surrogate for PSF prediction.

## Subpackages

-   **`light/`**: Ray tracing and wave optics.
    -   `ray.py`: `Ray` class for geometric ray tracing.
    -   `wave.py`: `ComplexWave` and propagation methods (ASM, Fresnel, Fraunhofer, Rayleigh-Sommerfeld).

-   **`material/`**: Material properties and dispersion models (CDGM, SCHOTT, PLASTIC2022, MISC catalogs).

-   **`geometric_surface/`**: Geometric surfaces for refractive lenses (Spheric, Aspheric, Aperture, Plane, Cubic, Mirror, Prism, QType, Spiral, ThinLens).

-   **`diffractive_surface/`**: Diffractive optical elements and metasurfaces (Binary2, Fresnel, Grating, Pixel2D, Zernike, ThinLens).

-   **`phase_surface/`**: Phase-only surfaces (Binary2, Cubic, Fresnel, Grating, NURBS, Poly, QPhase, Zernike).

-   **`imgsim/`**: Image simulation.
    -   `monte_carlo.py`: `forward_integral()` for differentiable PSF accumulation.
    -   `psf.py`: PSF convolution variants (single, spatially-varying, depth-varying, per-pixel).

-   **[`analysis/`](analysis/)** contains numerical measurements for spot sizes, chief rays, MTF, PSF, distortion, vignetting, and pupil wavefronts.

-   **`geolens_pkg/`** binds these measurements to the existing `GeoLens` methods and handles reporting, optimization, I/O, rendering, and visualization.

-   **`surrogate/`**: Neural surrogate networks (MLP, MLPConv, Siren, ModulateSiren, PSFNetMLPConv).

## Nominal measurements

Use `lens.mtf_polychromatic()` and the other `GeoLens` methods as usual. You can also pass a lens directly to the functions in `deeplens.analysis`. For example, `spot.spot_radii(lens)` returns spot radii and throughput without printing a report.

```python
from deeplens.analysis import spot

rms_um, radius_um, throughput = spot.spot_radii(lens)
```

After changing the geometry of a lens copy, call `refresh_optics()` to update surface poses, focal length, pupils, and field of view while keeping design limits fixed. Use `post_computation()` to initialize the constraint presets as well.
