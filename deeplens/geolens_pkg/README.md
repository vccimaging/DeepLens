# GeoLens design guide

The examples use millimetres for positions and lens spacings, micrometres for wavelengths, and cycles/mm for spatial frequencies. Run the examples in order from the repository root. The sampler and projection belong to a lens. Per-call overrides leave those settings unchanged.

## Inspect a phone lens

```python
import math
import torch
from deeplens import GeoLens

file = "datasets/lenses/cellphone/cellphone68deg.json"
lens = GeoLens(file, dtype=torch.float64, pupil_sampling="uniform")
cone = lens.working_f_number([0.0, 12.0, 24.0], depth=math.inf)
print(cone["working_f_number"], cone["pupil_fraction"])

for method in ("geometric", "diffraction"):
    data = lens.mtf_polychromatic(
        relative_fov_list=[0.0, 0.5, 0.9],
        method=method,
        freq=[0.0, 25.0, 50.0, 100.0],
        spp=16384,
    )
    print(method, data["tan"], data["sag"], data["field_fit_ok"])
```

* The default pupil sampler is `"random"`. The `"uniform"` sampler shares an equal-weight polar grid across fields, or equal-area cell centers for a square stop. It consumes no random samples. Pass `pupil_sampling=` to a single ray-sampling call to override the lens. The separate `ray_aiming` option controls collimated chief-ray offsets.
* `working_f_number` aims a chief ray and four marginal rays at the physical stop on a copy with the other clear apertures open. It uses the image-space refractive index and reports tangential and sagittal results separately. A fraction below one means the reported value was extrapolated from a smaller pupil. A fraction of zero and NaN indicate a failed measurement. This method requires a centered supported lens and a circular stop. The nominal `lens.fnum` remains unchanged.
* Relative fields are fractions of the traced half-diagonal angle. Both MTF methods combine complex transfer functions before taking magnitudes. Geometric analysis applies each wavelength's circular-pupil diffraction limit. Diffraction analysis fits the unwrapped exit-pupil wavefront and evaluates its autocorrelation. It uses double precision for tracing and CPU NumPy for the fit. Check `field_wavelengths_fitted` and `field_fit_ok` before interpreting weak or clipped fields. Supply `wvln_list` and matching nonnegative `weights` for a weighted spectrum. Use `draw_mtf_polychromatic` to save a curve plot.

## Evaluate an oblique point

```python
lens.set_sensor_res((5000, 5000))
point = [0.98, 0.64, -20000.0]
field = lens.psf(point, model="raywave", ks=31, spp=65536, return_field=True)
intensity = field.abs().square()
print(intensity.shape, intensity.sum().item())
```

The ray-wave model removes the chief-ray tilt before gridding the exit pupil. It propagates the residual spectrum into a local window and restores the relative phase. Use a float64 lens. A finite `ks` chooses the high-angle algorithm and `ps` sets the patch pixel pitch in mm. For a full grid, `ks=None` uses the existing coherent propagation path, with its original sampling limits. Increase the number of rays and compare against `model="huygens"` when checking a new prescription.

For rectangular PSF maps the grid tuple is **(width, height)**, while tensor dimensions use height first. The example below doubles each grid dimension and returns a packed tensor.

```python
from deeplens.imgsim import interp_psf_map

kernels = torch.ones(3, 4, 1, 5, 5) / 25
packed = interp_psf_map(kernels, grid_old=(4, 3), grid_new=(8, 6))
assert packed.shape == (1, 30, 40)
```

## Choose the projection and wavelength band

```python
from deeplens.geolens_pkg import create_lens

nir = create_lens(
    foclen=20.0, fov=48.0, fnum=3.0, bfl=4.0,
    design_wavelengths=[0.94, 0.85, 0.78],
    projection="ftheta", pupil_sampling="uniform", save_dir=None,
)
print(nir.primary_wvln, nir.r_sensor)
reference = lens.distortion_ftan(projection="ftheta", num_points=11, num_grid=9)
print(reference["max_pct"])
```

The default F-Tan mapping uses `h = f tan(θ)`. F-Theta uses `h = f θ`, with θ in radians, and accepts up to 89° half field. The mapping applies to radial image height across both axes. It affects ideal coordinates, field targets, distortion and image generation. Use `set_projection()` on an existing design. The actual intersection geometry is unchanged. The `imgh` argument to `create_lens` is the sensor **radius**.

Use `design_wavelengths=[0.248, 0.266]` for a UV starter or a single wavelength for monochromatic work. The middle entry is the reference unless `primary_wvln` is supplied. `set_design_wavelengths()` checks the current glasses before changing bands. Design analyses use the full band. Three-channel rendering uses its long, reference and short wavelengths. Construction selects glasses that cover the requested wavelengths and checks fused silica and other UV glasses when needed. The visible n/V relaxation is disabled outside 0.38 to 0.78 µm and for tabulated glasses. A random starting lens still needs optimization.

## Select an objective or solver

```python
design = GeoLens(file, pupil_sampling="uniform")
history = design.optimize_lm(
    iterations=2, num_ring=3, num_arm=1, spp=64,
    image_quality_loss="mtf", mtf_freqs=[50.0, 100.0, 150.0],
    jacobian_chunk_size=128,
)
print(history[0], history[max(history)])
```

`optimize_lm` uses **expanded least squares**. RMS supplies an x and a y residual for every wavelength, field and ray about a common polychromatic centroid. MTF adds two phase residuals for every frequency and ray. Three wavelengths, three fields and 64 rays give 1,152 RMS rows. With the default RMS term and three MTF frequencies the same sampling gives 4,608 image rows, before regularization. A clipped sample retains its row positions.

Forward-mode differentiation runs in blocks of variables. `jacobian_chunk_size` controls the width of each block. Larger blocks reduce the number of traces and can require more memory. The solver builds the full Jacobian before the float64 QR and damped least-squares solve. Trial rays stay fixed. A step must lower merit, keep at least 95% of the initial valid samples in each field and color, and avoid introducing overlap into an initially clear lens. Each history entry includes acceptance, damping, trial count and matrix dimensions. A zero rate freezes its variable group. Use `optim_surf_range` to restrict surfaces.

The original Adam RMS workflow remains the default. For a differentiable image objective use `optimize(image_quality_loss=...)` with `"mtf"`, `"mtf_pupil"` or `"wavefront"`. Example settings for a short gradient run follow.

```python
for objective in ("mtf", "mtf_pupil", "wavefront"):
    design = GeoLens(file, pupil_sampling="uniform")
    options = {} if objective == "wavefront" else {"mtf_freqs": [25.0, 50.0]}
    trajectory = design.optimize(
        image_quality_loss=objective, iterations=2, shape_control=False,
        num_ring=3, num_arm=1, spp=512, num_pupil=32,
        lrs=[1e-5, 1e-6, 1e-5, 1e-6], **options,
    )
    print(objective, trajectory)
```

Only RMS and geometric MTF are LM objectives. The pupil MTF and wavefront losses use a shared primary chief-ray reference, so a clipped primary chief makes that field unavailable. Direct differentiable calls are `loss_mtf()`, `loss_mtf_from_rays()`, `loss_mtf_pupil()` and `loss_wavefront_rms()`. Increase pupil resolution until a measurement is stable. A lower objective alone does not establish field coverage or manufacturability.

## Exchange prescriptions

Use `GeoLens(filename, extended_formats=True)` to request unit conversion, file wavelength selection, Code V curvature mode and explicit same-medium clear apertures. The default keeps the existing strict millimetre and radius-mode checks. JSON stores the projection and design wavelengths. Sequential export refuses an explicit band whose independent primary wavelength cannot be represented without changing the band.

| Format | Supported additions and limits |
|---|---|
| Zemax | Air-only PARAXIAL, even XOSPHERE, QED_TYPE in the Qcon basis through r¹⁸, and planar BINARY_2 through r¹². Existing XASPHERE support remains. Extended length units include cm, inch and metre. |
| Code V | Radius and curvature input, supported inch and centimetre conversions, explicit same-medium clear apertures and rotational DIF DOE on a plane in mm. |
| Both | A changed native Binary2 order is retained. Unsupported curved DOE substrates, nonzero odd XOSPHERE terms and unrepresentable data are refused. |

The library also provides surface layouts, spot diagrams, vignetting, ray-based image rendering and 3D visualization in the neighboring `vis`, `eval`, `render` and `vis3d` modules.
