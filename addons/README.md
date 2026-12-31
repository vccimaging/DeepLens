# Monte Carlo manufacturing tolerances

Use `addons.deeplens_tolerance` from the root of a DeepLens checkout. The add-on operates on independent copies of a nominal `GeoLens`. The core package can be installed and used on its own.

## Evaluate optical performance

```python
from deeplens import GeoLens
from addons.deeplens_tolerance import tolerancing_monte_carlo

lens = GeoLens("datasets/lenses/singlet/example1.json")
report = tolerancing_monte_carlo(
    lens,
    trials=32,
    seed=42,
    objective="mtf",
    mtf_freq=10.0,
    fov_points=[0.0, 0.5, 1.0],
    compensation="fixed_sensor",
    tolerance_params={"tilt_tole": 1.5},
    return_samples=True,
)
print(report["metric_nominal"], report["sample_mean"], report["sample_std"])
```

- `objective="mtf"` averages tangential and sagittal MTF over the requested fields. Supply `mtf_freq` in cycles/mm or `mtf_freq_nyquist` as a fraction of sensor Nyquist. The default is one quarter of Nyquist. The calculation combines complex OTFs across transmitted colors with the nominal F-number for diffraction. At finite object distances the general MTF chart can use working F-numbers.
- `objective="rms"` averages the polychromatic RMS spot radius in µm. Each field uses one centroid across all transmitted wavelengths.
- `fixed_sensor` keeps the nominal global sensor position. `refocus` minimizes the on-axis RMS spot radius about its own centroid at the wavelength closest to the primary. All three colors share this plane. A blocked or parallel trial fan falls back to the nominal focus. A finite optimum on or before the final surface fails refocus. A bounded sensor compensator also rejects an unresolved or unreachable optimum before applying the travel limit.
- Fields are fractions of the nominal half-field angle. The study recomputes a ray-traced angle once on a private copy with a uniform pupil, so random samples at load time cannot move the field grid. A field explicitly assigned with `set_fov` or `set_target_fov_fnum` stays fixed. The study's `pupil_sampling` setting controls the measurement rays independently. Repeated fields increase their weight in the mean. Opposite-side samples extend the signed MTF curves. Neither the additional mirrored samples nor an extra on-axis focus sample contributes to the mean.

Set `threshold` to a minimum MTF or maximum RMS to obtain `yield_fraction`. The threshold is inclusive. Every scored field must transmit at least one ray for the unit to pass. A blocked field keeps its numerical penalty in the samples, and the unit remains in the yield denominator. The main and orientation yields use only the requested fields. Weakest-field yields require transmission on both sides of the image. The report also contains individual orientations and signed MTF curves with separate weakest-field statistics. To apply your own acceptance policy, use `return_samples=True` or pass a measurement callback to the separate `run_monte_carlo` function. Use `plot_monte_carlo(report, path)` to draw a saved report that includes samples.

Each run reuses the nominal launch rays. Set `ray_seed` and `tolerance_seed` separately to vary one source of randomness at a time. Both inherit `seed` when supplied. Use `pupil_sampling="uniform"` on the analysis call for a deterministic pupil grid.

## Define manufacturing limits

Omitted parameters inherit `TOLERANCE_DEFAULTS`. A symmetric limit is twice the standard deviation of the underlying normal distribution. Out-of-range draws are resampled. Clear radius reduction is uniform between zero and the specified limit.

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `center_thick_tole` | 0.002 | Glass thickness in mm |
| `d_tole` | 0.002 | Internal air gap in mm |
| `decenter_tole` | 0.001 | Surface decenter in mm along each axis |
| `tilt_tole` | 2 | Surface tilt in arcminutes about each axis |
| `element_decenter_tole` | 0.001 | Element decenter in mm along each axis |
| `element_tilt_tole` | 2 | Element tilt in arcminutes about each axis |
| `mat2_n_tole` | 0.0005 | Additive refractive index error |
| `mat2_V_tole` | 0.8 | Abbe number change in percent |
| `r_tole` | 0 | Clear aperture radius reduction in mm |
| `c_tole` | 0 | Curvature change in inverse mm |
| `k_tole` | 0 | Conic constant change |

To isolate one source of error, start with `dict.fromkeys(TOLERANCE_DEFAULTS, 0.0)` and set only the desired limits. Use `tolerance_elements(lens.surfaces)` to find rigid groups. A cemented stack through its return to air is one element. Per-element overrides such as `{"elements": [{"surface": 0, "center_thick_tole": 0.01}]}` use the zero-based index of the first face. They apply to the group and its following internal air gap.

Element tilt uses nominal vertex offsets and omits second-order axial shifts. Phase surfaces stay nominal. Abbe errors scale dispersion around the d line at 0.5876 µm, which the glass must support. Inspect `applied_tolerances` and `ignored_tolerances` in the report.

## Use custom measurements

```python
from addons.deeplens_tolerance import Tolerance, run_monte_carlo

result = run_monte_carlo(
    lens,
    [Tolerance(0, "d_next_mm", 0.02)],
    measure=lambda case: {"efl_mm": case.efl},
    limits={"efl_mm": (0.99 * lens.efl, 1.01 * lens.efl)},
    trials=32,
    seed=42,
)
print(result.yield_fraction)
```

Explicit `Tolerance` objects take **standard deviations** for normal or uniform draws. An integer selects a surface. A tuple of contiguous indices selects an element for rigid motion about the first vertex. A shared group name reuses the standardized random draw. Use `sensitivity` for individual ±1σ readings and `SensorCompensator` for bounded refocus.

Keep fields, wavelengths, and limits fixed across trials. The optical report summarizes valid measurements and counts invalid trials against threshold yield. Fully blocked fields score zero MTF or the sensor radius in µm for RMS. The custom callback can mark missing measurements with nonfinite values.

Optical yield alone cannot establish mechanical clearance. The built-in study lists pre-existing intersections in `nominal_overlaps`. It checks for new overlaps at sampled positions on coaxial refractors. Tilted or independently decentered elements need a separate mechanical check.
