# Thermal analysis for GeoLens

Use `addons.deeplens_thermal` from the root of a DeepLens checkout. Start with an air-spaced prescription at **20 °C and 1 atm**. Each case is an independent `GeoLens` with refreshed focal length, pupils and field of view. The original prescription, design constraints and sampling settings stay intact. Each returned case uses uniform pupil sampling.

## Measure focus and spot radius

```python
import torch

from addons.deeplens_thermal import Assembly, ThermalModel
from deeplens import GeoLens

lens = GeoLens("datasets/lenses/singlet/example1.json", dtype=torch.float64)
model = ThermalModel(
    assembly=Assembly(spacer_cte_ppm_k=11, mount_cte_ppm_k=23),
    pressure_atm=1.0,
)
results = model.sweep(lens, [-10, 20, 60], refocus=True)
for row in results:
    print(row.temperature_c, row.focus_shift_mm, row.fixed_rms_mm, row.rms_mm)

hot = model.apply(lens, temperature_c=60)
print(hot.efl, hot.d_sensor)
```

The sweep traces an on-axis object at infinity at the lens's primary wavelength. Each case uses a deterministic uniform pupil with 2,048 requested rays. The fit minimizes the RMS radius about the transmitted rays' own centroid. A focus inside the optical system raises an error. The fit also rejects direction spreads within a few rounding steps of a parallel fan. Use float64 for very weak optical power.

| Result | Meaning |
| --- | --- |
| `temperature_c` | System temperature in °C, in the order requested |
| `focus_shift_mm` | Best-focus position minus best focus at 20 °C and 1 atm |
| `adjustment_mm` | Signed travel from the mounted sensor to best focus when refocusing, otherwise zero |
| `fixed_rms_mm` | RMS spot radius at the mounted sensor, including mount expansion |
| `rms_mm` | RMS spot radius after the requested adjustment, equal to `fixed_rms_mm` by default |

A positive adjustment moves the sensor farther from the first vertex. A lens with residual defocus at 20 °C can have zero focus shift and a nonzero adjustment. To reproduce the refocused 60 °C case above, run `hot.d_sensor += results[-1].adjustment_mm` and `hot.refresh_optics()` before further analysis. Travel is unconstrained.

## Combine manufacturing and temperature

Create a manufacturing trial first. Pass that trial to `apply` or `sweep` for every temperature, keeping any optical acceptance limits fixed across trials.

```python
from addons.deeplens_tolerance import Tolerance, perturb

trial = perturb(lens, [Tolerance(0, "d_next_mm", sigma=0.002)], [0.001])
trial_hot = model.apply(trial, temperature_c=60)
```

The trial supplies the starting geometry and dispersion, including melt deviations. Each sweep measures shifts from that trial's own reference focus. Always restart from the reference trial for a new temperature. Save the original prescription, trial errors and thermal settings together. Exporting a thermally changed material under the original catalog name is blocked.

## Model and limits

- Use a uniform temperature from −30 to 70 °C and absolute dry-air pressure in atm. Zero pressure models vacuum. Pressure changes refractive index only. Wavelengths in system air must be within 0.365–1.014 µm and map into the glass's dispersion range.
- Supported elements have plane, spherical or even-aspheric faces with air between elements. Separate aperture stops are supported. The bundled SCHOTT and CDGM glasses must have valid expansion and thermal index data at the reference temperature. Unsupported glasses, cemented interfaces and missing coefficients raise errors.
- The first vertex stays fixed. Each glass expands isotropically, including center thickness, clear radii and surface sag. The spacer coefficient scales internal air gaps. The mount coefficient scales the full first-vertex-to-sensor distance. The last air gap absorbs the difference and must stay positive. Both coefficients default to zero and use ppm/K.
- Lateral alignment, tilt, stop openings and sensor dimensions stay fixed. This model omits stress, temperature gradients and mechanical contact. Check edge clearances and available sensor travel separately.

The implementation reads the first expansion coefficient and thermal polynomial from the [AGF ED and TD fields](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/The_AGF_BGF_File_Formats.html). It converts ambient wavelengths to reference air, applies the change in absolute glass index and converts back to the system-air index following the [OpticStudio thermal model and BK7 worked example](https://optics.ansys.com/hc/en-us/articles/42661799783443-How-OpticStudio-calculates-refractive-index-at-arbitrary-temperatures-and-pressures).
