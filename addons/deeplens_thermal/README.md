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

## Exchange thermal data with Zemax and CODE V

Read and write thermal metadata explicitly with the add-on. The ordinary `GeoLens` readers and writers handle nominal geometry. Opening a prescription with `read_thermal` never runs a macro or applies expansion. It also works for unsupported geometry, private glasses and temperatures outside the simulation range.

```python
from addons.deeplens_thermal import (
    SurfaceTCE, ThermalConfig, ThermalData, read_thermal, update_thermal, write_thermal,
)
from deeplens import GeoLens

lens = GeoLens("datasets/lenses/singlet/example1.json")
zemax = ThermalData(
    temperature_c=20, pressure_atm=1, adjust_index=True,
    surface_tce=(SurfaceTCE(surface=2, cte_ppm_k=23.5),),
    configs=(ThermalConfig(1, 20, 1), ThermalConfig(2, 60, 1)),
)
write_thermal(lens, "singlet.zmx", zemax)
print(read_thermal("singlet.zmx").configs)

codev = ThermalData(
    temperature_c=22, pressure_atm=1, adjust_index=True,
    surface_temperature_c=60, surface_pressure_atm=0.75,
)
write_thermal(lens, "singlet.seq", codev)
update_thermal("singlet.seq", "cold.seq", surface_temperature_c=-10)
print(read_thermal("cold.seq"))
```

| Format | Python fields | Meaning |
| --- | --- | --- |
| Zemax `ENVD` | `temperature_c`, `pressure_atm`, `adjust_index` | Stored system environment and index adjustment flag |
| Zemax `TCED` | `surface_tce` | Expansion in ppm/K for the spacing following the numbered `SURF`. The first physical surface is 1. |
| Zemax `MNUM`, `TEMP`, `PRES` | `config_count`, `active_config`, `configs` | One-based configuration indices. The last temperature and pressure per configuration give its global settings. |
| CODE V `TEM`, `PRE`, `ATP` | `temperature_c`, `pressure_atm`, `adjust_index` | Reference air conditions and index adjustment flag |
| CODE V `TMS SA`, `PRS SA` | `surface_temperature_c`, `surface_pressure_atm` | Explicit numeric operating conditions for all surfaces |

Python pressures are in atmospheres. CODE V pressures use mmHg, with 760 mmHg per atmosphere. Missing values remain `None`. If CODE V mixes overrides, resets or zoom settings, both uniform surface fields stay unset and the ordered commands are available in `native_records`. Keep reference and operating temperatures distinct when moving between formats. See the [CODE V Prompting Guide mirror, Lens System Setup section, pp. 70–72](https://www.scribd.com/document/1068220453/CODE-V-Prompting-Guide-PromptingGuide) and the [OpticStudio environment settings](https://ansyshelp.ansys.com/public/views/secured/zemax/v26103/en/opticstudio_user_guide/OpticStudio_Help/topics/Environment.html).

**Existing vendor files.** Use `update_thermal(source, target)` for a byte-preserving copy, or pass keyword arguments to change existing scalar values in a simple template. Coupled configurations, scoped overrides and solve records remain on the original template. Inspect `native_records` for these commands in vendor units. The updater refuses changes that would leave stored pickups or scoped conditions inconsistent. [OpticStudio can assign several environments within a configuration](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v26101/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Defining_Multiple_Environments_within_a_Single_Configuration.html), so operand order matters.

**New exports.** Supply a nominal lens and explicit conditions. Zemax configuration rows are fixed values, with the active environment matching `ENVD`. They retain nominal dimensions. Use [Make Thermal](https://ansyshelp.ansys.com/public/views/secured/zemax/v26103/en/opticstudio_user_guide/OpticStudio_Help/topics/Make_Thermal.html) in OpticStudio for automatic geometry pickups. CODE V macro execution, zoom-dependent solves and binary ZOS or LEN files are outside this interface. To simulate a supported case in DeepLens, pass the desired operating temperature and pressure to `ThermalModel` using a verified reference prescription.
