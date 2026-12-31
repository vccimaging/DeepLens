# Thermal analysis for GeoLens

Use `addons.deeplens_thermal` from the root of a DeepLens checkout. Start with an air-spaced or cemented prescription at **20 °C and 1 atm**. Each case is an independent `GeoLens` with refreshed focal length, pupils and field of view. The original prescription, design constraints and sampling settings stay intact. Each returned case uses uniform pupil sampling. Apple MPS inputs use CPU copies for double-precision calculations. Thermal cases and Zemax references requested on MPS therefore reside on CPU. The input lens stays on its original device.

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

## MTF over image height

```python
curves = model.sweep_mtf(
    lens, [-10, 20, 60],
    freq_lpmm=[10, 25],
    relative_fov=[0, 0.5, 0.9],
    spp=2048,
)
for row in curves:
    print(row.temperature_c, row.image_height_mm, row.tan, row.sag)
    print(row.field_valid, row.on_sensor)
```

The input fields are fractions of the reference half-field. Their physical angles and nominal primary-wavelength centroid radii stay fixed for every case. `actual_height_mm` tracks where those centroids land as the lens changes. `on_sensor` compares them to the sensor image-circle radius. A full-field centroid can lie just outside that radius even at reference temperature because the nominal field estimate uses a different sampling density.

`tan` and `sag` are arrays indexed by field and frequency in cycles/mm. A lost positive-weight color, nonfinite result or poor pupil fit invalidates the field and returns NaN for both orientations. A measurable MTF can still fall outside the sensor. Check both masks. The default is the core geometric polychromatic MTF at infinity. Specify `wavelengths_um`, `weights` and `method="diffraction"` to change the spectrum and use the pupil-based fit. Use a dense pupil for diffraction. `refocus=True` moves the sensor to the primary best focus separately at each temperature.

## Manufacturing yield across temperatures

```python
from addons.deeplens_thermal import run_thermal_monte_carlo
from addons.deeplens_tolerance import Tolerance

study = run_thermal_monte_carlo(
    lens, [Tolerance(0, "d_next_mm", sigma=0.002)],
    model=model, temperatures_c=[0, 20, 50],
    freq_lpmm=[10, 25], relative_fov=[0, 0.5, 0.85],
    min_mtf=0.1, trials=8, seed=42,
)
print(study.yield_by_temperature, study.yield_fraction)
```

Supply either explicit tolerances or `tolerance_params` using the [manufacturing limit dictionary](../README.md). Each unit receives a single error draw and, optionally, one factory adjustment by `compensator` at the reference state. All temperatures use that same unit, the same field directions and the same inclusive MTF floor. Every requested field, frequency, temperature and orientation must pass. Invalid cases remain in the denominator. `minimum_mtf[unit, temperature]` gives the tangential and sagittal minima. `failures`, `passed`, `errors` and `sensor_shift_mm` retain trial diagnostics.

By default a centroid outside the image circle fails the unit. Set `require_on_sensor=False` only for an optical-plane study. Known nominal surface overlaps require separate mechanical review. With the dictionary interface, `allow_nominal_overlaps=True` explicitly accepts those pairs for optical comparisons and lists them in `nominal_overlaps`. Clearance screening cannot certify mechanical fit, especially for tilted elements. The rim model requires centered circular contacts. The study rejects a nonzero tilt or decenter on either end of a rim spacer or on a rim-mounted sensor anchor before tracing. This includes per-element overrides and the default motion limits in the manufacturing dictionary. Set `tilt_tole`, `decenter_tole`, `element_tilt_tole` and `element_decenter_tole` to zero for affected elements or use compatible mounting constraints. Other surfaces may still move. Factory compensation uses the refreshed manufactured pupil with deterministic uniform sampling.

### Apply a single error

Create a manufacturing trial first. Pass that trial to `apply` or `sweep` for every temperature, keeping any optical acceptance limits fixed across trials.

```python
from addons.deeplens_tolerance import Tolerance, perturb

trial = perturb(lens, [Tolerance(0, "d_next_mm", sigma=0.002)], [0.001])
trial_hot = model.apply(trial, temperature_c=60)
```

The trial supplies the starting geometry and dispersion, including melt deviations. Each sweep measures shifts from that trial's own reference focus. Always restart from the reference trial for a new temperature. Save the original prescription, trial errors and thermal settings together. Exporting a thermally changed material under the original catalog name is blocked.

## Cemented groups and air spacers

Each glass thickness follows that glass's coefficient of thermal expansion (CTE). At a cemented interface, the glass **after** the face determines the curvature, aspheric coefficients and clear radius. At a glass-to-air exit the preceding glass controls the face. For a cemented doublet with glasses A and B, the three faces therefore use A, B and B. This follows the [OpticStudio curvature convention](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v252/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Radius_of_Curvature_CRVT_Values.html). It ignores adhesive thickness and stress.

Use a numeric `mount_cte_ppm_k` to set the expansion of the entire first-vertex-to-sensor distance. The default of zero keeps that distance fixed. The last air gap absorbs the difference. Set `mount_cte_ppm_k=None` to let each spacing, including the last gap, determine the sensor position.

```python
from addons.deeplens_thermal import Assembly, ThermalModel
from deeplens import GeoLens

lens = GeoLens("datasets/lenses/singlet/example1.json")
assembly = Assembly(
    mount_cte_ppm_k=None,
    gap_cte_ppm_k=((1, 23.5),),
    gap_model="rim_clamped",
)
hot = ThermalModel(assembly).apply(lens, 60)
```

Python overrides are pairs of a **zero-based surface index** and a value. The example sets the air gap following the second surface to 23.5 ppm/K. Other air gaps use `spacer_cte_ppm_k`. A final gap override requires the independent spacing mode.

| `gap_model` | How the center spacing is calculated |
| --- | --- |
| `"vertex"` (default) | Scale the distance between vertices directly. |
| `"rim_clamped"` | Expand the spacer axially and radially. Limit its contact points to the expanded mechanical radii. |
| `"rim_moving"` | Use the spacer's full radial expansion. This reproduces older ZMX configurations that evaluate sag beyond the expanded lens rim. |

The rim modes assume centered, untilted circular surfaces. Each end of the spacer starts at its own surface's mechanical radius. Supply `mechanical_radii_mm=((index, radius_mm), ...)` when the physical radii differ from the clear radii. The sensor is flat. Even a spacer with zero CTE can change the vertex gap as the contacting surfaces change shape. See the [OpticStudio edge thickness model](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Thickness_THIC_Values.html).

### Barrel seats and sensor mounts

```python
from addons.deeplens_thermal import BarrelGroup, SensorMount

housing = Assembly.from_groups(
    [BarrelGroup(1, 6, 23, "front_datum"), BarrelGroup(7, 12, 11, "rear_datum")],
    spacer_cte_ppm_k=15,
    sensor_mount=SensorMount(16, anchor_surface=6),
)
```

The example indices refer to the bundled 68° cellphone lens and the CTEs are illustrative. Each group spans complete elements in an inclusive zero-based range. Ordered groups cannot overlap or split cemented elements. `stacked` applies the group CTE to its internal spacers. `front_datum` and `rear_datum` set the pitch between corresponding vertices of adjacent elements, so glass expansion changes the intervening air gap. Spacings between groups use the ordinary gap settings.

A sensor mount expands the distance from its chosen vertex or rim and follows that anchor as the upstream stack moves. Use `anchor_contact="rim"` for a rim seat. When gaps use vertex spacing, only the selected rim anchor accepts a mechanical radius. The sensor mount replaces the overall mount coefficient and controls the final gap. Conflicting constraints and negative spacings raise errors.

### Optical plastics and measured grades

`get_thermal_material("okp4")` returns the active material's CTE, thermal coefficients and source. The add-on uses validated 20 °C records from PLASTIC2022 and selected MISC plastics, including COC and polycarbonate. It rejects incomplete records and incompatible reference temperatures.

The bundled PMMA entry contains placeholder thermal coefficients. Its default is a **generic estimate** of 70 ppm/K and a relative index slope of −1.2 × 10⁻⁴/K from [Kasarov, Kasarova and Sultanova, Table 2](https://bcc.bas.bg/BCC_Volumes/Volume_54_Special_B1_2022/bcc-54-b1-kasarov-58-63-0466.pdf#page=3). A warning flags this approximation. Applying the d-line slope to all wavelengths and outside 0–50 °C is an extrapolation. Verify a particular grade before using the predictions for acceptance.

Supply a mapping in `Assembly(material_overrides=...)` keyed by material name. Each value is a `ThermalMaterialData` with `cte_ppm_k`, `source`, and exactly one of `dn_dt` (relative index slope at 1 atm) or `td` (seven AGF terms referenced to 20 °C). Overrides retain the nominal dispersion curve and sampled melt deviations.

### Recover a reference saved at another temperature

```python
from addons.deeplens_thermal import load_zmx_reference

reference = load_zmx_reference("lens.zmx", gap_model="rim_moving")
model = ThermalModel(reference.assembly, allow_extrapolation=True)
hot = model.apply(reference.lens, 100)
print(reference.source_config, reference.reference_config)
```

The loader creates a new float64 reference lens. `reference.data` retains the original environment. For a hot sequential MM prescription it requires a unique stored 20 °C, 1 atm configuration, identifies the active configuration by matching the header and checks the active geometry before restoring the nominal curvatures, thicknesses and semi-diameters. The supported recovery subset uses circular standard surfaces, fixed glass identities and explicit stored numeric values. Unknown configuration operands, changes of glass, ambiguous environments and missing or stale dimensions raise errors. No vendor solve runs. A simple reference prescription needs no configuration table.

### Use thermal spacings from a Zemax prescription

```python
import torch
from addons.deeplens_thermal import Assembly, ThermalModel, read_thermal
from deeplens import GeoLens

path = "reference.zmx"
data = read_thermal(path)
lens = GeoLens(device="cpu", dtype=torch.float64, extended_formats=True)
lens.read_lens_zmx(path)
assembly = Assembly.from_thermal_data(data, lens, gap_model="rim_moving")
model = ThermalModel(assembly, allow_extrapolation=True)
hot = model.apply(lens, temperature_c=100)
```

The factory maps one-based `TCED` records to the corresponding air spacings and uses independent gaps. The default contact model for this factory is `rim_clamped`. It requires a matching lens in file surface order and an explicit 20 °C, 1 atm header. For a lens saved hot, first obtain the reference geometry. Changing the header alone would heat the same geometry twice. The factory does not execute pickups or select a configuration.

`allow_extrapolation=True` extends the upper limit to 100 °C using the same linear expansion coefficient and thermal index polynomial. Use this option for numerical comparisons. Verify material coefficients with the manufacturer before relying on extrapolated optical results. See the [OpticStudio TCE definition](https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v251/en/OpticStudio_User_Guide/OpticStudio_Help/topics/TCE.html).

## Model and limits

- By default, use a uniform temperature from −30 to 70 °C and absolute dry-air pressure in atm. Zero pressure models vacuum. Pressure changes refractive index only. Wavelengths in system air must be within 0.365–1.014 µm and map into the glass's dispersion range.
- Supported elements have plane, spherical or even-aspheric faces. Separate aperture stops are supported. Catalog materials require valid expansion and thermal index data or a specified material model. Unsupported glasses and missing coefficients raise errors.
- The first vertex stays fixed. The last air gap must stay positive. The spacer and mount coefficients default to zero and use ppm/K.
- Lateral alignment, tilt, stop openings and sensor dimensions stay fixed. This model omits stress, temperature gradients and elastic deformation. Check edge clearances and available sensor travel separately.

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
