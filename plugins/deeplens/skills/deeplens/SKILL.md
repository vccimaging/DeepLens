---
name: deeplens
description: Design, optimize, and analyze refractive lens systems (camera, phone, objective, eyepiece, and other centered sequential lenses) with the DeepLens Python library (differentiable ray tracing). Use when the user wants to optimize or refine a lens, design a lens from targets (focal length, FoV, F-number), convert Zemax .zmx or Code V .seq files, or report aberrations, spot diagrams, spot size, MTF, PSF, or layouts for a lens file.
---

# DeepLens lens design and analysis

DeepLens is a PyTorch lens simulator. A `GeoLens` loads a lens file, traces
rays, reports optical metrics, and optimizes its own surfaces by gradient
descent. Use the library from Python; use the `deeplens` MCP tools only for
quick read-only analysis.

## 1. Check feasibility, then pick the path

DeepLens simulates centered, sequential refractive lenses with spherical,
even-aspheric, plane, and aperture surfaces: focal length, F-number, FoV,
spots, PSF, MTF, distortion, vignetting, layouts, and gradient optimization.
It does not do afocal systems (telescopes, beam expanders), diverging lenses as
imaging systems, curved mirrors (only flat fold mirrors exist), tilted,
decentered, off-axis, or freeform systems,
illumination or non-imaging design (sources, detectors, irradiance), Gaussian
beams, interferometers, spectrometer gratings, wavefront PV or Zernike
reports, Seidel coefficients, ray-fan or OPD plots, mapping targets other
than f tan(theta) and f theta (distortion is measured against the lens's
`projection`, rectilinear by default), surfaces held
fixed during optimization (`optimize` moves every surface), tolerancing, or
patent search. If the request
needs one of these, say so in your first lines, do the part DeepLens can do
(for example the centered refractive part, or the properties of the open
lens), and stop. Every number you report must come from DeepLens: do not
write your own ray tracer, optimizer, or evaluator to fill a gap. Aberration
types inferred from spots and MTF are fine if you say they are inferred.


| Task | Use |
| --- | --- |
| Quick look: properties, layout, spot (and spot diagram), PSF and PSF map, MTF, distortion and lateral colour, refocus trade-off of an existing file | MCP tools `inspect_lens`, `plot_layout`, `analyze_spots`, `compute_psf`, `plot_psf_map`, `compute_mtf`, `compute_mtf_fields`, `compute_distortion`, `compare_refocus`, if connected |
| Design a lens to a spec (targets and limits) | The design loop, section 5 |
| Start from a prescription you write or transcribe (infrared, immersion, windows, prisms, a paper's lens) | Python, recipe E |
| One optimization run: refine a lens, or one round of the loop | Python, recipe A, on a GPU |
| Analysis report: spot diagrams, spot size by region, MTF, PSF | Python, recipe B |
| Convert `.zmx`/`.seq` to DeepLens JSON, or back | Python, recipe C (or `inspect_lens`, which saves native JSON) |
| Check a design against its targets and bounds | Python, recipe D |
| Anything else | Python, using the API in section 6 |

The MCP tools take `lens_path` (`.json`, `.zmx`, or `.seq`): relative to the
project directory, or an absolute path inside it or a temporary directory, so
they can analyze copies you save in a scratch folder. Omitted, it is the
project's only top-level lens file (or `lens.json`). They never optimize or
modify lenses. Read each
result's `warnings`: they say when the file lacked sensor size or resolution
and DeepLens assumed one, which changes every pixel-based number. Quote BFL,
total track, Nyquist, diffraction cutoff, Airy radius, and MTF at a frequency
from the result fields (`inspect_lens`; `compute_mtf` `at_frequencies`, which
takes `frequencies_cycles_per_mm`), never from a plot or by hand. If a tool
cannot load a file, its error names the reason; for more detail, load the file
in Python with `GeoLens(filename=...)`. If the tools are missing, the
server is not installed or not on the client's PATH. Install it with
`uv tool install --python 3.12 'deeplens-core[mcp]'`; if the client still
cannot start it, register the absolute path, e.g.
`claude mcp add --scope user deeplens -- "$(uv tool dir --bin)/deeplens-mcp"`.

To say which aberrations dominate, measure before naming them. First check
focus: `inspect_lens` `focus` gives the sensor's offset from best focus at the
analysis object distance (the criterion `refocus()` uses) and the depth of
focus. Beyond it, results include defocus, but refocusing can sharpen some
fields and blur others. Before attributing blur to either, or recommending a
refocus, call MCP `compare_refocus` (in Python, measure a copy after
`lens.refocus(foc_dist=...)` the same way): it lists every spot and MTF value
that gets worse, which you report with the gains, and saves the refocused
copy for the other tools. Never refocus by editing a file's header. MCP
`compute_mtf_fields` gives MTF at several fields and every RGB wavelength in
one call. On axis, if one wavelength is much sharper, the blur is mainly axial
colour, not spherical aberration or defocus, which soften all wavelengths
alike. At 0.7 and 1.0 relative field, compare tangential and sagittal MTF: a
split means astigmatism or field curvature. Measure
distortion and lateral colour with MCP `compute_distortion` (or
`lens.calc_distortion_radial()` and `lens.calc_lateral_color()`): recentered
PSFs cannot show lateral colour, and spot radii mix it into the blur. Say the
type is inferred from these measurements. Label every number with the lens
state it came from (the file as saved, or a refocused or edited copy) and its
wavelength and field; keep the two states in separate tables and never present
a copy's numbers as the saved lens's. Each MCP result's `lens_state` gives
the file it measured and the sensor's offset from best focus (near 0 for a
refocused copy). Distortion against the ideal height and lateral colour move with
the sensor too: `compute_distortion` states both the file as saved and the
lens refocused for infinity in its summary, so quote each number under its
state. For a statement across
fields, wavelengths or frequencies ("every field is under X", "peaks at 0.5
field"), quote `compute_mtf_fields` or `analyze_spots` `bounds`, or the
`compute_distortion` ranges, which give the extremes and where they occur,
rather than scanning rows. Count
elements with `inspect_lens` or `plot_layout` (`element_count`), not
from the layout image, and recompute the diffraction cutoff and Airy radius
for any other F-number you discuss; both scale with it.

## 2. Environment

Check first: `python -c "import deeplens, torch; print(deeplens.__file__, torch.cuda.is_available())"`.

- DeepLens needs Python 3.12. Install with `pip install deeplens-core`, or
  inside a DeepLens checkout with `pip install -e .`.
- The pip package has no example lenses; this skill bundles 14 in
  `examples/` (more in the repository's `datasets/lenses/`). `GeoLens()` uses
  CUDA when available, otherwise CPU.

**Optimization runs on a CUDA GPU.** Recipe A stops if none is available. One
`optimize` iteration of a cellphone lens takes about 0.9 s on an A100,
including the periodic checkpoints (2,000 iterations take about 30 minutes),
and about 4 s on a laptop CPU. Use `--device cpu` only for a smoke test of at
most 20 iterations, and say so. Without a local GPU, tell the user and offer to
run on their GPU machine. Analysis (recipe B and the MCP tools) runs fine on
CPU.

**Without a GPU, or when nobody can answer you** (a headless or autonomous
run), do not run longer optimizations on CPU. For a design request, deliver:
the spec as you understood it, a starting point (from the closest example
lens, recipe A, or `create_lens`), recipe D's check of it, and the exact
recipe A command to run on a GPU. Then stop. State assumptions instead of
asking. Get the start in one or two commands: `start_from_example.py`, or a
prescription you write by hand (recipe E: the JSON format, surface types,
materials and an infrared example are there) prepared with
`start_from_example.py --start`. This skill documents everything a start
needs, so do not read the DeepLens source for a design brief, and do not
write your own tracer, solver, or optimizer. The file you deliver must be
the one recipe D last checked: after any hand edit, run `--start` and the
check again, and quote the numbers from that check. `optimize_lens.py`
refuses CPU runs longer than 20 iterations; a smoke test does not improve a
design. If
about 15 tool calls pass without a deliverable, deliver what you have and
say what is missing.

## 3. Conventions

- Lengths are mm. Library wavelengths are **µm** (`0.587`); MCP tools take nm.
- `lens.obj_depth` is negative: an object 1 m away is `-1000.0`. Use
  `float("inf")` for infinity where a method takes `depth`. MCP tools default
  to the lens file's object distance (often DeepLens's 20 m default); pass
  `object_distance_mm=1e9` for an object at infinity.
- Header fields in a lens file (`foclen`, `fnum`, `info`, `d_sensor`,
  `(sensor_size)`) are notes from when it was saved and can be wrong; loading
  ignores them and recomputes. Report properties from `inspect_lens` or a
  loaded `GeoLens`, never from the file text. To move the sensor, change the
  last surface's `d_next` or call `refocus`.
- `lens.rfov` is the half-diagonal field of view in **radians**;
  `lens.r_sensor` is the half-diagonal sensor size in mm.
- A relative field is the object angle over the half-diagonal FoV: 0 is on
  axis and 1 the full field at the sensor corner. MCP `compute_mtf`
  `relative_field`, `analyze_spots` fields, recipe D's `field` rows, and
  `lens.draw_mtf` use it; `lens.relative_field_to_sensor_y(r)` converts it to
  a PSF point. Normalized sensor coordinates `x, y` (PSF points, MCP
  `field_xy`) are different: they lie in [-1, 1] and `y = 1` is the sensor
  half-height, not the corner. Results give each field's object angle; name
  fields by angle.
- `lens.foclen` (mm), `lens.fnum`, and `lens.rfov` are recomputed from the
  surfaces by `post_computation()`. Change them with `set_fnum`,
  `set_target_fov_fnum`, or `refocus`, not by assignment.
- After changing surfaces by hand, call `lens.post_computation()`.
- Set the wavelength band with `GeoLens(..., primary_wvln=..., wvln_rgb=[r, g,
  b])` in µm (0.1-10 µm). A glass used outside its valid range raises
  `ValueError` (unknown names suggest close catalog names); visible glasses
  stop near 2.5 µm, so for infrared use `germanium`, `silicon`, `znse`,
  `caf2`, or `sapphire`. `water` stops at 0.7 µm; `h2o` covers 0.18-1.13 µm.
- Finite conjugates: set `obj_depth` (negative mm) and call
  `refocus(foc_dist=obj_depth)`; analysis and `optimize` then use that object
  distance. No loss term targets magnification or NA; measure magnification
  from traced image heights and report it.
- A medium other than air before the image (immersion): set the last
  surface's `mat2` to it (for example `h2o`), so the sensor sits in it.
  `foclen` is then the image-side focal length n' times the EFL, and `fnum`
  is `foclen` over the entrance pupil diameter, so the image-side NA is about
  n' / (2 `fnum`).
- File type is chosen by extension: `GeoLens(filename="x.json" | "x.zmx" | "x.seq")`;
  add `ray_aiming=True` for a wide-angle lens with a small stop (else its FoV shrinks);
  MCP accepts `ray_aiming`. The optimization, analysis and design-check scripts
  accept `--ray-aiming`. Aiming applies to collimated bundles, including
  geometric PSFs and MTF at infinity. Finite object points use point-source rays.

## 4. Recipes

Recipes A, B, and D are scripts in `scripts/` next to this file; below,
`$SKILL_DIR` is this skill's directory (Claude Code prints it as the skill's
base directory). Run them from the user's project, in the background for
optimization, and keep their output directories. Copy one into the project
only when it needs changes. Snippets for other steps are inline.

### A. Optimize a lens

Start from an existing lens file. To design from targets, first start from
the closest example lens bundled with the skill (`examples/`: Cooke triplet,
phone 6P plastic aspheres, and camera primes from 16 to 100 mm).
`scripts/start_from_example.py` ranks them by field of view and F-number,
scales the best one to the target focal length, sets the F-number, the
wavelengths (`--wvln-rgb`, `--primary-wvln`, in µm), and the sensor for the
target field, refocuses, and writes `start.json` with its spot sizes and
notes (for example an F-number the example cannot reach). Scaling supports
Aperture, Spheric, Aspheric and Plane surfaces. The script checks the scaled
focal length and rejects unsupported types such as ThinLens. `--list` shows the
ranking; `--pick NAME` takes another example:

Run: `python "$SKILL_DIR/scripts/start_from_example.py" --foclen 9 --fov 40 --fnum 4 --out results/start`.

For a system none of the examples is (infrared, immersion, a window or
prism block, a relay, a prescription from a paper), write it by hand (recipe
E) and prepare it with `--start FILE`. When no example is close (misfit above
about 1) and you have no prescription, create a starting point with flat
surfaces and random visible glasses instead (its focal length starts far
from the target; optimization brings it in):

```python
from deeplens.geolens_pkg import create_lens

# fov is the full diagonal FoV in degrees; bfl and thickness are in mm.
create_lens(
    foclen=6.1, fov=85.0, fnum=1.9, bfl=0.97, thickness=7.3,
    surf_list=[["Aperture"], ["Aspheric", "Aspheric"], ["Aspheric", "Aspheric"],
               ["Aspheric", "Aspheric"], ["Aspheric", "Aspheric"]],
    save_dir="results/start",
)  # writes results/start/starting_point_*.json and a layout PNG
```

Then optimize with `scripts/optimize_lens.py`; pass `--fov` and `--fnum` to
hold those targets. It saves `final_lens.json` and plots in the output
directory and prints before/after spot RMS per field, f, F#, FoV, and the
bounds it used (`--constraint NAME=VALUE`, section 5; `--lr-scale`;
`--optim-mat` also optimizes glasses; `--device cpu` for a smoke test).


Run: `python -u "$SKILL_DIR/scripts/optimize_lens.py" lens.json results/opt-01 --iterations 2000 --fov 85 --fnum 1.9 --constraint ttl_max=7.3 > results/opt-01.txt 2>&1`.
`after_um` is measured at the lens's own final FoV, which can be narrower than
the target; grade against the targets with recipe D. `optimize` warms the learning rate up
over its first 100 iterations, then decays it on a cosine schedule. Expect:

- From flat surfaces, a focusing lens that misses its targets: in a
  5,000-iteration test the focal length ended 15% long (F/# 15% high, FoV 6%
  narrow), because only `distortion_max` (section 5) ties the focal length to
  the target. Report it as a starting design.
- Refining a good lens can make it worse (a test run traded a sharper axis
  for a 7x worse edge). Check `iter<N>.json` checkpoints early, stop a run
  that gets worse, and return the best checkpoint, or the input.

### B. Analyze a lens

`scripts/analyze_lens.py` reports spot diagrams, spot size by field and by
sensor region (center, edge midpoints, corners, worst), MTF curves with values
at 1/4 and 1/2 of the sensor Nyquist frequency, and PSF maps, as PNGs plus a
JSON summary. Use `mtf_fields` to look up the angle in degrees for each
`mtf_tan_sag` row. Field 1.0 is the half-diagonal angle used in the plot.


Run: `python "$SKILL_DIR/scripts/analyze_lens.py" lens.json results/analysis-01`, and show the
user the PNGs along with the numbers.

### C. Convert formats

```python
from deeplens import GeoLens

lens = GeoLens(filename="design.zmx")
lens.write_lens_json("design.json")   # also write_lens_zmx(...) / write_lens_seq(...)
```

Unsupported Zemax surface types (for example `PARAXIAL`) raise
`NotImplementedError`; report that rather than editing the file.

### D. Check a design against its targets

`scripts/check_design.py` grades at the target field angles, not the lens's
own FoV: actual f, F#, FoV, TTL, BFL and their % errors, violated bound groups,
spot RMS (um and pixels) and throughput at 0, 0.5, and 1.0 field, maximum
distortion, edge chief-ray angle, the sensor's offset from best focus, and
with `--mtf-freq` the MTF at that frequency (null past the sensor Nyquist),
per RGB wavelength and with diffraction (`mtf_worst_with_diffraction`).
The top-level diffraction limit is the on-axis reference. At finite distances
read the limit for each field in `mtf_fields`. Supported lenses use the working
F-number at each field and wavelength.
Treat a null measurement as unavailable. If any required RGB field is missing,
the worst MTF is null. If `distortion_complete` is false, report
`missing_distortion_angles_deg` and describe `max_abs_measured_distortion_pct`
as a partial result. The full-field maximum remains null.
Geometric MTF ignores diffraction: judge an MTF spec by the with-diffraction
values here or MCP `*_with_diffraction`, never by geometric MTF alone.
It measures for an object at infinity unless `--object-distance MM` is given,
while MCP tools default to the file's distance (often 20 m), so pass
`object_distance_mm=1e9` when comparing. Add `--ray-aiming` for a wide-angle
lens with a small stop. Pass the same `--constraint` values as the run.


Run: `python "$SKILL_DIR/scripts/check_design.py" results/opt-01/final_lens.json --foclen 6.1 --fov 85 --fnum 1.9 --constraint ttl_max=7.3`.
It also works on any `iter<N>.json` checkpoint. Bound terms:
`loss_clearance` is a minimum (gap, thickness, BFL, TTL) not met,
`loss_envelope` a maximum exceeded, `loss_profile` a surface too curved or
steep (`sag2diam_max`, `surf_angle_max`), `loss_cra` the chief-ray angle, and
`loss_ray_bend` a ray bending too hard at one surface.

### E. Write a prescription by hand

A lens JSON lists surfaces in order from the object. Each has `type`, `r`
(semi-diameter), `d_next` (axial distance to the next surface; the last
surface's `d_next` is the distance to the sensor), and `mat2` (the medium
after it). `Spheric` takes `roc` (radius of curvature, signed, 0 for flat) or
`c` (curvature); `Aspheric` adds conic `k` and `ai` = [a4, a6, ...] with
`"use_ai2": false`; `Plane` is a flat surface (windows, filters, cover glass,
a prism unfolded as a glass block); `Aperture` is the stop (no `mat2`).
Materials are catalog names (`known_material_names()` in
`deeplens.material.materials` lists them; for example `n-bk7`, `h-k9l`,
`silicon`, `germanium`, `znse`, `caf2`, `sapphire`, `h2o`) or a model glass
`"n/V"` such as `"1.5168/64.17"`. Top level: `primary_wvln` and `wvln_rgb`
in µm, `obj_depth` (negative mm), `r_sensor` (half-diagonal, mm) and
`sensor_res`. Header fields such as `foclen` are optional notes. This
mid-wave infrared example (sapphire window, stop, silicon and germanium
lenses, one asphere) loads as f = 99.3 mm, F/3.97; its semi-diameters leave
room to open the stop to about F/2.5. Give every surface an `r` large enough
for the F-number and field you will ask for, since rays outside it are
clipped:

```json
{
  "info": "MWIR Si/Ge doublet behind a sapphire window, written by hand",
  "primary_wvln": 4.0,
  "wvln_rgb": [5.0, 4.0, 3.0],
  "obj_depth": -1e8,
  "r_sensor": 6.0,
  "sensor_res": [640, 512],
  "surfaces": [
    {"type": "Plane", "r": 26.0, "d_next": 2.0, "mat2": "sapphire"},
    {"type": "Plane", "r": 26.0, "d_next": 5.0, "mat2": "air"},
    {"type": "Aperture", "r": 12.5, "d_next": 2.0},
    {"type": "Spheric", "r": 24.0, "roc": 80.0, "d_next": 5.0, "mat2": "silicon"},
    {"type": "Aspheric", "r": 24.0, "roc": 200.0, "k": 0.0, "ai": [0.0, 0.0],
     "use_ai2": false, "d_next": 3.0, "mat2": "air"},
    {"type": "Spheric", "r": 23.0, "roc": 300.0, "d_next": 3.0, "mat2": "germanium"},
    {"type": "Spheric", "r": 23.0, "roc": 150.0, "d_next": 87.3, "mat2": "air"}
  ]
}
```

Save it, check it with `inspect_lens`, then prepare it for the targets (scale
to f, set F#, wavelengths and sensor, refocus) and grade it:

Run: `python "$SKILL_DIR/scripts/start_from_example.py" --start mwir.json --foclen 60 --fov 12 --fnum 2.5 --wvln-rgb 5.0 4.0 3.0 --primary-wvln 4.0 --out results/start`, then recipe D on `results/start/start.json`.

## 5. Design loop

Designing to a spec is a loop: identify the constraints, set the bounds, run,
check, then loosen a bound or change the lens, and repeat.

1. **Identify the constraints with the user**, and write them to
   `design_log.md` in the project before the first run:
   - targets: focal length, full diagonal FoV, F-number, sensor half-diagonal
     and pixel size, object distance;
   - limits: total track length (TTL), back focal length (BFL), chief-ray
     angle, element count, surface types, materials;
   - acceptance: tolerance on f, F#, and FoV (for example ±2%), spot RMS in
     pixels at 0, 0.5, and 1.0 of the target field, minimum edge throughput;
   - which limits are flexible. Loosen only those; ask before loosening any
     other, and never loosen a manufacturing minimum (thickness, air gap) on
     your own.
2. **Start** from an existing lens near the targets: the user's, or the
   closest bundled example (recipe A, `start_from_example.py`). Otherwise use
   `create_lens` with the fewest elements and simplest surfaces the spec
   allows.
3. **Set the bounds.** Map the limits onto the knobs below with recipe A's
   `--constraint name=value`. Only these bounds are configurable; the loss
   weights are fixed inside `optimize`. Defaults come from a preset chosen by
   sensor size (cellphone if the sensor half-diagonal is under 12 mm, camera
   otherwise). In Python set them with `lens.init_constraints({name: value})`;
   they then persist through `post_computation()`, `refocus` and prescription
   reloads. Set `distortion_max` to a positive fraction. A zero limit cannot
   normalize the optimization loss. A preset
   maximum the loaded lens already exceeds (for example a 12 mm BFL against
   the cellphone 5 mm cap) is widened to fit it, with a printed note and
   `lens.widened_constraints`; minimums are never loosened.
4. **Run** recipe A on a GPU, 1,000-5,000 iterations, from the best lens so
   far.
5. **Check** with recipe D. A run whose loss was still falling at the end has
   not converged; a flat run that misses the acceptance criteria needs a
   change.
6. **Change one thing** from the table below, then go back to step 4.
7. **Stop** when the acceptance criteria pass, or after 4 rounds (about
   30-75 GPU minutes each), and report the best round. Log every round in
   `design_log.md`: what changed, the command, and recipe D's output.

| Knob | Cellphone / camera default | Bounds |
| --- | --- | --- |
| `air_center_min`, `air_edge_min` | 0.05 / 0.1 | Minimum air gap on axis, at the edge [mm] |
| `air_center_max`, `air_edge_max` | 5 / 100 | Maximum air gap [mm] |
| `thick_center_min` | 0.25 / 2.0 | Minimum glass thickness on axis [mm] |
| `thick_edge_min` | 0.25 / 1.0 | Minimum glass thickness at the edge [mm] |
| `thick_center_max`, `thick_edge_max` | 5 / 20 | Maximum glass thickness [mm] |
| `bfl_min`, `bfl_max` | 0.8, 5 / 5, 100 | Back focal length [mm] |
| `ttl_min`, `ttl_max` | 0, 50 / 0, 300 | Total track length, first vertex to sensor [mm] |
| `sag2diam_max` | 0.5 | Surface sag over diameter |
| `surf_angle_max` | 45 | Surface slope [deg] |
| `chief_ray_angle_max` | 45 | Chief-ray angle at the sensor [deg] |
| `bend_angle_max` | 30 | Ray bend at one surface [deg] |
| `distortion_max` | 0.10 / 0.02 | Image-height error against the target pinhole image; the only bound that holds the focal length to its target |

| Recipe D shows | Change |
| --- | --- |
| Loss still falling at the end of the run | Continue from `final_lens.json` with more iterations |
| Spot RMS grew, or the lens collapsed | Restart from the best checkpoint with `--lr-scale 0.1` |
| f, F#, or FoV off target | Tighten `distortion_max`; it also limits real distortion. In one trial, 0.10 to 0.02 cut a +16.5% focal-length error to +4.2% in one round. Check that `ttl_max` and `bfl_min` leave room for the focal length |
| A bound term above 0 | That bound fights the design: loosen it if it is flexible, otherwise give it room (more length, another element). Bounds are soft: in the trial, `ttl_max=7.3` held a 10.6 mm lens to 8.6 mm over two rounds, never to 7.3 |
| Edge throughput falls while the edge spot shrinks | The optimizer is vignetting the edge field: the spot loss counts only surviving rays, and no term protects throughput. Return the best checkpoint that meets the throughput minimum, and tell the user |
| Targets met and bounds satisfied, but spots too large | Add freedom: make a surface aspheric, add an element, or use `--optim-mat` |

To change the lens between rounds:

```python
"""Change a lens between rounds: make a surface aspheric, or add an element."""

import os

from deeplens import GeoLens
from deeplens.geometric_surface import Aspheric, Spheric

lens = GeoLens(filename="results/round1/final_lens.json")
print([(i, type(s).__name__, s.mat2.get_name()) for i, s in enumerate(lens.surfaces)])

# Spheric -> Aspheric at surface i: same shape, conic 0, a4..a10 = 0.
i = 2
s = lens.surfaces[i]
lens.surfaces[i] = Aspheric(
    r=s.r, d_next=s.d_next.item(), c=s.c.item(), k=0.0, ai=[0.0] * 4,
    mat2=s.mat2.get_name(),
)

# Add a flat element in the air gap after surface j (its mat2 must be air),
# taking its thickness from that gap so the total length is unchanged.
j = 4
gap, r = lens.surfaces[j].d_next.item(), lens.surfaces[j].r
lens.surfaces[j].d_next.data.fill_(0.2 * gap)
lens.surfaces[j + 1:j + 1] = [
    Spheric(c=0.0, r=r, d_next=0.4 * gap, mat2="h-k9l"),
    Spheric(c=0.0, r=r, d_next=0.4 * gap, mat2="air"),
]

lens.to(lens.device)  # new surfaces are created on the CPU
lens.astype(lens.dtype)
lens.post_computation()
os.makedirs("results/round2", exist_ok=True)
lens.write_lens_json("results/round2/start.json")
```

Then run recipe A on `results/round2/start.json` with the same targets and
constraints. When editing a lens JSON by hand instead, give a new aspheric
surface `"use_ai2": false`, or its first `ai` value is read as the
2nd-order coefficient.

## 6. Useful API

| Call | Result |
| --- | --- |
| `lens.analysis(save_name, full_eval=True)` | Layout, spot, MTF, distortion, vignetting PNGs with that prefix |
| `lens.psf(points=[x, y, depth], wvln=0.587, ks=64)` | PSF array summing to 1; `model="coherent"` for wave optics |
| `lens.rms_map(num_grid, depth, wvln)` | Single-wavelength RMS map [mm] and centroids |
| `lens.calc_distortion_radial()` | Radial distortion values |
| `lens.calc_lateral_color()` | Chief-ray height at each RGB wavelength minus the primary's [mm], per field |
| `lens.refocus(foc_dist=-1000.0)` | Moves the sensor to focus at that depth |
| `lens.set_fnum(2.0)` | Resizes the stop to reach the F-number |
| `lens.write_lens_json / write_lens_zmx / write_lens_seq(path)` | Save |

Read the docstrings (`help(GeoLens.optimize)`) for anything else.

## 7. Monitor and report

- `optimize` writes `iter<N>.json` and `iter<N>.png` into `result_dir` every
  `test_per_iter` iterations; its `output.log` holds only the settings. Run
  scripts with `python -u` and read the loss terms from the redirected output
  (`tail -c 400 results/opt-01.txt | tr '\r' '\n' | tail -1`). Grade
  checkpoints with recipe D instead of waiting blind, and stop a run that gets
  worse.
- Compare before and after with the same settings (fields, depth, rays),
  field by field: a run can improve one field and worsen another. A field with
  `throughput` 0 lost all its rays: its radius of 0 is not a perfect spot.
  If the result is worse, say so and keep the input lens as the answer.
- Check the design against the targets: `foclen`, `fnum`, full FoV, total
  length, and the layout plot for overlapping or knife-edge elements.
- Report the saved lens path, the iteration count and device, and the numbers.
- Never overwrite the user's input lens; write new files.
