---
name: deeplens
description: Design, optimize, and analyze refractive lens systems (camera, phone, objective, eyepiece, and other centered sequential lenses) with the DeepLens Python library (differentiable ray tracing). Use when the user wants to optimize or refine a lens, design a lens from targets (focal length, FoV, F-number), convert Zemax .zmx or Code V .seq files, or report spot diagrams, spot size, MTF, PSF, or layouts for a lens file.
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
imaging systems, tilted, decentered, off-axis, or freeform systems,
illumination or non-imaging design (sources, detectors, irradiance), Gaussian
beams, interferometers, spectrometer gratings, wavefront PV or Zernike
reports, Seidel coefficients, tolerancing, or patent search. If the request
needs one of these, say so in your first lines, do the part DeepLens can do
(for example the centered refractive part, or the properties of the open
lens), and stop. Every number you report must come from DeepLens: do not
write your own ray tracer, optimizer, or evaluator to fill a gap. Aberration
types inferred from spots and MTF are fine if you say they are inferred.


| Task | Use |
| --- | --- |
| Quick look: properties, layout, spot, PSF, MTF of an existing file | MCP tools `inspect_lens`, `plot_layout`, `analyze_spots`, `compute_psf`, `compute_mtf`, if connected |
| Design a lens to a spec (targets and limits) | The design loop, section 5 |
| One optimization run: refine a lens, or one round of the loop | Python, recipe A, on a GPU |
| Analysis report: spot diagrams, spot size by region, MTF, PSF | Python, recipe B |
| Convert `.zmx`/`.seq` to DeepLens JSON, or back | Python, recipe C (or `inspect_lens`, which saves native JSON) |
| Check a design against its targets and bounds | Python, recipe D |
| Anything else | Python, using the API in section 6 |

The MCP tools take `lens_path`, a path relative to the project directory
(`.json`, `.zmx`, or `.seq`), and never optimize or modify lenses. Read each
result's `warnings`: they say when the file lacked sensor size or resolution
and DeepLens assumed one, which changes every pixel-based number. If a tool
cannot load a file, its error names the reason; for more detail, load the file
in Python with `GeoLens(filename=...)`. If the tools are missing, the
server is not installed or not on the client's PATH. Install it with
`uv tool install --python 3.12 'deeplens-core[mcp]'`; if the client still
cannot start it, register the absolute path, e.g.
`claude mcp add --scope user deeplens -- "$(uv tool dir --bin)/deeplens-mcp"`.

## 2. Environment

Check first: `python -c "import deeplens, torch; print(deeplens.__file__, torch.cuda.is_available())"`.

- DeepLens needs Python 3.12. Install with `pip install deeplens-core`, or
  inside a DeepLens checkout with `pip install -e .`.
- Example lenses live in the repository (`datasets/lenses/`), not the pip
  package. `GeoLens()` uses CUDA when available, otherwise CPU.

**Optimization runs on a CUDA GPU.** Recipe A stops if none is available. One
`optimize` iteration of a cellphone lens takes about 0.9 s on an A100,
including the periodic checkpoints (2,000 iterations take about 30 minutes),
and about 4 s on a laptop CPU. Use `--device cpu` only for a smoke test of at
most 20 iterations, and say so. Without a local GPU, tell the user and offer to
run on their GPU machine. Analysis (recipe B and the MCP tools) runs fine on
CPU.

**Without a GPU, or when nobody can answer you** (a headless or autonomous
run), do not run longer optimizations on CPU. For a design request, deliver:
the spec as you understood it, a `create_lens` starting point, recipe D's
check of it, and the exact recipe A command to run on a GPU. Then stop. Use
the recipes and `help()`; read the DeepLens source only when a recipe fails.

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
- Normalized sensor coordinates `x, y` lie in [-1, 1]; `y = 1` is the sensor
  half-height, not the corner. PSF points and MTF relative fields use them.
- `lens.foclen` (mm), `lens.fnum`, and `lens.rfov` are recomputed from the
  surfaces by `post_computation()`. Change them with `set_fnum`,
  `set_target_fov_fnum`, or `refocus`, not by assignment.
- After changing surfaces by hand, call `lens.post_computation()`.
- File type is chosen by extension: `GeoLens(filename="x.json" | "x.zmx" | "x.seq")`;
  add `ray_aiming=True` for a wide-angle lens with a small stop (else its FoV shrinks).

## 4. Recipes

Write the script into the user's project (not into the DeepLens package), run
it in the background, and keep its output directory.

### A. Optimize a lens

Start from an existing lens file. To design from targets, first create a
starting point with flat surfaces and random glasses:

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

Then optimize; pass `--fov` and `--fnum` to hold those targets:

```python
"""Optimize a lens with DeepLens on a GPU and report before/after spot size."""

import argparse
import json
import math

import torch

from deeplens import GeoLens
from deeplens.utils import set_seed

# Design bounds that optimize() reads (section 5).
KNOBS = (
    "air_center_min", "air_edge_min", "air_center_max", "air_edge_max",
    "thick_center_min", "thick_edge_min", "thick_center_max", "thick_edge_max",
    "bfl_min", "bfl_max", "ttl_min", "ttl_max", "sag2diam_max", "surf_angle_max",
    "chief_ray_angle_max", "bend_angle_max", "distortion_max",
)

parser = argparse.ArgumentParser()
parser.add_argument("lens")
parser.add_argument("out")
parser.add_argument("--iterations", type=int, default=1000)
parser.add_argument("--fov", type=float, help="target full diagonal FoV [deg]")
parser.add_argument("--fnum", type=float, help="target F-number")
parser.add_argument("--constraint", action="append", default=[], metavar="NAME=VALUE",
                    help="override a design bound, e.g. ttl_max=7.3; repeatable")
parser.add_argument("--lr-scale", type=float, default=1.0, help="multiply all learning rates")
parser.add_argument("--optim-mat", action="store_true", help="also optimize glasses")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
if (args.fov is None) != (args.fnum is None):
    parser.error("pass both --fov and --fnum, or neither")
overrides = {}
for item in args.constraint:
    name, _, value = item.partition("=")
    if name not in KNOBS:
        parser.error(f"unknown constraint {name!r}; use one of: {', '.join(KNOBS)}")
    overrides[name] = float(value)
if args.device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU found: run lens optimization on a GPU machine.")

set_seed(0)
lens = GeoLens(filename=args.lens, device=args.device)
before = lens.analysis_spot(num_field=3)
if args.fov is not None:
    lens.set_target_fov_fnum(rfov=math.radians(args.fov / 2), fnum=args.fnum)

# post_computation() resets the bounds, so set them last, right before optimize.
for name, value in overrides.items():
    setattr(lens, name, value)
for surf in lens.surfaces:
    surf.bend_angle_max = lens.bend_angle_max  # refraction reads it per surface
constraints = {name: getattr(lens, name) for name in KNOBS}

# lrs are learning rates for [thickness, curvature, conic, aspheric] parameters.
lens.optimize(
    lrs=[lr * args.lr_scale for lr in (1e-3, 1e-3, 1e-3, 1e-4)],
    iterations=args.iterations,
    test_per_iter=max(args.iterations // 20, 1),
    shape_control=True,
    optim_mat=args.optim_mat,
    result_dir=args.out,
)
lens.prune_surf()
if args.optim_mat:
    lens.match_materials()  # snap optimized index/Abbe values to catalog glasses
lens.post_computation()
lens.write_lens_json(f"{args.out}/final_lens.json")
lens.analysis(save_name=f"{args.out}/final_lens", full_eval=True)
after = lens.analysis_spot(num_field=3)
print(json.dumps({
    "before_um": before,
    "after_um": after,
    "foclen_mm": float(lens.foclen),
    "fnum": float(lens.fnum),
    "full_fov_deg": math.degrees(2 * float(lens.rfov)),
    "constraints": constraints,
}, indent=2))
```

Run: `python -u optimize_lens.py lens.json results/opt-01 --iterations 2000 --fov 85 --fnum 1.9 --constraint ttl_max=7.3 > results/opt-01.txt 2>&1`.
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

Spot diagrams, spot size by field and by sensor region, MTF, and PSF:

```python
"""Report spot diagrams, spot size by region, MTF, and PSF for one lens."""

import json
import os
import sys

import numpy as np
import torch

from deeplens import GeoLens

torch.set_grad_enabled(False)
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
lens = GeoLens(filename=src)
depth = lens.obj_depth  # object distance [mm], negative; set it for close objects

lens.draw_layout(f"{out}/layout.png", depth=depth)

# Spot diagrams: a radial slice of fields, and a 5x5 grid over the sensor.
lens.draw_spot_radial(f"{out}/spot_radial.png", num_fov=5, depth=depth)
lens.draw_spot_map(f"{out}/spot_map.png", num_grid=5, depth=depth)

# Spot size by field angle, axis to full diagonal field, RGB pooled [um].
fields = lens.analysis_spot(num_field=5, depth=depth)

# Spot size by sensor region: 9x9 polychromatic RMS map about the green
# centroid [um]. Corner cells sit at about 94% of the sensor corner.
rms = (lens.rms_map_rgb(num_grid=9, depth=depth) ** 2).mean(0).sqrt() * 1000
rms = rms.cpu().numpy()
np.save(f"{out}/rms_map_um.npy", rms)
regions = {
    "center": rms[4, 4],
    "edge_midpoints": rms[[4, 4, 0, 8], [0, 8, 4, 4]].mean(),
    "corners": rms[[0, 0, 8, 8], [0, 8, 0, 8]].mean(),
    "worst": rms.max(),
}

# MTF: RGB tangential/sagittal curves at relative fields along sensor y,
# plus primary-wavelength values at fractions of the sensor Nyquist frequency.
rel_fields = [0.0, 0.5, 0.7, 1.0]
lens.draw_mtf(f"{out}/mtf.png", relative_fov_list=rel_fields, depth_list=[depth])
nyquist = 0.5 / lens.pixel_size  # cycles/mm
mtf = {}
for rel in rel_fields:
    psf = lens.psf(points=[0.0, -rel, depth], ks=128, recenter=True)
    freq, tan, sag = lens.psf2mtf(psf, pixel_size=lens.pixel_size)
    mtf[f"y{rel}"] = {
        f"{f:.0f}_cyc_per_mm": [round(float(np.interp(f, freq, c)), 3) for c in (tan, sag)]
        for f in (nyquist / 4, nyquist / 2)
    }

# PSF: RGB PSFs from center to corner, and a 5x5 map over the sensor.
lens.draw_psf_radial(M=5, depth=depth, ks=64, save_name=f"{out}/psf_radial.png")
lens.draw_psf_map(grid=(5, 5), ks=64, depth=depth, save_name=f"{out}/psf_map.png")

print(json.dumps({
    "foclen_mm": float(lens.foclen),
    "fnum": float(lens.fnum),
    "full_fov_deg": float(np.degrees(2 * float(lens.rfov))),
    "spot_by_field_um": fields,
    "rms_by_region_um": {k: round(float(v), 3) for k, v in regions.items()},
    "mtf_tan_sag": mtf,
}, indent=2))
```

Run: `python analyze_lens.py lens.json results/analysis-01`, and show the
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

Grades at the target field angles, not the lens's own FoV, and reports which
bounds the design violates. Pass the same `--constraint` values as the run.

```python
"""Check a lens against design targets at the target field angles."""

import argparse
import json
import math

import torch

from deeplens import GeoLens

parser = argparse.ArgumentParser()
parser.add_argument("lens")
parser.add_argument("--foclen", type=float, required=True, help="target [mm]")
parser.add_argument("--fov", type=float, required=True, help="target full diagonal FoV [deg]")
parser.add_argument("--fnum", type=float, required=True)
parser.add_argument("--constraint", action="append", default=[], metavar="NAME=VALUE")
args = parser.parse_args()

torch.set_grad_enabled(False)
lens = GeoLens(filename=args.lens)
actual = {
    "foclen_mm": float(lens.foclen),
    "fnum": float(lens.fnum),
    "full_fov_deg": math.degrees(2 * float(lens.rfov)),
    "ttl_mm": float(lens.d_sensor),
    "bfl_mm": float(lens.surfaces[-1].d_next),
}
error_pct = {
    "foclen": 100 * (actual["foclen_mm"] / args.foclen - 1),
    "fnum": 100 * (actual["fnum"] / args.fnum - 1),
    "fov": 100 * (actual["full_fov_deg"] / args.fov - 1),
}

for item in args.constraint:
    name, _, value = item.partition("=")
    setattr(lens, name, float(value))
for surf in lens.surfaces:
    surf.bend_angle_max = lens.bend_angle_max
lens.rfov = math.radians(args.fov / 2)  # grade at the target field
_, terms = lens.loss_reg()  # a term above 0 names a violated group of bounds
spots = lens.analysis_spot(num_field=3)
pixel_um = lens.pixel_size * 1000

print(json.dumps({
    "actual": actual,
    "error_pct": {k: round(v, 2) for k, v in error_pct.items()},
    "bound_terms": terms,
    "spot_at_target_fields": {
        field: {"rms_um": v["rms"], "rms_px": round(v["rms"] / pixel_um, 2),
                "throughput": v["throughput"]}
        for field, v in spots.items()
    },
}, indent=2))
```

Run: `python check_design.py results/opt-01/final_lens.json --foclen 6.1 --fov 85 --fnum 1.9 --constraint ttl_max=7.3`.
It also works on any `iter<N>.json` checkpoint. Bound terms:
`loss_clearance` is a minimum (gap, thickness, BFL, TTL) not met,
`loss_envelope` a maximum exceeded, `loss_profile` a surface too curved or
steep (`sag2diam_max`, `surf_angle_max`), `loss_cra` the chief-ray angle, and
`loss_ray_bend` a ray bending too hard at one surface.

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
2. **Start** from an existing lens near the targets, or from `create_lens`
   with the fewest elements and simplest surfaces the spec allows.
3. **Set the bounds.** Map the limits onto the knobs below with recipe A's
   `--constraint name=value`. Only these bounds are configurable; the loss
   weights are fixed inside `optimize`. Defaults come from a preset chosen by
   sensor size (cellphone if the sensor half-diagonal is under 12 mm, camera
   otherwise), and `post_computation()` resets them, so set them after
   loading and after any `refocus` or lens edit.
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
