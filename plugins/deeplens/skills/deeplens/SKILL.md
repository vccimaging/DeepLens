---
name: deeplens
description: Design, optimize, and analyze refractive camera lenses with the DeepLens Python library (differentiable ray tracing). Use when the user wants to optimize or refine a lens, design a lens from targets (focal length, FoV, F-number), convert Zemax .zmx or Code V .seq files, or report spot diagrams, spot size, MTF, PSF, or layouts for a lens file.
---

# DeepLens lens design and analysis

DeepLens is a PyTorch lens simulator. A `GeoLens` loads a lens file, traces
rays, reports optical metrics, and optimizes its own surfaces by gradient
descent. Use the library from Python; use the `deeplens` MCP tools only for
quick read-only analysis.

## 1. Pick the path

| Task | Use |
| --- | --- |
| Quick look: properties, layout, spot, PSF, MTF of an existing file | MCP tools `inspect_lens`, `plot_layout`, `analyze_spots`, `compute_psf`, `compute_mtf`, if connected |
| Optimize: refine an existing lens, or design one from targets | Python, recipe A, on a GPU |
| Analysis report: spot diagrams, spot size by region, MTF, PSF | Python, recipe B |
| Convert `.zmx`/`.seq` to DeepLens JSON, or back | Python, recipe C (or `inspect_lens`, which saves native JSON) |
| Anything else | Python, using the API in section 5 |

The MCP tools never optimize or modify lenses. If they are missing, the
server is not installed or not on the client's PATH. Install it with
`uv tool install --python 3.12 'deeplens-core[mcp]'`; if the client still
cannot start it, register the absolute path, e.g.
`claude mcp add --scope user deeplens -- "$(uv tool dir --bin)/deeplens-mcp"`.

## 2. Environment

Check first: `python -c "import deeplens, torch; print(deeplens.__file__, torch.cuda.is_available())"`.

- DeepLens needs Python 3.12. Install with `pip install deeplens-core`, or
  inside a DeepLens checkout with `pip install -e .`.
- The repository (not the pip package) holds example lenses in
  `datasets/lenses/`. Clone `https://github.com/vccimaging/DeepLens` when you
  need them. `scripts/1_design_geolens.py` there is the reference
  optimization example.
- `GeoLens()` uses CUDA when available, otherwise CPU.

**Optimization runs on a CUDA GPU.** Recipe A stops if none is available. One
`optimize` iteration of a cellphone lens takes about 0.9 s on an A100,
including the periodic checkpoints (2,000 iterations take about 30 minutes),
and about 4 s on a laptop CPU. Use `--device cpu` only for a smoke test of a
few iterations, and say so. Without a local GPU, tell the user and offer to
run on their GPU machine. Analysis (recipe B and the MCP tools) runs fine on
CPU.

## 3. Conventions

- Lengths are mm. Library wavelengths are **µm** (`0.587`); MCP tools take nm.
- `lens.obj_depth` is negative: an object 1 m away is `-1000.0`. Use
  `float("inf")` for infinity where a method takes `depth`.
- `lens.rfov` is the half-diagonal field of view in **radians**;
  `lens.r_sensor` is the half-diagonal sensor size in mm.
- Normalized sensor coordinates `x, y` lie in [-1, 1]; `y = 1` is the sensor
  half-height, not the corner. PSF points and MTF relative fields use them.
- `lens.foclen` (mm), `lens.fnum`, and `lens.rfov` are recomputed from the
  surfaces by `post_computation()`. Change them with `set_fnum`,
  `set_target_fov_fnum`, or `refocus`, not by assignment.
- After changing surfaces by hand, call `lens.post_computation()`.
- File type is chosen by extension: `GeoLens(filename="x.json" | "x.zmx" | "x.seq")`.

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

parser = argparse.ArgumentParser()
parser.add_argument("lens")
parser.add_argument("out")
parser.add_argument("--iterations", type=int, default=1000)
parser.add_argument("--fov", type=float, help="target full diagonal FoV [deg]")
parser.add_argument("--fnum", type=float, help="target F-number")
parser.add_argument("--optim-mat", action="store_true", help="also optimize glasses")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
if (args.fov is None) != (args.fnum is None):
    parser.error("pass both --fov and --fnum, or neither")
if args.device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU found: run lens optimization on a GPU machine.")

set_seed(0)
lens = GeoLens(filename=args.lens, device=args.device)
before = lens.analysis_spot(num_field=3)
if args.fov is not None:
    lens.set_target_fov_fnum(rfov=math.radians(args.fov / 2), fnum=args.fnum)

# lrs are learning rates for [thickness, curvature, conic, aspheric] parameters.
lens.optimize(
    lrs=[1e-3, 1e-3, 1e-3, 1e-4],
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
}, indent=2))
```

Run: `python optimize_lens.py lens.json results/opt-01 --iterations 2000 > results/opt-01.txt 2>&1`.
`optimize` warms the learning rate up
over its first 100 iterations, then decays it on a cosine schedule. What to
expect (A100 runs, 2026-10-19):

- From flat surfaces (the example above, 5,000 iterations), spot RMS fell from
  1,130 µm to 17 / 25 / 57 µm at the target fields (axis / half / full field,
  edge throughput 0.55), and the focal length ended 15% long, so F/# was 15%
  high (F/2.18) and FoV 6% narrow (79.6°). The likely cause: only the
  distortion penalty ties the focal length to the target, and it ignores the
  first 10% of error for cellphone-size sensors (2% for larger ones). Report
  such a result as a starting design, not a finished lens.
- Refining an already good lens can make it worse: 2,000 iterations of this
  recipe on `cellphone80deg.json` took its spot RMS from 6.3 / 4.7 / 14.5 µm
  to 3.9 / 14.6 / 105 µm, sharper on axis and much worse at the edge, which
  never beat the input at any checkpoint. Check the `iter<N>.json`
  checkpoints early, stop a run that gets worse, and return the best
  checkpoint, or the input if none is better.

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

Run: `python analyze_lens.py lens.json results/analysis-01`. Show the PNGs to
the user (`spot_radial`, `spot_map`, `mtf`, `psf_radial`, `psf_map`,
`layout`) along with the numbers.

### C. Convert formats

```python
from deeplens import GeoLens

lens = GeoLens(filename="design.zmx")
lens.write_lens_json("design.json")   # also write_lens_zmx(...) / write_lens_seq(...)
```

Unsupported Zemax surface types (for example `PARAXIAL`) raise
`NotImplementedError`; report that rather than editing the file.

## 5. Useful API

| Call | Result |
| --- | --- |
| `lens.analysis(save_name, full_eval=True)` | Layout, spot, MTF, distortion, vignetting PNGs with that prefix |
| `lens.psf(points=[x, y, depth], wvln=0.587, ks=64)` | PSF array summing to 1; `model="coherent"` for wave optics |
| `lens.rms_map(num_grid, depth, wvln)` | Single-wavelength RMS map [mm] and centroids |
| `lens.calc_distortion_radial()` | Radial distortion values |
| `lens.refocus(foc_dist=-1000.0)` | Moves the sensor to focus at that depth |
| `lens.set_fnum(2.0)` | Resizes the stop to reach the F-number |
| `lens.write_lens_json / write_lens_zmx / write_lens_seq(path)` | Save |

Read the docstrings (`help(GeoLens.optimize)`) before using anything else.

## 6. Monitor and report

- `optimize` writes `iter<N>.json`, `iter<N>.png`, and `output.log` into
  `result_dir` every `test_per_iter` iterations. Check those instead of waiting
  blind, and stop a run whose loss stops falling.
- Compare before and after with the same settings (fields, depth, rays),
  field by field: a run can improve one field and worsen another. A field with
  `throughput` 0 lost all its rays: its radius of 0 is not a perfect spot.
  If the result is worse, say so and keep the input lens as the answer.
- Check the design against the targets: `foclen`, `fnum`, full FoV, total
  length, and the layout plot for overlapping or knife-edge elements.
- Report the saved lens path, the iteration count and device, and the numbers.
- Never overwrite the user's input lens; write new files.
