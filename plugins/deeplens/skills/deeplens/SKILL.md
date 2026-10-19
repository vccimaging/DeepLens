---
name: deeplens
description: Design, optimize, and analyze refractive camera lenses with the DeepLens Python library (differentiable ray tracing). Use when the user wants to optimize or refine a lens, design a lens from targets (focal length, FoV, F-number), convert Zemax .zmx or Code V .seq files, or compute spot size, PSF, MTF, distortion, or layouts for a lens file.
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
| Refine an existing lens | Python, recipe A |
| Design from targets (no starting lens) | Python, recipe B |
| Convert `.zmx`/`.seq` to DeepLens JSON, or back | Python, recipe C (or `inspect_lens`, which saves native JSON) |
| Any other analysis, plot, or custom loss | Python, using the API below |

The MCP tools never optimize or modify lenses. If they are missing, the
server is not installed or not on the client's PATH. Install it with
`uv tool install --python 3.12 'deeplens-core[mcp]'`; if the client still
cannot start it, register the absolute path, e.g.
`claude mcp add --scope user deeplens -- "$(uv tool dir --bin)/deeplens-mcp"`.

## 2. Environment

Check first: `python -c "import deeplens, torch; print(deeplens.__file__, torch.cuda.is_available())"`.

- DeepLens needs Python 3.12. Install with `pip install deeplens-core`, or
  inside a DeepLens checkout with `pip install -e .`.
- The repository (not the pip package) holds the example lenses in
  `datasets/lenses/` and the design scripts in `scripts/`. Clone
  `https://github.com/vccimaging/DeepLens` when you need them; run scripts from
  the repository root as modules, e.g. `python -m scripts.1_design_geolens`.
- `GeoLens()` uses CUDA when available, otherwise CPU.

**Budget the run before starting it.** On a laptop CPU, one `optimize`
iteration of a cellphone lens takes about 4 s, so 300 iterations take about
20 minutes. The example scripts run 5,000-10,000 iterations, which needs a GPU.
On CPU, run a few hundred iterations at most and say so; offer a GPU machine
for more. `optimize` warms the learning rate up over a fixed 100 iterations,
so runs shorter than about 300 iterations are mostly warmup.

## 3. Conventions

- Lengths are mm. Library wavelengths are **µm** (`0.587`); MCP tools take nm.
- `lens.obj_depth` is negative: an object 1 m away is `-1000.0`. Use
  `float("inf")` for infinity where a method takes `depth`.
- `lens.rfov` is the half-diagonal field of view in **radians**;
  `lens.r_sensor` is the half-diagonal sensor size in mm.
- `lens.foclen` (mm), `lens.fnum`, and `lens.rfov` are recomputed from the
  surfaces by `post_computation()`. Change them with `set_fnum`,
  `set_target_fov_fnum`, or `refocus`, not by assignment.
- After changing surfaces by hand, call `lens.post_computation()`.
- File type is chosen by extension: `GeoLens(filename="x.json" | "x.zmx" | "x.seq")`.

## 4. Recipes

Write the script into the user's project (not into the DeepLens package), run
it in the background, and keep its output directory.

### A. Refine an existing lens

```python
"""Refine a lens with DeepLens and report before/after spot size."""

import json
import math
import sys

from deeplens import GeoLens
from deeplens.utils import set_seed

src, out, iterations = sys.argv[1], sys.argv[2], int(sys.argv[3])
set_seed(0)
lens = GeoLens(filename=src)
before = lens.analysis_spot(num_field=3)

# lrs are learning rates for [thickness, curvature, conic, aspheric] parameters.
lens.optimize(
    lrs=[1e-3, 1e-3, 1e-3, 1e-4],
    iterations=iterations,
    test_per_iter=max(iterations // 10, 1),
    shape_control=True,
    optim_mat=False,
    result_dir=out,
)
lens.prune_surf()
lens.post_computation()
lens.write_lens_json(f"{out}/final_lens.json")
lens.analysis(save_name=f"{out}/final_lens", full_eval=True)
after = lens.analysis_spot(num_field=3)
print(json.dumps({
    "before_um": before,
    "after_um": after,
    "foclen_mm": float(lens.foclen),
    "fnum": float(lens.fnum),
    "full_fov_deg": math.degrees(2 * float(lens.rfov)),
}, indent=2))
```

Run: `python refine_lens.py lens.json results/refine-01 300 > results/refine-01.txt 2>&1`.

To hold design targets during refinement, call
`lens.set_target_fov_fnum(rfov=<half-diagonal FoV in rad>, fnum=<F/#>)` before
`optimize`. `optim_mat=True` also optimizes glass index and Abbe number; then
call `lens.match_materials()` before saving so the glasses are real catalog
glasses.

### B. Design from targets

From-scratch design needs the curriculum in `scripts/2_autolens_rms.py`
(`optimize` alone does not grow the aperture and usually fails from flat
surfaces). In a DeepLens checkout:

1. Install the script dependencies, which `pip install -e .` does not cover:
   `pip install -r requirements.txt opencv-python`.
2. Set the target block in `configs/2_auto_lens_design.yml`: `foclen` (mm),
   `fov` (full diagonal, degrees), `fnum`, `bfl` and `thickness` (mm),
   `surf_list` (elements as surface-type lists plus one `["Aperture"]`), and
   `lrs`. The commented blocks there are worked examples to start from.
3. Run `python -m scripts.2_autolens_rms` from the repository root, on a GPU.
4. Results land in `results/<timestamp>-AutoLens-RMS-<tag>/`:
   `curriculum_final.json`, `fine-tune/`, and `final_lens.json` plus its plots.
   The last step writes `autolens.mp4`, which is why OpenCV is needed.

For a small CPU experiment, call `create_lens(fov=..., fnum=..., bfl=...,
foclen=..., thickness=..., surf_list=..., save_dir=out)` from
`deeplens.geolens_pkg` to get a starting point (it saves
`starting_point_*.json` and a layout PNG in `save_dir`), then
`lens.set_target_fov_fnum(rfov=math.radians(fov / 2), fnum=...)` and recipe A
with few iterations. Report the result as a starting point, not a design.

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
| `lens.analysis_spot(num_field=3)` | `{"fov0.0": {"rms", "radius", "throughput"}, ...}`, radii in µm |
| `lens.draw_layout(path, depth=lens.obj_depth)` | Lens layout with rays |
| `lens.psf(points=[x, y, depth], wvln=0.587, ks=64)` | PSF; `x`, `y` are normalized sensor coordinates in [-1, 1] |
| `lens.draw_mtf(save_name, relative_fov_list=[0.0, 0.7, 1.0])` | MTF grid PNG |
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
  A short CPU run is a refinement step; say what a longer GPU run would add.
- Never overwrite the user's input lens; write new files.
