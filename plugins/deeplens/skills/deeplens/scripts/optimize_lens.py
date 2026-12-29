"""Optimize a lens with DeepLens on a GPU and report before/after spot size."""

import argparse
import json
import math

import torch

from deeplens import GeoLens
from deeplens.utils import set_seed

# Design bounds that optimize() reads (section 5).
KNOBS = (
    "air_center_min",
    "air_edge_min",
    "air_center_max",
    "air_edge_max",
    "thick_center_min",
    "thick_edge_min",
    "thick_center_max",
    "thick_edge_max",
    "bfl_min",
    "bfl_max",
    "ttl_min",
    "ttl_max",
    "sag2diam_max",
    "surf_angle_max",
    "chief_ray_angle_max",
    "bend_angle_max",
    "distortion_max",
)

CPU_SMOKE_ITERATIONS = 20

parser = argparse.ArgumentParser()
parser.add_argument("lens")
parser.add_argument("out")
parser.add_argument("--iterations", type=int, default=1000)
parser.add_argument("--fov", type=float, help="target full diagonal FoV [deg]")
parser.add_argument("--fnum", type=float, help="target F-number")
parser.add_argument(
    "--constraint",
    action="append",
    default=[],
    metavar="NAME=VALUE",
    help="override a design bound, e.g. ttl_max=7.3; repeatable",
)
parser.add_argument(
    "--lr-scale", type=float, default=1.0, help="multiply all learning rates"
)
parser.add_argument("--optim-mat", action="store_true", help="also optimize glasses")
parser.add_argument(
    "--ray-aiming",
    action="store_true",
    help="aim collimated bundles at the stop (wide angle, small stop)",
)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
if (args.fov is None) != (args.fnum is None):
    parser.error("pass both --fov and --fnum, or neither")
if args.iterations < 1:
    parser.error("--iterations must be at least 1")
if not math.isfinite(args.lr_scale) or args.lr_scale < 0:
    parser.error("--lr-scale must be finite and nonnegative")
overrides = {}
for item in args.constraint:
    name, _, value = item.partition("=")
    if name not in KNOBS:
        parser.error(f"unknown constraint {name!r}; use one of: {', '.join(KNOBS)}")
    try:
        overrides[name] = float(value)
    except ValueError:
        parser.error(f"expected --constraint {name}=NUMBER")
if args.device.startswith("cuda") and not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU found: run lens optimization on a GPU machine.")
# A CPU run only checks that the setup works; it cannot improve a design in the
# time it has, so longer runs are refused rather than left to grind.
if args.device == "cpu" and args.iterations > CPU_SMOKE_ITERATIONS:
    parser.error(
        f"--device cpu is a smoke test of at most {CPU_SMOKE_ITERATIONS} iterations; "
        "deliver the start and this command for a GPU instead."
    )

set_seed(0)
lens = GeoLens(filename=args.lens, device=args.device, ray_aiming=args.ray_aiming)


def spot_summary(lens):
    """Report unavailable radii when an outer field has no surviving rays."""
    fields = lens.analysis_spot(num_field=3, depth=lens.obj_depth)
    for field in fields.values():
        if not field["throughput"] or not math.isfinite(field["rms"]):
            field["rms"] = field["radius"] = None
    return fields


before = spot_summary(lens)
if args.fov is not None:
    lens.set_target_fov_fnum(rfov=math.radians(args.fov / 2), fnum=args.fnum)

# Overrides set this way survive post_computation(); preset maxima the start
# already exceeds are widened to fit it (reported as widened_constraints).
try:
    lens.init_constraints(overrides)
except ValueError as exc:
    parser.error(str(exc))
constraints = {name: getattr(lens, name) for name in KNOBS}
widened = dict(lens.widened_constraints)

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
after = spot_summary(lens)
print(
    json.dumps(
        {
            "before_um": before,
            "after_um": after,
            "foclen_mm": float(lens.foclen),
            "fnum": float(lens.fnum),
            "full_fov_deg": math.degrees(2 * float(lens.rfov)),
            "constraints": constraints,
            "widened_constraints": widened,
            **(
                {
                    "note": "CPU smoke test: this checks the setup and does not "
                    "optimize the design. Report the start and the GPU command."
                }
                if args.device == "cpu"
                else {}
            ),
        },
        indent=2,
    )
)
