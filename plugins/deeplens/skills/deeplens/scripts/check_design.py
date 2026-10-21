"""Check a lens against design targets at the target field angles."""

import argparse
import json
import math

import numpy as np
import torch

from deeplens import GeoLens

parser = argparse.ArgumentParser()
parser.add_argument("lens")
parser.add_argument("--foclen", type=float, required=True, help="target [mm]")
parser.add_argument(
    "--fov", type=float, required=True, help="target full diagonal FoV [deg]"
)
parser.add_argument("--fnum", type=float, required=True)
parser.add_argument("--constraint", action="append", default=[], metavar="NAME=VALUE")
parser.add_argument("--mtf-freq", type=float, help="also report MTF at this lp/mm")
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
_, distortion = lens.calc_distortion_radial()
edge = lens.sample_from_fov(
    fov_x=0.0, fov_y=[args.fov / 2], num_rays=64, scale_pupil=0.2
)
edge = lens.trace2sensor(edge)
valid = edge.is_valid > 0
cra = (
    math.degrees(math.acos(float(edge.d[..., 2][valid].mean())))
    if valid.any()
    else None
)
mtf = {}
if args.mtf_freq:  # tangential, sagittal at sensor heights y (y=1 is half-height)
    for y in (0.0, 0.7, 1.0):
        psf = lens.psf(points=[0.0, -y, lens.obj_depth], ks=128, recenter=True)
        f, tan, sag = lens.psf2mtf(psf, pixel_size=lens.pixel_size)
        mtf[f"y{y}"] = [
            round(float(np.interp(args.mtf_freq, f, c)), 3) for c in (tan, sag)
        ]

print(
    json.dumps(
        {
            "actual": actual,
            "error_pct": {k: round(v, 2) for k, v in error_pct.items()},
            "bound_terms": terms,
            "max_abs_distortion_pct": round(100 * float(np.abs(distortion).max()), 2),
            "edge_chief_ray_angle_deg": cra,
            "mtf_tan_sag": mtf,
            "spot_at_target_fields": {
                field: {
                    "rms_um": v["rms"],
                    "rms_px": round(v["rms"] / pixel_um, 2),
                    "throughput": v["throughput"],
                }
                for field, v in spots.items()
            },
        },
        indent=2,
    )
)
