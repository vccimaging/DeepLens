"""Check a lens against design targets at the target field angles.

Every measurement uses one object distance, infinity unless
`--object-distance` is given (distortion is always for an object at
infinity). `--ray-aiming` aims collimated bundles at the stop. With
`--mtf-freq`, MTF is reported at the primary wavelength (`mtf_tan_sag`) and
at each RGB wavelength with the worst value, next to the diffraction-limited
MTF and their product (`mtf_with_diffraction_by_wavelength_nm`,
`mtf_worst_with_diffraction`), the estimate to check MTF specs against; rows
are relative fields 0, 0.7 and 1.0 of the target half-diagonal FoV (1 is the
full field at the sensor corner), each with its object angle.
"""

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
parser.add_argument(
    "--object-distance",
    type=float,
    default=float("inf"),
    help="positive object distance [mm]; default infinity",
)
parser.add_argument(
    "--ray-aiming",
    action="store_true",
    help="aim collimated bundles at the stop (wide angle, small stop)",
)
args = parser.parse_args()
if not args.object_distance > 0:
    parser.error("--object-distance must be positive (mm)")

torch.set_grad_enabled(False)
# float64 keeps the 1e9 mm PSF stand-in for infinity exact.
lens = GeoLens(filename=args.lens, dtype=torch.float64, ray_aiming=args.ray_aiming)
# Samplers take +inf for an object at infinity and negative finite depths;
# the PSF needs a finite object point, so 1e9 mm stands in for infinity.
infinite = math.isinf(args.object_distance)
depth = float("inf") if infinite else -args.object_distance
psf_depth = -1e9 if infinite else depth
lens.obj_depth = psf_depth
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

overrides = {}
for item in args.constraint:
    name, _, value = item.partition("=")
    overrides[name] = float(value)
try:  # overrides survive post_computation(); also sets bend angles per surface
    lens.init_constraints(overrides)
except ValueError as exc:
    parser.error(str(exc))
lens.rfov = math.radians(args.fov / 2)  # grade at the target field
_, terms = lens.loss_reg()  # a term above 0 names a violated group of bounds
spots = lens.analysis_spot(num_field=3, depth=depth)
pixel_um = lens.pixel_size * 1000
_, distortion = lens.calc_distortion_radial()
edge = lens.sample_from_fov(
    fov_x=0.0, fov_y=[args.fov / 2], depth=depth, num_rays=64, scale_pupil=0.2
)
edge = lens.trace2sensor(edge)
valid = edge.is_valid > 0
cra = (
    math.degrees(math.acos(float(edge.d[..., 2][valid].mean())))
    if valid.any()
    else None
)
mtf, mtf_rgb, mtf_fields, mtf_limit = {}, {}, {}, {}
nyquist = 0.5 / lens.pixel_size
if args.mtf_freq:  # tangential, sagittal at sensor heights y (y=1 is half-height)
    for wvln in lens.wvln_rgb:
        # Aberration-free MTF of the same F-number pupil at this wavelength.
        nu = min(args.mtf_freq * wvln * 1e-3 * float(lens.fnum), 1.0)
        phi = math.acos(nu)
        mtf_limit[f"{wvln * 1000:.0f}"] = round(
            2 / math.pi * (phi - math.cos(phi) * math.sin(phi)), 3
        )
    # Rows at relative fields of the target half-diagonal FoV (1 = full field at
    # the sensor corner), placed along sensor y.
    rows = {f"field{r}": r for r in (0.0, 0.7, 1.0)}
    for key, relative in rows.items():
        y = lens.relative_field_to_sensor_y(relative)
        mtf_fields[key] = {
            "object_angle_deg": round(relative * args.fov / 2, 2),
            "sensor_y": round(y, 4),
        }
        pairs = {}
        for wvln in dict.fromkeys([*lens.wvln_rgb, lens.primary_wvln]):
            psf = lens.psf(
                points=[0.0, -y, psf_depth], wvln=wvln, ks=128, recenter=True
            )
            f, tan, sag = lens.psf2mtf(psf, pixel_size=lens.pixel_size)
            # Past the last computed frequency (the sensor Nyquist) MTF is unknown.
            pairs[wvln] = (
                [round(float(np.interp(args.mtf_freq, f, c)), 3) for c in (tan, sag)]
                if args.mtf_freq <= f.max() * (1 + 1e-9)
                else None
            )
        mtf[key] = pairs[lens.primary_wvln]
        mtf_rgb[key] = {f"{w * 1000:.0f}": pairs[w] for w in lens.wvln_rgb}
values = [v for pairs in mtf_rgb.values() for p in pairs.values() if p for v in p]
# Geometric MTF ignores diffraction; times the diffraction-limited MTF it
# estimates the real MTF, which MTF specs should be checked against.
mtf_real = {
    key: {
        w: [round(v * mtf_limit[w], 3) for v in pair] if pair else None
        for w, pair in pairs.items()
    }
    for key, pairs in mtf_rgb.items()
}
real = [v for pairs in mtf_real.values() for p in pairs.values() if p for v in p]

print(
    json.dumps(
        {
            "object_distance_mm": args.object_distance
            if math.isfinite(args.object_distance)
            else "infinity",
            "ray_aiming": args.ray_aiming,
            "actual": actual,
            "sensor_offset_from_best_focus_um": round(
                1000 * float(lens.d_sensor - lens.calc_sensor_plane(depth=depth)), 1
            ),
            "error_pct": {k: round(v, 2) for k, v in error_pct.items()},
            "bound_terms": terms,
            "max_abs_distortion_pct": round(100 * float(np.abs(distortion).max()), 2),
            "edge_chief_ray_angle_deg": cra,
            "sensor_nyquist_lp_mm": round(nyquist, 1),
            "mtf_tan_sag": mtf,
            "mtf_fields": mtf_fields,
            "mtf_tan_sag_by_wavelength_nm": mtf_rgb,
            "mtf_worst_over_rgb": min(values) if values else None,
            "mtf_diffraction_limited_by_wavelength_nm": mtf_limit,
            "mtf_with_diffraction_by_wavelength_nm": mtf_real,
            "mtf_worst_with_diffraction": min(real) if real else None,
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
