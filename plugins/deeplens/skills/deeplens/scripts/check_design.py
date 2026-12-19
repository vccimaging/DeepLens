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
Unmeasured fields yield null values. The maximum over measured distortion
samples remains available when the full-field maximum cannot be graded.
"""

import argparse
import json
import math

import numpy as np
import torch

from deeplens import GeoLens
from deeplens.config import INFINITY_DISTANCE
from deeplens.geolens_pkg.eval_mtf import _field_f_numbers, diffraction_mtf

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
if not 0 < args.fov < 180:
    parser.error("--fov must be between 0 and 180 degrees")
if not math.isfinite(args.foclen) or args.foclen <= 0:
    parser.error("--foclen must be a finite positive focal length in mm")
if not math.isfinite(args.fnum) or args.fnum <= 0:
    parser.error("--fnum must be finite and positive")
if args.mtf_freq is not None and not 0 < args.mtf_freq < math.inf:
    parser.error("--mtf-freq must be finite and positive")

torch.set_grad_enabled(False)
lens = GeoLens(filename=args.lens, dtype=torch.float64, ray_aiming=args.ray_aiming)
infinite = args.object_distance >= INFINITY_DISTANCE
depth = float("inf") if infinite else -args.object_distance
psf_depth = -INFINITY_DISTANCE if infinite else depth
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
for spot in spots.values():
    if not spot["throughput"] or not math.isfinite(spot["rms"]):
        spot["rms"] = None
angles, distortion = lens.calc_distortion_radial()
measured = np.isfinite(distortion)
missing_angles = angles[~measured].tolist()
max_measured = (
    round(100 * float(np.abs(distortion[measured]).max()), 2)
    if measured.any()
    else None
)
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
mtf, mtf_rgb, mtf_fields, mtf_real = {}, {}, {}, {}
nyquist = 0.5 / lens.pixel_size
if args.mtf_freq:
    fields = (0.0, 0.7, 1.0)
    angles_deg = [relative * args.fov / 2 for relative in fields]
    waves = np.asarray(lens.wvln_rgb)
    numbers, fractions = _field_f_numbers(lens, waves, angles_deg, depth)
    limits = diffraction_mtf(args.mtf_freq, waves[:, None], numbers.cpu().numpy())
    for index, relative in enumerate(fields):
        key = f"field{relative}"
        y = lens.relative_field_to_sensor_y(relative)
        caps = {
            f"{w * 1000:.0f}": round(float(v), 3) if np.isfinite(v) else None
            for w, v in zip(waves, limits[:, index], strict=True)
        }
        mtf_fields[key] = {
            "object_angle_deg": round(angles_deg[index], 2),
            "sensor_y": round(y, 4),
            "diff_limit_model": "nominal" if fractions is None else "working",
            "diffraction_limited_by_wavelength_nm": caps,
        }
        pairs = {}
        for wvln in dict.fromkeys([*lens.wvln_rgb, lens.primary_wvln]):
            psf = lens.psf(
                points=[0.0, -y, psf_depth], wvln=wvln, ks=128, recenter=True
            )
            if not torch.isfinite(psf).all() or float(psf.sum()) <= 0:
                pairs[wvln] = None
                continue
            f, tan, sag = lens.psf2mtf(psf, pixel_size=lens.pixel_size)
            # Past the last computed frequency (the sensor Nyquist) MTF is unknown.
            pairs[wvln] = (
                [
                    round(float(np.interp(args.mtf_freq, np.r_[0, f], np.r_[1, c])), 3)
                    for c in (tan, sag)
                ]
                if args.mtf_freq <= f.max() * (1 + 1e-9)
                else None
            )
        mtf[key] = pairs[lens.primary_wvln]
        mtf_rgb[key] = {f"{w * 1000:.0f}": pairs[w] for w in lens.wvln_rgb}
        mtf_real[key] = {
            w: [round(v * caps[w], 3) for v in pair]
            if pair is not None and caps[w] is not None
            else None
            for w, pair in mtf_rgb[key].items()
        }


def worst_mtf(rows):
    """Do not grade an incomplete set of RGB fields."""
    pairs = [pair for row in rows.values() for pair in row.values()]
    if not pairs or None in pairs:
        return None
    return min(min(pair) for pair in pairs)


print(
    json.dumps(
        {
            "object_distance_mm": "infinity" if infinite else args.object_distance,
            "ray_aiming": lens.ray_aiming,
            "actual": actual,
            "sensor_offset_from_best_focus_um": round(
                1000 * float(lens.d_sensor - lens.calc_sensor_plane(depth=depth)), 1
            ),
            "error_pct": {k: round(v, 2) for k, v in error_pct.items()},
            "bound_terms": terms,
            "max_abs_distortion_pct": None if missing_angles else max_measured,
            "max_abs_measured_distortion_pct": max_measured,
            "distortion_complete": not missing_angles,
            "missing_distortion_angles_deg": missing_angles,
            "edge_chief_ray_angle_deg": cra,
            "sensor_nyquist_lp_mm": round(nyquist, 1),
            "mtf_tan_sag": mtf,
            "mtf_fields": mtf_fields,
            "mtf_tan_sag_by_wavelength_nm": mtf_rgb,
            "mtf_worst_over_rgb": worst_mtf(mtf_rgb),
            "mtf_diffraction_limited_by_wavelength_nm": mtf_fields.get(
                "field0.0", {}
            ).get("diffraction_limited_by_wavelength_nm", {}),
            "mtf_with_diffraction_by_wavelength_nm": mtf_real,
            "mtf_worst_with_diffraction": worst_mtf(mtf_real),
            "spot_at_target_fields": {
                field: {
                    "rms_um": v["rms"],
                    "rms_px": round(v["rms"] / pixel_um, 2)
                    if v["rms"] is not None
                    else None,
                    "throughput": v["throughput"],
                }
                for field, v in spots.items()
            },
        },
        indent=2,
    )
)
