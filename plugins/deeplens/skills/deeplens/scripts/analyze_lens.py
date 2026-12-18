"""Report spot diagrams, spot size by region, MTF, and PSF for one lens."""

import argparse
import json
import os

import numpy as np
import torch

from deeplens import GeoLens
from deeplens.config import INFINITY_DISTANCE

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("lens")
parser.add_argument("out")
parser.add_argument(
    "--ray-aiming", action="store_true", help="aim collimated rays at the stop"
)
args = parser.parse_args()
torch.set_grad_enabled(False)
out = args.out
os.makedirs(out, exist_ok=True)
lens = GeoLens(filename=args.lens, dtype=torch.float64, ray_aiming=args.ray_aiming)
depth = float("inf") if lens.obj_depth <= -INFINITY_DISTANCE else lens.obj_depth

lens.draw_layout(f"{out}/layout.png", depth=depth)

# Spot diagrams: a radial slice of fields, and a 5x5 grid over the sensor.
lens.draw_spot_radial(f"{out}/spot_radial.png", num_fov=5, depth=depth)
lens.draw_spot_map(f"{out}/spot_map.png", num_grid=5, depth=depth)

# Spot size by field angle, axis to full diagonal field, RGB pooled [um].
fields = lens.analysis_spot(num_field=5, depth=depth)
for spot in fields.values():
    if not spot["throughput"] or not np.isfinite(spot["rms"]):
        spot["rms"] = spot["radius"] = None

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

# MTF: RGB tangential/sagittal curves at fractions of the half-diagonal FoV,
# plus primary-wavelength values at fractions of the sensor Nyquist frequency.
rel_fields = [0.0, 0.5, 0.7, 1.0]
lens.draw_mtf(
    f"{out}/mtf.png", relative_fov_list=rel_fields, depth_list=[lens.obj_depth]
)
nyquist = 0.5 / lens.pixel_size  # cycles/mm
mtf, mtf_fields = {}, {}
for rel in rel_fields:
    key = f"field{rel}"
    y = lens.relative_field_to_sensor_y(rel)
    mtf_fields[key] = {
        "object_angle_deg": round(float(np.degrees(rel * lens.rfov)), 2),
        "sensor_y": round(y, 4),
    }
    psf = lens.psf(points=[0.0, -y, lens.obj_depth], ks=128, recenter=True)
    if not torch.isfinite(psf).all() or float(psf.sum()) <= 0:
        mtf[key] = None
        continue
    freq, tan, sag = lens.psf2mtf(psf, pixel_size=lens.pixel_size)
    mtf[key] = {
        f"{f:.0f}_cyc_per_mm": [
            round(float(np.interp(f, freq, c)), 3) for c in (tan, sag)
        ]
        for f in (nyquist / 4, nyquist / 2)
    }

# PSF: RGB PSFs from center to corner, and a 5x5 map over the sensor.
lens.draw_psf_radial(
    M=5, depth=lens.obj_depth, ks=64, save_name=f"{out}/psf_radial.png"
)
lens.draw_psf_map(
    grid=(5, 5), ks=64, depth=lens.obj_depth, save_name=f"{out}/psf_map.png"
)

print(
    json.dumps(
        {
            "foclen_mm": float(lens.foclen),
            "fnum": float(lens.fnum),
            "full_fov_deg": float(np.degrees(2 * float(lens.rfov))),
            "ray_aiming": lens.ray_aiming,
            "spot_by_field_um": fields,
            "rms_by_region_um": {k: round(float(v), 3) for k, v in regions.items()},
            "mtf_tan_sag": mtf,
            "mtf_fields": mtf_fields,
        },
        indent=2,
    )
)
