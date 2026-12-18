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
        f"{f:.0f}_cyc_per_mm": [
            round(float(np.interp(f, freq, c)), 3) for c in (tan, sag)
        ]
        for f in (nyquist / 4, nyquist / 2)
    }

# PSF: RGB PSFs from center to corner, and a 5x5 map over the sensor.
lens.draw_psf_radial(M=5, depth=depth, ks=64, save_name=f"{out}/psf_radial.png")
lens.draw_psf_map(grid=(5, 5), ks=64, depth=depth, save_name=f"{out}/psf_map.png")

print(
    json.dumps(
        {
            "foclen_mm": float(lens.foclen),
            "fnum": float(lens.fnum),
            "full_fov_deg": float(np.degrees(2 * float(lens.rfov))),
            "spot_by_field_um": fields,
            "rms_by_region_um": {k: round(float(v), 3) for k, v in regions.items()},
            "mtf_tan_sag": mtf,
        },
        indent=2,
    )
)
