"""Start a design from the closest example lens bundled with the skill.

Ranks the lenses in `../examples` by how well their field of view and
F-number fit the targets, scales the best one (or `--pick`) to the target
focal length, sets the target F-number and wavelengths, sizes the sensor for
the target field, refocuses for the object distance, and writes `start.json`
plus a JSON summary. `--start FILE` prepares your own lens file (for
example a hand-written prescription) the same way instead of an example.
Grade the start with `check_design.py`; refine it with `optimize_lens.py` on
a GPU.
"""

import argparse
import contextlib
import io
import json
import math
from pathlib import Path

import torch

from deeplens import GeoLens
from deeplens.config import INFINITY_DISTANCE
from deeplens.geometric_surface import Aperture, Aspheric, Plane, Spheric

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

parser = argparse.ArgumentParser()
parser.add_argument("--foclen", type=float, required=True, help="target [mm]")
parser.add_argument(
    "--fov", type=float, required=True, help="target full diagonal FoV [deg]"
)
parser.add_argument("--fnum", type=float, required=True, help="target F-number")
parser.add_argument("--out", default="results/start", help="output directory")
parser.add_argument("--pick", help="example file name to use instead of the best")
parser.add_argument(
    "--start", help="your own lens file to prepare instead of an example lens"
)
parser.add_argument("--list", action="store_true", help="only rank the examples")
parser.add_argument(
    "--object-distance",
    type=float,
    default=float("inf"),
    help="positive object distance to focus for [mm]; default infinity",
)
parser.add_argument(
    "--wvln-rgb", type=float, nargs=3, metavar="UM", help="three wavelengths [um]"
)
parser.add_argument("--primary-wvln", type=float, metavar="UM", help="[um]")
parser.add_argument(
    "--sensor-res", type=int, nargs=2, metavar=("W", "H"), help="pixels"
)
args = parser.parse_args()
if not math.isfinite(args.foclen) or args.foclen <= 0:
    parser.error("--foclen must be a finite positive focal length in mm")
if not math.isfinite(args.fnum) or args.fnum <= 0:
    parser.error("--fnum must be finite and positive")
if not 0 < args.fov < 180:
    parser.error("--fov must be between 0 and 180 degrees")
if not args.object_distance > 0:
    parser.error("--object-distance must be positive in mm")
torch.set_grad_enabled(False)


def load(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return GeoLens(filename=str(path), dtype=torch.float64)


def describe(lens):
    glass = [s.mat2.get_name().lower() != "air" for s in lens.surfaces]
    return {
        "foclen_mm": round(float(lens.foclen), 3),
        "fnum": round(float(lens.fnum), 3),
        "full_fov_deg": round(math.degrees(2 * float(lens.rfov)), 2),
        "elements": sum(glass),
        "aspheric_surfaces": sum(isinstance(s, Aspheric) for s in lens.surfaces),
        "ttl_over_f": round(float(lens.d_sensor) / float(lens.foclen), 2),
        "materials": sorted(
            {s.mat2.get_name() for s, g in zip(lens.surfaces, glass) if g}
        ),
    }


def band_problem(lens):
    """Why a material is invalid at the requested wavelengths, or None."""
    wavelengths = [*(args.wvln_rgb or []), *([args.primary_wvln] or [])]
    for surf in lens.surfaces:
        if surf.mat2.get_name().lower() == "air":
            continue
        for wvln in filter(None, wavelengths):
            try:
                surf.mat2.ior(wvln)
            except ValueError as exc:
                return str(exc)
    return None


def misfit(spec):
    """Lower is better: field of view first, then F-number (stopping down is easy)."""
    fov = math.log(spec["full_fov_deg"] / args.fov)
    fnum = math.log(spec["fnum"] / args.fnum)
    narrow = 2.0 if spec["full_fov_deg"] < 0.95 * args.fov else 0.0
    return round(2 * abs(fov) + narrow + max(fnum, 0) + 0.25 * max(-fnum, 0), 3)


def scale(lens, s):
    """Scale the prescription by a uniform positive length factor."""
    if not math.isfinite(s) or s <= 0:
        raise SystemExit("The starting lens must have a finite positive focal length.")
    for surf in lens.surfaces:
        # A ThinLens inherits Plane but also has a focal length of its own.
        if type(surf) not in (Aperture, Aspheric, Plane, Spheric):
            raise SystemExit(f"Cannot scale a {type(surf).__name__} surface.")
    for surf in lens.surfaces:
        surf.d_next.mul_(s)
        surf.pos_x.mul_(s)
        surf.pos_y.mul_(s)
        surf.r *= s
        if isinstance(surf, (Aspheric, Spheric)):
            surf.c = surf.c / s
        if isinstance(surf, Aspheric):
            if surf.ai2 is not None:
                surf.ai2 = surf.ai2 / s
            for i in range(surf.ai_degree):  # ai{2n} scales as s^(1 - 2n)
                name = f"ai{2 * (i + 2)}"
                setattr(surf, name, getattr(surf, name) * s ** (-(2 * i + 3)))
            if surf.ai is not None:
                surf.ai = torch.stack(
                    [getattr(surf, f"ai{2 * (i + 2)}") for i in range(surf.ai_degree)]
                )
    lens.r_sensor = lens.r_sensor * s
    if not lens.float_enpd:
        lens.enpd *= s
    lens.set_sensor_res(lens.sensor_res)  # sensor size follows r_sensor


ranking = []
if args.start:
    path = Path(args.start)
    pick = str(path)
    if problem := band_problem(load(path)):
        raise SystemExit(f"{pick} cannot work at the requested wavelengths: {problem}")
else:
    for path in sorted(EXAMPLES.glob("*.json")):
        example = load(path)
        spec = describe(example)
        row = {"example": path.name, "misfit": misfit(spec), **spec}
        if problem := band_problem(example):
            row["band_error"] = problem  # never picked automatically
        ranking.append(row)
    ranking.sort(key=lambda row: ("band_error" in row, row["misfit"]))
    if args.list:
        print(json.dumps(ranking, indent=2))
        raise SystemExit
    pick = args.pick or ranking[0]["example"]
    chosen = next((row for row in ranking if row["example"] == pick), None)
    if chosen is None:
        raise SystemExit(f"No example named {pick}; see --list.")
    if "band_error" in chosen:
        raise SystemExit(
            f"{pick} cannot work at the requested wavelengths: {chosen['band_error']}"
        )
    path = EXAMPLES / pick
lens = load(path)
source = describe(lens)
notes = []
if args.primary_wvln or args.wvln_rgb:
    lens.primary_wvln = args.primary_wvln or lens.primary_wvln
    lens.wvln_rgb = args.wvln_rgb or lens.wvln_rgb
    lens.post_computation()  # glasses outside their valid band raise ValueError
factor = args.foclen / float(lens.foclen)
scale(lens, factor)
lens.post_computation()
if not math.isclose(float(lens.foclen), args.foclen, rel_tol=1e-7):
    raise SystemExit(
        f"Scaling produced a focal length of {lens.foclen:g} mm, "
        f"outside the target of {args.foclen:g} mm."
    )

# Size the sensor so its corner sees the target half field: the real image
# height of a narrow bundle at that angle, or the paraxial f tan(theta).
half = args.fov / 2
ray = lens.trace2sensor(
    lens.sample_from_fov(fov_x=0.0, fov_y=[half], num_rays=64, scale_pupil=0.2)
)
valid = ray.is_valid > 0
height = (
    float(ray.o[..., 1][valid].abs().mean())
    if valid.any()
    else args.foclen * math.tan(math.radians(half))
)
if not valid.any():
    notes.append("No rays reach the sensor at the target field; used f tan(theta).")
lens.r_sensor = height
lens.set_sensor_res(list(args.sensor_res or lens.sensor_res))
lens.post_computation()
try:
    lens.set_fnum(args.fnum)
except RuntimeError as exc:
    notes.append(f"F-number not reached: {exc}")
if float(lens.fnum) < source["fnum"] * 0.95:
    notes.append(
        f"Opened from F/{source['fnum']:.2f} to F/{float(lens.fnum):.2f}: "
        "expect larger spots."
    )
if source["full_fov_deg"] < 0.95 * args.fov:
    notes.append(
        f"The example covers {source['full_fov_deg']} deg, less than the target; "
        "the edge field may vignette or blur."
    )
infinite = args.object_distance >= INFINITY_DISTANCE
lens.obj_depth = -INFINITY_DISTANCE if infinite else -args.object_distance
lens.refocus(foc_dist=float("inf") if infinite else -args.object_distance)
if not lens.float_enpd:
    lens.enpd = 2 * float(lens.entr_pupilr_parax)
lens.lens_info = (
    f"Start scaled by {factor:.4g} from {'' if args.start else 'example '}{pick} "
    f"(f {source['foclen_mm']} mm, F/{source['fnum']}) by start_from_example.py"
)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    lens.write_lens_json(str(out / "start.json"))
    spots = lens.analysis_spot(
        num_field=3, depth=float("inf") if infinite else -args.object_distance
    )
print(
    json.dumps(
        {
            "start": str(out / "start.json"),
            "example": pick,
            "scale": round(factor, 4),
            "source": source,
            "start_lens": describe(lens),
            "spot_rms_um": {
                k: round(v["rms"], 2)
                if v["throughput"] > 0 and math.isfinite(v["rms"])
                else None
                for k, v in spots.items()
            },
            "notes": notes,
            "next_best": [
                row["example"] for row in ranking[:4] if row["example"] != pick
            ][:3],
        },
        indent=2,
    )
)
