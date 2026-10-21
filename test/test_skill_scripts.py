"""Checks for the scripts shipped with the DeepLens agent skill."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path("plugins/deeplens/skills/deeplens/scripts")
LENS = "datasets/lenses/cellphone/cellphone68deg.json"


def check_design(*extra):
    """Run recipe D on the shipped phone lens and return its JSON report."""
    out = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_design.py"), LENS]
        + ["--foclen", "5.62", "--fov", "68", "--fnum", "2.8", *extra],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out[out.index("{\n") :])


def test_check_design_object_distance_and_nyquist():
    """One object distance for every measurement; MTF past Nyquist is null."""
    at_infinity = check_design("--mtf-freq", "100")
    assert at_infinity["object_distance_mm"] == "infinity"
    assert at_infinity["ray_aiming"] is False
    assert at_infinity["sensor_nyquist_lp_mm"] > 100
    assert all(len(pair) == 2 for pair in at_infinity["mtf_tan_sag"].values())

    near = check_design("--mtf-freq", "300", "--object-distance", "20000")
    assert near["object_distance_mm"] == 20000
    assert all(pair is None for pair in near["mtf_tan_sag"].values())
    # The sensor is behind best focus at both distances (focused nearer than 20 m).
    assert near["sensor_offset_from_best_focus_um"] > 0
    assert at_infinity["sensor_offset_from_best_focus_um"] > 0
