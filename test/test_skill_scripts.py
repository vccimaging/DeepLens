"""Checks for the scripts shipped with the DeepLens agent skill."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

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
    by_wavelength = at_infinity["mtf_tan_sag_by_wavelength_nm"]
    assert set(by_wavelength["field1.0"]) == {"656", "587", "486"}
    values = [v for pairs in by_wavelength.values() for p in pairs.values() for v in p]
    assert at_infinity["mtf_worst_over_rgb"] == min(values)
    fields = at_infinity["mtf_fields"]
    assert set(fields) == {"field0.0", "field0.7", "field1.0"}
    assert fields["field1.0"]["object_angle_deg"] == pytest.approx(34.0)  # target edge
    assert fields["field1.0"]["sensor_y"] > 1.0  # the corner, beyond the half-height
    limit = at_infinity["mtf_diffraction_limited_by_wavelength_nm"]
    assert 0 < limit["587"] < 1
    real = at_infinity["mtf_with_diffraction_by_wavelength_nm"]
    for key, pairs in by_wavelength.items():
        for wvln, pair in pairs.items():
            assert real[key][wvln] == pytest.approx(
                [v * limit[wvln] for v in pair], abs=1e-3
            )
    worst_real = at_infinity["mtf_worst_with_diffraction"]
    assert worst_real == min(
        v for pairs in real.values() for p in pairs.values() for v in p
    )
    assert worst_real < at_infinity["mtf_worst_over_rgb"]

    near = check_design("--mtf-freq", "300", "--object-distance", "20000")
    assert near["object_distance_mm"] == 20000
    assert all(pair is None for pair in near["mtf_tan_sag"].values())
    # The sensor is behind best focus at both distances (focused nearer than 20 m).
    assert near["sensor_offset_from_best_focus_um"] > 0
    assert at_infinity["sensor_offset_from_best_focus_um"] > 0


def start_from_example(out, *extra):
    """Run the example-start script and return its JSON summary."""
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "start_from_example.py"), "--out", str(out)]
        + list(extra),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(result[result.index("{\n") :])


def test_start_from_example_scales_the_closest_example(tmp_path):
    """A 9 mm F/4 40 deg brief starts from the Cooke triplet, scaled to target."""
    summary = start_from_example(
        tmp_path / "triplet", "--foclen", "9", "--fov", "40", "--fnum", "4"
    )
    assert summary["example"] == "cooke.json"
    start = summary["start_lens"]
    assert start["foclen_mm"] == pytest.approx(9.0, rel=1e-3)
    assert start["fnum"] == pytest.approx(4.0, rel=0.01)
    assert start["full_fov_deg"] == pytest.approx(40.0, rel=0.01)
    assert Path(summary["start"]).is_file()


def test_start_from_example_keeps_aspheric_shape_and_bands(tmp_path):
    """Scaling an aspheric lens keeps its field; wavelengths and sensor are written."""
    summary = start_from_example(
        tmp_path / "phone",
        *("--foclen", "2.811", "--fov", "68.26", "--fnum", "2.811"),
        *("--pick", "cellphone68deg.json", "--sensor-res", "1280", "1024"),
        *("--wvln-rgb", "0.65", "0.55", "0.45", "--primary-wvln", "0.55"),
    )
    assert summary["scale"] == pytest.approx(0.5, rel=5e-3)  # f shifts with the band
    assert summary["start_lens"]["full_fov_deg"] == pytest.approx(68.26, rel=0.01)
    saved = json.loads(Path(summary["start"]).read_text())
    assert saved["wvln_rgb"] == [0.65, 0.55, 0.45] and saved["primary_wvln"] == 0.55
    assert saved["sensor_res"] == [1280, 1024]


def test_examples_invalid_in_the_band_are_not_picked(tmp_path):
    """Plastic phone lenses stop at 0.75 um, so a 470-800 nm band skips them."""
    band = ("--wvln-rgb", "0.8", "0.6", "0.47", "--primary-wvln", "0.6")
    targets = ("--foclen", "4", "--fov", "70", "--fnum", "2.4")
    summary = start_from_example(tmp_path / "band", *targets, *band)
    assert not summary["example"].startswith("cellphone")
    with pytest.raises(subprocess.CalledProcessError) as error:
        start_from_example(
            tmp_path / "forced", *targets, *band, "--pick", "cellphone80deg.json"
        )
    assert "cannot work at the requested wavelengths" in error.value.stderr


def skill_prescription_example(tmp_path):
    """Save recipe E's hand-written JSON from SKILL.md and return its path."""
    text = (SCRIPTS.parent / "SKILL.md").read_text()
    recipe = text[text.index("### E. Write a prescription by hand") :]
    start = recipe.index("```json\n") + len("```json\n")
    block = recipe[start : recipe.index("\n```", start)]
    path = tmp_path / "mwir.json"
    path.write_text(block)
    return path


def test_hand_written_prescription_in_the_skill_loads_as_stated(tmp_path):
    """Recipe E's example loads at the focal length and F-number the text states."""
    import torch

    from deeplens import GeoLens

    lens = GeoLens(str(skill_prescription_example(tmp_path)), dtype=torch.float64)
    assert float(lens.foclen) == pytest.approx(99.3, abs=0.1)
    assert float(lens.fnum) == pytest.approx(3.97, abs=0.01)
    assert [w for w in lens.wvln_rgb] == [5.0, 4.0, 3.0]
    # The last d_next puts the sensor near best focus for infinity.
    best = float(lens.calc_sensor_plane(depth=float("inf")))
    assert abs(float(lens.d_sensor) - best) < 0.1


def test_start_from_a_hand_written_prescription(tmp_path):
    """--start prepares the user's own lens (Plane surfaces included) for the targets."""
    summary = start_from_example(
        tmp_path / "start",
        *("--start", str(skill_prescription_example(tmp_path))),
        *("--foclen", "60", "--fov", "12", "--fnum", "2.5"),
        *("--wvln-rgb", "5.0", "4.0", "3.0", "--primary-wvln", "4.0"),
    )
    assert summary["example"].endswith("mwir.json")
    start = summary["start_lens"]
    assert start["foclen_mm"] == pytest.approx(60.0, rel=1e-3)
    assert start["fnum"] == pytest.approx(2.5, rel=0.01)
    assert start["full_fov_deg"] == pytest.approx(12.0, rel=0.01)
    assert start["materials"] == ["germanium", "sapphire", "silicon"]


def test_cpu_optimization_is_capped_at_a_smoke_test(tmp_path):
    """Long CPU runs are refused instead of grinding without improving a design."""
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "optimize_lens.py"), LENS, str(tmp_path)]
        + ["--device", "cpu", "--iterations", "200"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "smoke test of at most 20 iterations" in result.stderr
