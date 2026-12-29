"""Checks for the scripts shipped with the DeepLens agent skill."""

import json
import math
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


def test_check_design_marks_unmeasured_fields_unavailable():
    """A target beyond the usable field cannot earn zero spot size or zero MTF."""
    report = check_design("--fov", "160", "--mtf-freq", "100")
    edge = report["spot_at_target_fields"]["fov1.0"]
    assert edge["throughput"] == 0
    assert edge["rms_um"] is None and edge["rms_px"] is None
    assert report["mtf_tan_sag"]["field0.0"] is not None
    assert report["mtf_tan_sag"]["field1.0"] is None
    assert report["mtf_worst_over_rgb"] is None
    assert report["mtf_worst_with_diffraction"] is None
    assert not report["distortion_complete"]
    assert 80.0 in report["missing_distortion_angles_deg"]
    assert report["max_abs_distortion_pct"] is None
    assert math.isfinite(report["max_abs_measured_distortion_pct"])


def test_analysis_mtf_uses_full_diagonal_angle(tmp_path):
    """The numeric edge row uses the same field as the RF24 MTF plot."""
    path = "datasets/lenses/camera/rf24mm_f1.8.json"
    output = subprocess.run(
        [sys.executable, str(SCRIPTS / "analyze_lens.py"), path, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    report = json.loads(output[output.index("{\n") :])
    edge = report["mtf_fields"]["field1.0"]
    assert edge["object_angle_deg"] == pytest.approx(
        report["full_fov_deg"] / 2, abs=0.01
    )
    assert edge["sensor_y"] > 1
    # At Nyquist/4, this lens's sagittal MTF is about 0.32 at the corner,
    # but about 0.70 at normalized y = 1.
    _, sagittal = report["mtf_tan_sag"]["field1.0"]["8_cyc_per_mm"]
    assert 0.2 < sagittal < 0.5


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


def test_unsupported_thin_lens_is_not_scaled_as_a_plane(tmp_path):
    src = tmp_path / "thin.json"
    src.write_text(
        json.dumps(
            {
                "surfaces": [
                    {"type": "ThinLens", "r": 5, "d_next": 50, "f": 50, "mat2": "air"}
                ],
                "r_sensor": 5.0,
                "sensor_res": [1000, 1000],
            }
        )
    )
    with pytest.raises(subprocess.CalledProcessError) as error:
        start_from_example(
            tmp_path,
            "--start",
            str(src),
            "--foclen",
            "100",
            "--fov",
            "10",
            "--fnum",
            "5",
        )
    assert "ThinLens" in error.value.stderr
    assert not (tmp_path / "start.json").exists()


def test_scaling_preserves_aperture_geometry_and_offsets(tmp_path):
    src = tmp_path / "offset.json"
    data = json.loads(Path("datasets/lenses/singlet/example1.json").read_text())
    data["enpd"] = 10.0
    data["surfaces"][1].update(pos_xy=[0.05, -0.03], is_square=True)
    src.write_text(json.dumps(data))
    summary = start_from_example(
        tmp_path, "--start", str(src), "--foclen", "80", "--fov", "8", "--fnum", "5"
    )
    saved = json.loads(Path(summary["start"]).read_text())
    assert saved["foclen"] == pytest.approx(80)
    assert saved["enpd"] == pytest.approx(16, rel=0.002)
    rear = saved["surfaces"][1]
    assert rear["is_square"]
    assert rear["r"] == pytest.approx(5 * summary["scale"], rel=1e-4)
    assert rear["pos_xy"] == pytest.approx(
        [0.05 * summary["scale"], -0.03 * summary["scale"]], rel=1e-4
    )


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


@pytest.mark.parametrize("iterations", ["0", "-5"])
def test_optimization_needs_at_least_one_iteration(tmp_path, iterations):
    # Regression: --iterations -5 exited 0 after no optimization step, yet
    # wrote final_lens.json from a lens the setup had already changed.
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "optimize_lens.py"), LENS, str(tmp_path)]
        + ["--device", "cpu", "--iterations", iterations],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "--iterations must be at least 1" in result.stderr
    assert not (tmp_path / "final_lens.json").exists()


def test_design_check_working_diffraction_limit(close_focus_lens_file):
    """The 550 nm reference at 1:1 uses the image-side cone."""
    out = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "check_design.py"),
            str(close_focus_lens_file),
            "--foclen",
            "20",
            "--fnum",
            "2",
            "--fov",
            "8",
            "--object-distance",
            "40",
            "--mtf-freq",
            "300",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    data = json.loads(out[out.index("{\n") :])
    assert data["mtf_diffraction_limited_by_wavelength_nm"]["550"] == pytest.approx(
        0.221, abs=0.0005
    )
    for key, geometric in data["mtf_tan_sag_by_wavelength_nm"].items():
        if geometric["550"] is None:
            continue
        cap = data["mtf_fields"][key]["diffraction_limited_by_wavelength_nm"]["550"]
        assert data["mtf_with_diffraction_by_wavelength_nm"][key][
            "550"
        ] == pytest.approx([cap * v for v in geometric["550"]], abs=1e-3)


def test_plugin_example_lenses_match_the_bundled_datasets():
    """The plugin ships its own copies so it works without a checkout; keep
    them byte-identical to datasets/lenses, which the library tests cover."""
    examples = sorted(Path("plugins/deeplens/skills/deeplens/examples").glob("*.json"))
    assert examples
    datasets = {path.name: path for path in Path("datasets/lenses").rglob("*.json")}
    for copy in examples:
        assert copy.read_bytes() == datasets[copy.name].read_bytes(), copy.name
