"""Thermal reconstruction uses only explicitly stored numeric geometry."""

import pytest

from addons.deeplens_thermal import (
    ThermalModel,
    load_zmx_reference,
    read_thermal,
    update_thermal,
)

HOT = """MODE SEQ
UNIT MM
ENVD 65 1 1
ENPD 5
WAVL 0.55
PWAV 1
SURF 0
  TYPE STANDARD
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.024
  GLAS N-BK7
  DISZ 3.1
  DIAM 5.2
SURF 2
  TYPE STANDARD
  CURV -0.024
  TCED 11 0 0
  DISZ 38
  DIAM 5.2
SURF 3
  TYPE STANDARD
  CURV 0
  DISZ 0
  DIAM 3
GTCE 1 0 0 0
MNUM 2
TEMP 0 1 20
TEMP 0 2 65
PRES 0 1 1
PRES 0 2 1
CRVT 1 1 0.025
CRVT 1 2 0.024 4
CRVT 2 1 -0.025
CRVT 2 2 -0.024 4
THIC 1 1 3
THIC 1 2 3.1
THIC 2 1 37
THIC 2 2 38
SDIA 1 1 5
SDIA 1 2 5.2
SDIA 2 1 5
SDIA 2 2 5.2
GLSS 1 1 "N-BK7"
GLSS 1 2 "N-BK7" 2
"""


def test_stored_hot_prescription_uses_reference_without_touching_source(tmp_path):
    path = tmp_path / "hot.ZMX"
    path.write_bytes(HOT.encode("utf-16"))
    restored = load_zmx_reference(path)
    assert (restored.source_config, restored.reference_config) == (2, 1)
    assert restored.data.temperature_c == 65
    assert restored.assembly.gap_cte_ppm_k == ((1, 11),)
    assert [float(s.c) for s in restored.lens.surfaces] == [0.025, -0.025]
    assert [s.r for s in restored.lens.surfaces] == [5, 5]
    assert float(restored.lens.d_sensor) == 40
    hot = ThermalModel(restored.assembly).apply(restored.lens, 65)
    assert float(hot.surfaces[0].d_next) == pytest.approx(3 * (1 + 7.1e-6 * 45))
    assert path.read_bytes() == HOT.encode("utf-16")


@pytest.mark.parametrize(
    "old,new",
    [
        ("MNUM 2", "MNUM 2 1"),
        ("TEMP 0 1 20", "TEMP 0 1 30"),
        ("TEMP 0 2 65", "TEMP 0 2 20"),
        ("THIC 1 2 3.1", "THIC 1 2 3.3"),
        ("SDIA 2 1 5\n", ""),
        ("CRVT 2 1 -0.025", "CRVT 2 1 -0.025 5"),
        ('GLSS 1 2 "N-BK7"', 'GLSS 1 2 "F2"'),
        ("GTCE 1 0", "GTCE 1 4"),
        ("CRVT 1 1 0.025", "CRVT 1 1 nan"),
        ("UNIT MM", "UNIT IN"),
        ("PRES 0 2 1", "PRES 0 2 1\nTEMP 0 2 65"),
        ("THIC 1 1 3", "THIC 1 1 3\nTHIC 1 1 3"),
        ("MNUM 2", "MNUM 2\nXFIE 0 1 21"),
        ("ENVD 65 1 1", "ENVD 65 1 0"),
    ],
)
def test_incomplete_or_ambiguous_configurations_fail_closed(tmp_path, old, new):
    path = tmp_path / "bad.zmx"
    path.write_text(HOT.replace(old, new))
    with pytest.raises(ValueError):
        load_zmx_reference(path)


def test_simple_nominal_file_works_without_multiconfiguration(tmp_path):
    path = tmp_path / "plain.zmx"
    path.write_text(HOT.split("GTCE")[0].replace("ENVD 65", "ENVD 20"))
    result = load_zmx_reference(path)
    assert result.source_config is None and result.reference_config is None
    assert result.lens.efl > 0
    assert result.lens.surfaces[0].r == 5.2


def test_flat_glass_surface_still_requires_reference_aperture(tmp_path):
    text = (
        HOT.replace("CURV 0.024", "CURV 0")
        .replace("CRVT 1 2 0.024", "CRVT 1 2 0")
        .replace("SDIA 1 1 5\n", "")
        .replace("SDIA 1 2 5.2\n", "")
    )
    path = tmp_path / "flat.zmx"
    path.write_text(text)
    with pytest.raises(ValueError, match="Missing SDIA"):
        load_zmx_reference(path)


@pytest.mark.parametrize(
    "replacement",
    [
        "GTCE 1 70",
        "CSUM 34",
        "TCED 11 2 1",
        "MNUM 2",
        "MNUM 2 1\nXFIE 0 1 20",
    ],
)
def test_nominal_bodies_cannot_bypass_native_checks(tmp_path, replacement):
    path = tmp_path / "nominal.zmx"
    text = HOT.split("GTCE")[0].replace("ENVD 65", "ENVD 20")
    path.write_text(text + replacement + "\n")
    with pytest.raises(ValueError):
        load_zmx_reference(path)


@pytest.mark.parametrize(
    "old,new",
    [
        ("ENVD 65", "ENVD 20"),
        ("TEMP 0 1 20", "TEMP 0 1 20 5"),
        ("PRES 0 2 1", "PRES 0 2 1 2"),
    ],
)
def test_stale_reference_body_or_solved_environment(tmp_path, old, new):
    path = tmp_path / "stale.zmx"
    path.write_text(HOT.replace(old, new))
    with pytest.raises(ValueError, match="disagrees|Only fixed"):
        load_zmx_reference(path)


def test_opticstudio_moff_placeholder_is_not_a_configuration(tmp_path):
    # Regression: OpticStudio writes "MNUM 1 1" and a switched-off MOFF row
    # even in single-configuration files, as in the bundled
    # zemax_double_gaussian.zmx. The MOFF row made the file "coupled", so
    # update_thermal refused to edit it and load_zmx_reference rejected it.
    plain = HOT.split("GTCE")[0].replace("ENVD 65", "ENVD 20")
    path = tmp_path / "saved.zmx"
    path.write_text(plain + 'MNUM 1 1\nMOFF   0   1 "" 0 0 0 1 1 0 0.0 "" 0\n')
    assert read_thermal(path).native_records == ()
    result = load_zmx_reference(path)
    assert result.lens.surfaces[0].r == 5.2
    hot = tmp_path / "hot.zmx"
    update_thermal(path, hot, temperature_c=25)
    assert hot.read_text() == path.read_text().replace("ENVD 20", "ENVD 25")

    data = read_thermal("datasets/lenses/zemax_double_gaussian.zmx")
    assert data.native_records == ()


def test_mps_reference_uses_cpu_double_precision(tmp_path):
    path = tmp_path / "hot.ZMX"
    path.write_text(HOT)
    reference = load_zmx_reference(path, device="mps")
    assert reference.lens.d_sensor.device.type == "cpu"
    assert float(reference.lens.d_sensor) == 40.0
