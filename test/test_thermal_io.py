"""Thermal file exchange independent of nominal geometry and vendor solves."""

from dataclasses import replace

import pytest
import torch

from addons.deeplens_thermal import (
    SurfaceTCE,
    ThermalConfig,
    ThermalData,
    ThermalModel,
    read_thermal,
    update_thermal,
    write_thermal,
)
from deeplens import GeoLens


@pytest.fixture
def lens():
    return GeoLens(
        "datasets/lenses/singlet/example1.json", device="cpu", dtype=torch.float64
    )


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "utf-16-be"])
def test_solved_prescription_is_preserved_without_loading_geometry(
    tmp_path, lens, encoding
):
    source = tmp_path / "vendor.ZMX"
    target = tmp_path / "copy.zmx"
    text = """NAME independent example
ENVD 1e2 1 1
SURF 1
  TYPE UNKNOWN
  GLAS GLASS_A
SURF 2
  GLAS GLASS_B
  TCED 16.4 0 0
GTCE 1 0 0
MNUM 2
TEMP 0 1 20 0 0 0 1 1 1 0 0
PRES 0 2 1
TEMP 0 2 100
PRES 0 1 0.8
THIC 2 2 4.5 4 0 0 1 2 1 0 0
"""
    raw = text.replace("\n", "\r\n").encode(encoding)
    if encoding == "utf-16-be":
        raw = b"\xfe\xff" + raw
    source.write_bytes(raw)
    data = read_thermal(source)
    assert data.temperature_c == 100
    assert data.pressure_atm == 1
    assert data.adjust_index is True
    assert data.config_count == 2
    assert data.active_config is None
    assert data.surface_tce == (SurfaceTCE(2, 16.4),)
    assert data.configs == (ThermalConfig(1, 20, 0.8), ThermalConfig(2, 100, 1))
    assert data.native_records[0] == "GTCE 1 0 0"
    assert data.native_records[-1] == "THIC 2 2 4.5 4 0 0 1 2 1 0 0"
    update_thermal(source, target)
    assert target.read_bytes() == raw
    with pytest.raises(ValueError, match="coupled"):
        update_thermal(source, source, temperature_c=25)
    with pytest.raises(ValueError, match="native"):
        write_thermal(lens, target, data)
    assert source.read_bytes() == target.read_bytes() == raw
    with pytest.raises(ValueError, match="70"):
        ThermalModel().apply(lens, data.temperature_c)


def test_last_environment_is_global_and_ordered_operands_are_retained(tmp_path):
    path = tmp_path / "zones.zmx"
    rows = ("TEMP 0 1 65", "PRES 0 1 0", "THIC 5 1 8", "TEMP 0 1 20", "PRES 0 1 1")
    path.write_text("MNUM 1 1\n" + "\n".join(rows))
    data = read_thermal(path)
    assert data.native_records == rows
    assert data.configs == (ThermalConfig(1, 20, 1),)


def test_unspecified_conditions_are_not_inferred(tmp_path):
    path = tmp_path / "zoom.zmx"
    path.write_text("MNUM 3 2\n")
    data = read_thermal(path)
    assert data == ThermalData(config_count=3, active_config=2, file_format="zmx")
    path.write_text("MNUM 3\nTEMP 0 3 -40\n")
    assert read_thermal(path).configs == (ThermalConfig(3, -40),)
    seq = tmp_path / "blank.seq"
    seq.write_text("TIT 'TEM 20'; SO 0 1e12\n")
    assert read_thermal(seq) == ThermalData(file_format="seq")
    with pytest.raises(ValueError, match="no temperature"):
        update_thermal(seq, seq, temperature_c=20)


def test_codev_temperature_pressure_and_exact_literal_replacement(tmp_path):
    path = tmp_path / "vendor.SEQ"
    raw = (
        "TITLE 'café ! TEM 99;'; PRV; PWL 500; TEM 1.5; END\r\n"
        "  ! PRE 0 ; ATP N\r\n"
        'teM & ! unit\r\n! comment\r\n  24.0; pre 380; ATP yes; INI "TEM 8"\r\n'
        "  SO 0 1e12\r\nGO\r\n"
    ).encode("latin-1")
    path.write_bytes(raw)
    assert read_thermal(path) == ThermalData(24, 0.5, True, file_format="seq")
    update_thermal(path, path, temperature_c=-5, pressure_atm=1.25, adjust_index=False)
    assert path.read_bytes() == raw.replace(b"24.0", b"-5").replace(
        b"380", b"950"
    ).replace(b"yes", b"N")
    assert read_thermal(path) == ThermalData(-5, 1.25, False, file_format="seq")


def test_codev_operating_conditions_use_separate_all_surface_commands(tmp_path, lens):
    path = tmp_path / "environment.seq"
    data = ThermalData(
        22,
        1,
        True,
        file_format="seq",
        surface_temperature_c=55,
        surface_pressure_atm=0.5,
    )
    write_thermal(lens, path, data)
    assert read_thermal(path) == data
    text = path.read_text()
    assert (
        text.index("SI ")
        < text.index("TMS SA 55")
        < text.index("PRS SA 380")
        < text.index("GO ")
    )
    loaded = GeoLens(str(path), device="cpu", dtype=torch.float64)
    assert loaded.efl == pytest.approx(lens.efl, rel=1e-5)
    update_thermal(path, path, surface_temperature_c=-15, surface_pressure_atm=0)
    assert read_thermal(path) == replace(
        data, surface_temperature_c=-15, surface_pressure_atm=0
    )
    with pytest.raises(ValueError, match="surface conditions"):
        write_thermal(lens, path.with_suffix(".zmx"), replace(data, file_format=None))


def test_codev_local_conditions_remain_distinct_from_reference_air(tmp_path):
    source = tmp_path / "local.seq"
    source.write_text(
        "TEM 22; PRE 760; ATP Y\nZOO TMS; TMS SA Z1 40; PRS S1..3 Z2 PRE\n"
    )
    data = read_thermal(source)
    assert (data.temperature_c, data.pressure_atm) == (22, 1)
    assert data.native_records == ("ZOO TMS", "TMS SA Z1 40", "PRS S1..3 Z2 PRE")
    with pytest.raises(ValueError, match="coupled"):
        update_thermal(source, source, temperature_c=35)


@pytest.mark.parametrize(
    "rows",
    [
        ("TMS SA 55", "TMS SA TEM"),
        ("TMS SA 55", "TMS S2 80"),
        ("TMS SA 55", "PRS SA 760", "TMS SA Z2 60"),
        ("ZOO TMS", "TMS SA 55"),
        ("PRS SA 380", "PRS SA PRE"),
        ("PRS SA 380", "PRS S2 760"),
        ("ZOO PRS", "PRS SA 380"),
        ("TMS SA 55", "TMS SA 60"),
    ],
)
def test_codev_mixed_surface_scopes_retain_all_commands(tmp_path, rows):
    path = tmp_path / "scoped.seq"
    path.write_text("TEM 22; PRE 760\n" + "; ".join(rows))
    data = read_thermal(path)
    assert data.surface_temperature_c is data.surface_pressure_atm is None
    assert data.native_records == rows
    assert (data.temperature_c, data.pressure_atm) == (22, 1)
    with pytest.raises(ValueError, match="coupled"):
        update_thermal(path, path, pressure_atm=0.5)


def test_legacy_zemax_ansi_header_edit(tmp_path):
    path = tmp_path / "legacy.zmx"
    raw = b"NAME 20\xb0C singlet\r\nENVD 20 1 1\r\n"
    path.write_bytes(raw)
    assert read_thermal(path).temperature_c == 20
    update_thermal(path, path, temperature_c=25)
    assert path.read_bytes() == raw.replace(b"ENVD 20", b"ENVD 25")


def test_edit_single_environment_keeps_original_encoding_and_spacing(tmp_path):
    path = tmp_path / "single.zmx"
    raw = "NAME ΔT\r\n  ENVD  2.0E+1  1 0\r\nSURF 2\r\n  TCED 17 0 0\r\n"
    path.write_bytes(raw.encode("utf-16"))
    update_thermal(path, path, temperature_c=32.5, pressure_atm=0, adjust_index=True)
    assert path.read_bytes() == raw.replace("2.0E+1  1 0", "32.5  0 1").encode("utf-16")
    with pytest.raises(ValueError, match="formats"):
        update_thermal(path, path.with_suffix(".seq"))


@pytest.mark.parametrize("suffix", ["zmx", "seq"])
def test_fresh_nominal_exports_roundtrip_optics_and_metadata(lens, tmp_path, suffix):
    path = tmp_path / f"design.{suffix}"
    data = ThermalData(25, 0.75, True, file_format=suffix)
    if suffix == "zmx":
        data = replace(
            data,
            surface_tce=(SurfaceTCE(2, 23.5),),
            configs=(ThermalConfig(1, 10, 1), ThermalConfig(2, 25, 0.75)),
            config_count=2,
            active_config=2,
        )
    write_thermal(lens, path, data)
    assert read_thermal(path) == data
    text = path.read_text()
    if suffix == "zmx":
        assert "ENVD 25 0.75 1" in text
        assert "TEMP 0 1 10 0 0 0 1 1 1 0 0" in text
        assert "PRES 0 2 0.75" in text
        assert text.index("SURF 2") < text.index("TCED 23.5 0 0") < text.index("SURF 3")
    else:
        assert text.index("WTW ") < text.index("TEM   25") < text.index("INI ")
        assert "PRE   570" in text and "ATP   Y" in text
    loaded = GeoLens(str(path), device="cpu", dtype=torch.float64)
    assert loaded.efl == pytest.approx(lens.efl, rel=1e-5)
    assert float(loaded.d_sensor) == pytest.approx(float(lens.d_sensor))
    assert len(loaded.surfaces) == len(lens.surfaces)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="reference"):
        write_thermal(ThermalModel().apply(lens, 50), path, data)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "suffix,records",
    [
        ("zmx", "ENVD 0 -1 1"),
        ("zmx", "ENVD 0 1 2"),
        ("zmx", "ENVD 20 nan 1"),
        ("zmx", "ENVD 20 1 0\nENVD 21 1 0"),
        ("zmx", "MNUM 2 3"),
        ("zmx", "MNUM 0"),
        ("zmx", "MNUM 1\nTEMP 0 2 10"),
        ("zmx", "TCED 7 0 0"),
        ("zmx", "MNUM 1\nPRES 0 1 -1\nPRES 0 1 2"),
        ("zmx", "PRES 0 1 1"),
        ("seq", "TEM Z1 10"),
        ("seq", "TEM 10; TEM 20"),
        ("seq", "TEM nan"),
        ("seq", "PRE -1"),
        ("seq", "ATP maybe"),
        ("seq", "PRV\nTEM 55"),
        ("seq", "TEM &"),
        ("zos", "TEM 20"),
    ],
)
def test_malformed_or_unsupported_data(tmp_path, suffix, records):
    path = tmp_path / f"bad.{suffix}"
    path.write_text(records)
    with pytest.raises(ValueError):
        read_thermal(path)


@pytest.mark.parametrize(
    "suffix, data",
    [
        ("seq", ThermalData(temperature_c=20, surface_tce=(SurfaceTCE(1, 7),))),
        ("seq", ThermalData(20, 1, True, file_format="zmx")),
        ("zmx", ThermalData(temperature_c=20)),
        ("zmx", ThermalData(20, 1, True, surface_tce=(SurfaceTCE(3, 5),))),
        ("zmx", ThermalData(20, 1, True, configs=(ThermalConfig(1, 25),))),
        ("zmx", ThermalData(20, 1, True, configs=(ThermalConfig(2, 25),))),
    ],
)
def test_invalid_exports_preserve_destination(lens, tmp_path, suffix, data):
    path = tmp_path / f"existing.{suffix}"
    path.write_bytes(b"original")
    with pytest.raises(ValueError):
        write_thermal(lens, path, data)
    assert path.read_bytes() == b"original"
