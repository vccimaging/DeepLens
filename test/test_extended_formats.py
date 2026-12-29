"""Optical and serialization checks for extended sequential prescriptions."""

import math

import pytest
import torch

from deeplens import GeoLens
from deeplens.geometric_surface import Aspheric, ThinLens
from deeplens.phase_surface import Binary2Phase


def _zmx(kind, records, unit="MM", glass="N-BK7", curvature=0.0):
    material = f"GLAS {glass}" if glass else ""
    return f"""UNIT {unit}
ENPD 0.5
YFLN 0 5
SURF 0
TYPE STANDARD
DISZ INFINITY
SURF 1
TYPE {kind}
STOP
CURV {curvature}
DISZ 0.3
DIAM 0.4
{records}
{material}
SURF 2
TYPE STANDARD
DISZ 4
CURV -0.02
DIAM 0.45
SURF 3
TYPE STANDARD
DIAM 0.5
"""


def _load(tmp_path, text, suffix="zmx", **kwargs):
    source = tmp_path / f"lens.{suffix}"
    source.write_text(text)
    lens = GeoLens(device="cpu", dtype=torch.float64, **kwargs)
    getattr(lens, f"read_lens_{suffix}")(source)
    return lens


def test_air_paraxial_power_and_roundtrip(tmp_path):
    text = _zmx("PARAXIAL", "PARM 1 5\nPARM 2 1", "CM", glass="")
    text = text.replace("CURV -0.02", "CURV 0")
    lens = _load(tmp_path, text, extended_formats=True)
    assert isinstance(lens.surfaces[0], ThinLens)
    assert lens.surfaces[0].f.item() == 50
    assert lens.calc_foclen() == pytest.approx(50)
    path = tmp_path / "mm.zmx"
    lens.write_lens_zmx(path)
    assert "TYPE PARAXIAL" in path.read_text()
    reread = GeoLens(device="cpu").read_lens_zmx(path)
    assert reread.surfaces[0].is_aperture
    assert reread.calc_foclen() == pytest.approx(50)


@pytest.mark.parametrize(
    "kind,records",
    [
        ("EVENASPH", "PARM 1 0.1\nPARM 2 -0.025"),
        ("XASPHERE", "XDAT 1 2\nXDAT 2 0.5\nXDAT 3 0.025\nXDAT 4 -0.0015625"),
        ("XOSPHERE", "XDAT 1 5\nXDAT 2 0.5\nXDAT 4 0.025\nXDAT 6 -0.0015625"),
    ],
)
@pytest.mark.parametrize(
    "unit,mm", [("MM", 1.0), ("CM", 10.0), ("IN", 25.4), ("METER", 1000.0)]
)
def test_zemax_polynomial_and_layout_scale(tmp_path, kind, records, unit, mm):
    lens = _load(
        tmp_path, _zmx(kind, records, unit, curvature=0.2), extended_formats=True
    )
    face = lens.surfaces[0]
    assert isinstance(face, Aspheric)
    assert face.r == pytest.approx(0.4 * mm)
    assert face.d_next.item() == pytest.approx(0.3 * mm)
    assert lens.r_sensor == pytest.approx(0.5 * mm)
    assert lens.enpd == pytest.approx(0.5 * mm)
    u = torch.tensor([0.0, 0.1, 0.2, 0.39], dtype=torch.float64)
    z = 0.2 * u**2 / (1 + torch.sqrt(1 - 0.04 * u**2)) + 0.1 * u**2 - 0.025 * u**4
    torch.testing.assert_close(face.sag(u * mm, 0.0), z * mm, rtol=1e-12, atol=1e-14)
    path = tmp_path / "mm.zmx"
    lens.write_lens_zmx(path)
    converted = GeoLens(dtype=torch.float64, device="cpu").read_lens_zmx(path)
    torch.testing.assert_close(
        converted.surfaces[0].sag(u * mm, 0.0), z * mm, rtol=1e-12, atol=1e-14
    )


QCON = 'XDAT 1 1\nXDAT 2 8\nXDAT 3 0.4\nXDAT 4 0.001 0 0 1 0 0 ""\nXDAT 5 -0.0002\nXDAT 6 3e-5\nXDAT 11 7e-8'


def test_forbes_qcon_sag_and_roundtrip(tmp_path):
    lens = _load(tmp_path, _zmx("QED_TYPE", QCON, "CM"), extended_formats=True)
    # Independent evaluation of P_m^(0,4)(2u²-1) via Jacobi recurrence.
    u = torch.linspace(0, 1, 11, dtype=torch.float64)
    t = 2 * u**2 - 1
    prev, curr = torch.ones_like(t), 3 * t - 2
    height = 0.001 * prev - 0.0002 * curr
    for m in range(2, 8):
        a = 2 * m + 4
        prev, curr = (
            curr,
            ((a - 1) * (a * (a - 2) * t - 16) * curr - 2 * (m - 1) * (m + 3) * a * prev)
            / (2 * m * (m + 4) * (a - 2)),
        )
        if m == 2:
            height += 3e-5 * curr
    height += 7e-8 * curr
    expected = 10 * u**4 * height
    path = tmp_path / "qcon.zmx"
    lens.write_lens_zmx(path)
    converted = GeoLens(device="cpu", dtype=torch.float64).read_lens_zmx(path)
    for face in (lens.surfaces[0], converted.surfaces[0]):
        torch.testing.assert_close(
            face.sag(4 * u, 0.0), expected, rtol=2e-12, atol=1e-14
        )


@pytest.mark.parametrize(
    "kind,records",
    [
        ("QED_TYPE", QCON.replace("1 1\n", "1 0\n")),
        ("QED_TYPE", QCON.replace("2 8", "2 9") + "\nXDAT 12 1e-6"),
        ("QED_TYPE", QCON + "\nPZUP 4 1 0"),
        ("QED_TYPE", QCON.replace("0 0 1 0", "0 2 1 0")),
        ("QED_TYPE", QCON.replace("3 0.4", "3 0")),
        ("XOSPHERE", "XDAT 1 3\nXDAT 2 5\nXDAT 5 0.00002"),
        ("XOSPHERE", "XDAT 1 3\nXDAT 2 5\nXDAT 5 1e-400"),
        ("PARAXIAL", "PARM 1 20"),
        ("BINARY_2", "PARM 0 -1\nXDAT 1 7\nXDAT 2 1\nXDAT 9 1"),
    ],
)
def test_unsupported_surface_does_not_replace_lens(tmp_path, kind, records):
    lens = _load(tmp_path, _zmx("STANDARD", ""))
    saved = lens.surfaces
    path = tmp_path / "bad.zmx"
    path.write_text(_zmx(kind, records))
    with pytest.raises((NotImplementedError, ValueError)):
        lens.read_lens_zmx(path)
    assert lens.surfaces is saved


@pytest.mark.parametrize("mode,first", [("RDM Y", "5"), ("RDM NO", "0.2")])
@pytest.mark.parametrize("unit,mm", [("DIM M", 1.0), ("DDM C", 10.0), ("DIM I", 25.4)])
def test_codev_modes_units_and_overrides(tmp_path, mode, first, unit, mm):
    text = f"""{unit};{mode}; EPD 1; YIM 0 0.7
SO 0 4; THI 7
S {first} 0.1 N-BK7; STO; THI 0.2; CIR 0.7; ASP; A 0.001 J -0.0004
S -0.2 1; REX 0.5; REY 0.5; RDY -5
S 0.0 3 N-BK7; CUY 0.05
SI 0
GO
"""
    lens = _load(tmp_path, text, "seq", extended_formats=True)
    a, b, c = lens.surfaces
    assert lens.enpd == pytest.approx(mm)
    assert lens.obj_depth == pytest.approx(-7 * mm)
    assert lens.r_sensor == pytest.approx(0.7 * mm)
    assert a.r == pytest.approx(0.7 * mm)
    assert a.c.item() == pytest.approx(0.2 / mm, rel=1e-12)
    assert a.d_next.item() == pytest.approx(0.2 * mm, rel=1e-12)
    assert a.ai4.item() == pytest.approx(0.001 / mm**3, rel=1e-12)
    assert a.ai20.item() * mm**19 == pytest.approx(-0.0004, rel=1e-12)
    assert b.c.item() == pytest.approx(-0.2 / mm)
    assert b.w == pytest.approx(mm)
    assert c.c.item() == pytest.approx(0.05 / mm)
    assert c.r == pytest.approx(mm / 2)


@pytest.mark.parametrize(
    "command", ["EPD 8;DIM I", "DIM M;DIM C", "DIM CM;RDM INVALID", "DIM FT"]
)
def test_invalid_unit_or_mode_is_rejected(tmp_path, command):
    with pytest.raises((ValueError, NotImplementedError)):
        _load(
            tmp_path,
            command + ";SO 0 500; S 0.1 1 N-BK7; CIR 4; SI; CIR 4",
            "seq",
            extended_formats=True,
        )


def test_phase_order_survives_zemax_codev_and_json(tmp_path):
    text = _zmx(
        "BINARY_2", "PARM 0 -2\nXDAT 1 2\nXDAT 2 0.5\nXDAT 3 -0.52\nXDAT 4 0.017", "CM"
    )
    lens = _load(tmp_path, text, extended_formats=True)
    lens.post_computation()
    x = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)
    expected = 2 * (-0.52) * x / 5**2 + 4 * 0.017 * x**3 / 5**4
    for ext in ("zmx", "seq", "json"):
        path = tmp_path / f"phase.{ext}"
        getattr(lens, f"write_lens_{ext}")(path)
        other = GeoLens(str(path), device="cpu", dtype=torch.float64)
        phase = other.surfaces[0]
        assert isinstance(phase, Binary2Phase)
        assert phase.diffraction_order == -2
        assert phase.mat2.name == "n-bk7" and phase.is_aperture
        assert phase.r == pytest.approx(4.0)
        torch.testing.assert_close(
            phase.dphi_dxy(x, 0.0)[0], expected, rtol=1e-9, atol=1e-12
        )


def test_codev_plane_doe_power_and_clear_aperture(tmp_path):
    seq = "EPD 4; YAN 0 5; SO 0 1e10; S 0 10; STO; DIF DOE; HOR -2; HCT R; HCO C1 0.001; HWL 500; REY 2; REX 2; SI; CIR 1"
    lens = _load(tmp_path, seq, "seq")
    face = lens.surfaces[0]
    assert face.is_square
    assert face.paraxial_power(1, 1, 0.5).item() == pytest.approx(0.004)
    path = tmp_path / "square.zmx"
    lens.write_lens_zmx(path)
    restored = GeoLens(device="cpu", dtype=torch.float64).read_lens_zmx(path)
    assert restored.surfaces[0].w == pytest.approx(4)


def _parallel_rays():
    from deeplens import Ray

    return Ray(
        torch.tensor([[0.0, 0.0, -1.0], [1.0, 0.0, -1.0]], dtype=torch.float64),
        torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float64),
        wvln=0.55,
    )


def test_paraxial_lens_focuses_a_collimated_bundle(tmp_path):
    text = _zmx("PARAXIAL", "PARM 1 50\nPARM 2 1", glass="")
    text = (
        text[: text.index("SURF 2")]
        .replace("DIAM 0.4", "DIAM 4")
        .replace("DISZ 0.3", "DISZ 50")
    )
    path = tmp_path / "focus.zmx"
    path.write_text(text + "SURF 2\nTYPE STANDARD\nDIAM 2\n")
    lens = GeoLens(str(path), device="cpu", dtype=torch.float64)
    rays = lens.trace2sensor(_parallel_rays())
    assert rays.is_valid.all()
    torch.testing.assert_close(
        rays.o[:, 0], torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0
    )
    assert lens.fnum == pytest.approx(50 / 8)


def test_explicit_codev_baffle_clips_without_moving_the_stop(tmp_path):
    path = tmp_path / "baffle.seq"
    path.write_text("""RDM; DIM M; EPD 8; SO 0 1e10
S 50 5 N-BK7; CIR 4; STO
S -50 5; CIR 6
S 0 40; CIR 0.25
SI; CIR 5
GO
""")
    old = GeoLens(str(path), device="cpu", dtype=torch.float64)
    lens = GeoLens(str(path), device="cpu", dtype=torch.float64, extended_formats=True)
    assert lens.foclen == pytest.approx(old.foclen)
    assert lens.fnum == pytest.approx(old.fnum)
    assert lens.d_sensor.item() == old.d_sensor.item() == 50.0
    assert old.trace2sensor(_parallel_rays()).is_valid.tolist() == [1.0, 1.0]
    assert lens.trace2sensor(_parallel_rays()).is_valid.tolist() == [1.0, 0.0]
    assert lens.aper_idx == 0
    copied = tmp_path / "reloaded.seq"
    lens.write_lens_seq(copied)
    lens.read_lens(str(copied))
    assert lens.trace2sensor(_parallel_rays()).is_valid.tolist() == [1.0, 0.0]


def test_codev_unrepresentable_terms_rejected(tmp_path):
    path = tmp_path / "overflow.seq"
    path.write_text(
        "DIM I; RDM; EPD 2; SO 0 10; S 8 1 N-BK7; STO; ASP; A 1e-400; S -8 10; SI; CIR 1"
    )
    with pytest.raises(ValueError):
        GeoLens(device="cpu", dtype=torch.float32, extended_formats=True).read_lens_seq(
            path
        )


def test_codev_round_off_term_loads_in_float32(tmp_path):
    # J 1e-39 per inch^19 underflows float32 once converted to mm, but it
    # adds 25.4 * 1e-39 mm of sag at the 1 inch rim, far below the 1e-6 mm
    # round-off threshold. It loaded before 8dff806 and loads again.
    path = tmp_path / "round_off.seq"
    path.write_text(
        "DIM I; RDM; EPD 2; SO 0 10; S 8 1 N-BK7; STO; ASP; J 1e-39; S -8 10; SI; CIR 1"
    )
    lens = GeoLens(device="cpu", dtype=torch.float32, extended_formats=True)
    lens.read_lens_seq(path)
    assert abs(lens.surfaces[0].ai20.item()) < 1e-38


def test_xosphere_unrepresentable_rim_rejected(tmp_path):
    text = _zmx("XOSPHERE", "XDAT 1 30\nXDAT 2 4\nXDAT 32 0.00001")
    path = tmp_path / "overflow.zmx"
    path.write_text(text.replace("DIAM 0.4", "DIAM 200"))
    with pytest.raises(ValueError):
        GeoLens(device="cpu").read_lens_zmx(path)


@pytest.mark.parametrize(
    "part",
    [
        "HOR 1.2",
        "HCT X",
        "HWL 0",
        "HCO C7 0.02",
        "HCO C2 bad",
        "CUY 0.1",
        "ASP; A 0.0001",
    ],
)
def test_doe_rejects_unsupported_phase_and_substrate(tmp_path, part):
    text = f"EPD 4; SO 0 1e10; S 0 3; DIF DOE; HCO C1 1e-3; {part}; SI; CIR 1"
    with pytest.raises((ValueError, NotImplementedError)):
        _load(tmp_path, text, "seq")


def test_codev_radius_toggle_preserves_effective_focal_length(tmp_path):
    path = tmp_path / "lens.seq"
    physical = "EPD 8; SO 0 1e10; S 50 5 N-BK7; STO; CIR 4; S -50 45; CIR 6; SI; CIR 5"
    path.write_text("DIM MM; RDM;" + physical)
    regular = GeoLens(str(path), device="cpu", dtype=torch.float64)
    path.write_text(
        "DIM C; RDM N; EPD 0.8; SO 0 1e10; S 0.2 0.5 N-BK7; STO; CIR 0.4; RDM; S -5 4.5; CIR 0.6; SI; CIR 0.5"
    )
    extended = GeoLens(
        str(path), device="cpu", dtype=torch.float64, extended_formats=True
    )
    assert extended.foclen == pytest.approx(regular.foclen, rel=1e-12)
    assert extended.fnum == pytest.approx(regular.fnum, rel=1e-12)
    torch.testing.assert_close(
        extended.trace2sensor(_parallel_rays()).o,
        regular.trace2sensor(_parallel_rays()).o,
    )


def test_paraxial_collimator_keeps_its_object_plane(lenses_dir):
    from pathlib import Path

    lens = GeoLens(str(Path(lenses_dir) / "zemax_double_gaussian.zmx"), device="cpu")
    assert isinstance(lens.surfaces[0], ThinLens)
    assert lens.obj_depth == pytest.approx(-100.0)
