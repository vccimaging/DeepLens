"""Regression tests for JSON and Zemax optical prescription fidelity."""

import json

import pytest
import torch

from deeplens import GeoLens
from deeplens.geometric_surface import Aspheric, QTypeFreeform, Spheric

C = 0.05458915783827469  # 1/c is not exactly representable, so 1/(1/c) != c


@pytest.mark.parametrize("kind", [Spheric, Aspheric, QTypeFreeform])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_curvature_roundtrip_and_manual_radius_edit(kind, dtype):
    """JSON keeps the exact curvature; an edited `roc` still takes effect."""
    kwargs = dict(
        r=2.0, d_next=torch.tensor(1.234567890123, dtype=dtype), c=C, mat2="air"
    )
    if kind is Aspheric:
        kwargs.update(k=-0.123456789012, ai=[1.23456789012e-8], ai2=2.34567890123e-6)
    if kind is QTypeFreeform:
        kwargs.update(k=-0.5, qm=[1e-4])
    surface = kind(**kwargs)
    data = json.loads(json.dumps(surface.surf_dict()))
    data["d_next"] = torch.tensor(data["d_next"], dtype=dtype)
    restored = kind.init_from_dict(data)
    assert torch.equal(restored.c, surface.c)
    if kind is Aspheric:
        assert torch.equal(restored.k, surface.k)
        assert torch.equal(restored.ai4, surface.ai4)
        assert torch.equal(restored.ai2, surface.ai2)
    data["roc"] = 50.0
    assert kind.init_from_dict(data).c.item() == torch.tensor(0.02, dtype=dtype).item()
    for roc in (0.0, float("inf")):
        data["roc"] = roc
        assert kind.init_from_dict(data).c.item() == 0.0
    del data["roc"]
    assert torch.equal(kind.init_from_dict(data).c, surface.c)


def extended_zmx(count=10, norm=2.5):
    """Use synthetic coefficients, including a nonzero term beyond a16."""
    coeffs = [(-1) ** i * 1e-3 / (10**i) for i in range(10)]
    terms = "\n".join(f"XDAT {i + 3} {a}" for i, a in enumerate(coeffs))
    return (
        f"""UNIT MM
ENPD 1.0
YFLN 0 5 10
SURF 0
TYPE STANDARD
DISZ INFINITY
SURF 1
TYPE XASPHERE
CURV 0.02
CONI -0.75
DIAM 2
DISZ 1
GLAS N-BK7 0 0 1.5168 64.17
XDAT 1 {count}
XDAT 2 {norm}
{terms}
SURF 2
TYPE STANDARD
CURV -0.02
DIAM 2
DISZ 40
SURF 3
TYPE STANDARD
DIAM 3
""",
        coeffs,
    )


def test_extended_asphere_sag_and_export_roundtrip(tmp_path):
    text, coeffs = extended_zmx()
    path = tmp_path / "extended.zmx"
    path.write_text(text)
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.read_lens_zmx(path)
    surface = lens.surfaces[0]
    physical = [a / 2.5 ** (2 * i + 2) for i, a in enumerate(coeffs)]
    assert surface.ai_degree == 9
    assert surface.ai2.item() == physical[0]
    assert surface.ai.tolist() == physical[1:]
    r = torch.tensor([0.1, 0.5, 1.5], dtype=torch.float64)
    expected = 0.02 * r * r / (1 + torch.sqrt(1 - 0.25 * 0.02**2 * r * r))
    expected += sum(a * (r / 2.5) ** (2 * i + 2) for i, a in enumerate(coeffs))
    torch.testing.assert_close(surface._sag(r, r * 0), expected, rtol=1e-14, atol=1e-16)
    exported = tmp_path / "written.zmx"
    lens.write_lens_zmx(exported)
    assert "TYPE XASPHERE" in exported.read_text()
    restored = GeoLens(device="cpu", dtype=torch.float64)
    restored.read_lens_zmx(exported)
    assert torch.equal(restored.surfaces[0].ai, surface.ai)
    assert torch.equal(restored.surfaces[0].ai2, surface.ai2)
    # Exact curvature and high-order terms also survive native JSON.
    lens.post_computation()
    native = tmp_path / "lens.json"
    lens.write_lens_json(native)
    restored = GeoLens(str(native), device="cpu", dtype=torch.float64)
    for original, actual in zip(lens.surfaces, restored.surfaces, strict=True):
        assert torch.equal(original.c, actual.c)
        assert torch.equal(original.d_next, actual.d_next)
    assert torch.equal(restored.surfaces[0].ai, surface.ai)
    assert torch.equal(restored.surfaces[0].ai2, surface.ai2)


@pytest.mark.parametrize("count, norm", [(16, 30.0), (20, 0.05)])
def test_extended_asphere_dtype_limits_preserve_sag_or_refuse(tmp_path, count, norm):
    """Converting the outer term to float32 would produce zero or infinity."""
    text, _ = extended_zmx(count, norm)
    text = text.replace("CURV 0.02", "CURV 0").replace("DIAM 2", f"DIAM {norm}")
    path = tmp_path / "normalized.zmx"
    path.write_text(
        text[: text.index("XDAT 3 ")]
        + f"XDAT {count + 2} 0.1\n"
        + text[text.index("SURF 2") :]
    )
    with pytest.raises(ValueError, match=r"float32.*float64"):
        GeoLens(str(path), device="cpu")

    lens = GeoLens(str(path), device="cpu", dtype=torch.float64)
    x = torch.tensor([norm * 0.99, norm], dtype=torch.float64)
    target = 0.1 * (x / norm) ** (2 * count)
    for fmt in ("json", "zmx"):
        output = tmp_path / f"saved.{fmt}"
        getattr(lens, f"write_lens_{fmt}")(str(output))
        restored = GeoLens(str(output), device="cpu", dtype=torch.float64)
        torch.testing.assert_close(
            restored.surfaces[0].sag(x, torch.zeros_like(x)),
            target,
            rtol=1e-12,
            atol=1e-15,
        )
        with pytest.raises(ValueError, match=r"float32.*float64"):
            GeoLens(str(output), device="cpu")


@pytest.mark.parametrize("count", [8, 9, 10])
def test_zemax_asphere_keeps_square_clip_and_refuses_pose(tmp_path, count):
    """Check both sides of the EVENASPH to XASPHERE transition."""
    text, _ = extended_zmx(count)
    path = tmp_path / "square.zmx"
    text = text.replace("DIAM 2\nDISZ 1", "DIAM 2\nSQAP 1 1 0\nDISZ 1")
    text = "\n".join(
        line
        for line in text.splitlines()
        if not line.startswith("XDAT ") or int(line.split()[1]) <= count + 2
    )
    path.write_text(text)
    lens = GeoLens(str(path), device="cpu", dtype=torch.float64)
    output = tmp_path / "copy.zmx"
    lens.write_lens_zmx(str(output))
    saved = output.read_text()
    assert ("TYPE XASPHERE" if count > 8 else "TYPE EVENASPH") in saved
    assert "SQAP" in saved
    restored = GeoLens(str(output), device="cpu", dtype=torch.float64)
    for surface in (lens.surfaces[0], restored.surfaces[0]):
        assert surface.is_square
        assert surface.is_within_boundary(
            torch.tensor([0.9, 1.1]), torch.tensor([0.9, 0.0])
        ).tolist() == [True, False]
    lens.surfaces[0].pos_x.fill_(1.0)
    with pytest.raises(NotImplementedError, match="decentered"):
        lens.write_lens_zmx(str(output))
    assert output.read_text() == saved


@pytest.mark.parametrize(
    "record",
    [
        "XDAT",
        "XDAT 4",
        "XDAT x 1",
        "XDAT 0 1",
        "XDAT 243 1",
        "XDAT 1 10",
        "XDAT 13 nan",
        "XDAT 13 0.1",
        "XDAT 13 invalid",
    ],
)
def test_extended_asphere_rejects_bad_extra_data(tmp_path, record):
    path = tmp_path / "bad.zmx"
    text, _ = extended_zmx()
    path.write_text(text.replace("SURF 2", f"{record}\nSURF 2"))
    with pytest.raises(ValueError, match="XDAT|XASPHERE"):
        GeoLens(str(path), device="cpu")


@pytest.mark.parametrize("missing", ["XDAT 1 10\n", "XDAT 2 2.5\n"])
def test_extended_asphere_requires_both_header_records(tmp_path, missing):
    path = tmp_path / "bad.zmx"
    text, _ = extended_zmx()
    path.write_text(text.replace(missing, ""))
    with pytest.raises(ValueError, match="XASPHERE"):
        GeoLens(str(path), device="cpu")


def test_extended_asphere_rejects_nonzero_parm(tmp_path):
    path = tmp_path / "mixed.zmx"
    text, _ = extended_zmx()
    path.write_text(text.replace("SURF 2", "PARM 1 0.1\nSURF 2"))
    with pytest.raises(NotImplementedError, match="PARM"):
        GeoLens(str(path), device="cpu")


def test_extended_asphere_upper_limit(tmp_path):
    """Sparse files can declare the full range without overflowing norm**480."""
    path = tmp_path / "limit.zmx"
    text, _ = extended_zmx(240, 5)
    path.write_text(text)
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.read_lens_zmx(path)
    assert lens.surfaces[0].ai480.item() == 0
    lens.write_lens_zmx(path)
    assert "XDAT 1 240\n" in path.read_text()
    path.write_text(text.replace("SURF 2", "XDAT 242 0.1\nSURF 2"))
    with pytest.raises(ValueError, match="a480"):
        lens.read_lens_zmx(path)
    too_many = Aspheric(1.0, 1.0, 0.0, 0.0, [0.0] * 240, "air")
    with pytest.raises(ValueError, match="240"):
        too_many.zmx_str(1, too_many.d_next)


def test_highest_extended_term_roundtrips_and_inactive_terms_are_safe(tmp_path):
    """A 240-term series stays usable at and beyond the old power overflow limit."""
    text, _ = extended_zmx(240, 1)
    path = tmp_path / "highest.zmx"
    text = (
        text[: text.index("XDAT 3 ")] + "XDAT 242 0.01\n" + text[text.index("SURF 2") :]
    )
    path.write_text(text.replace("DIAM 2", "DIAM 1"))
    lens = GeoLens(str(path), device="cpu", dtype=torch.float64)
    lens.write_lens_zmx(path)
    lens.read_lens(str(path))
    assert lens.surfaces[0].ai480.item() == 0.01

    path.write_text(
        text.replace("DIAM 2", "DIAM 5").replace("XDAT 242 0.01", "XDAT 242 0")
    )
    lens.read_lens(str(path))
    assert lens.surfaces[0].get_optimizer_params()
    output = tmp_path / "sparse.seq"
    lens.write_lens_seq(output)
    assert GeoLens(
        str(output), device="cpu", dtype=torch.float64
    ).foclen == pytest.approx(lens.foclen)


def test_nonfinite_asphere_cannot_overwrite_zemax_file(tmp_path):
    path = tmp_path / "extended.zmx"
    text, _ = extended_zmx()
    path.write_text(text)
    lens = GeoLens(str(path), device="cpu")
    lens.surfaces[0].ai20.fill_(float("inf"))
    with pytest.raises(ValueError, match="coefficient"):
        lens.write_lens_zmx(path)
    assert path.read_text() == text


@pytest.mark.parametrize(
    "count,norm", [(-1, 1), (1.5, 1), (241, 1), (10, 0), (10, -1), (10, "nan")]
)
def test_extended_asphere_rejects_invalid_normalization(tmp_path, count, norm):
    path = tmp_path / "bad.zmx"
    path.write_text(extended_zmx(count, norm)[0])
    with pytest.raises(ValueError, match="XASPHERE"):
        GeoLens(device="cpu").read_lens_zmx(path)


def test_small_radius_edit_overrides_saved_curvature(tmp_path, lenses_dir):
    """A sub-ppm edit to a saved radius still changes the optical surface."""
    lens = GeoLens(
        f"{lenses_dir}/singlet/example1.json", device="cpu", dtype=torch.float64
    )
    path = tmp_path / "edited.json"
    lens.write_lens_json(path)
    data = json.loads(path.read_text())
    original = data["surfaces"][0]["roc"]
    edited = original + 0.00003
    data["surfaces"][0]["roc"] = edited
    path.write_text(json.dumps(data))
    lens.read_lens(str(path))
    assert lens.surfaces[0].c.item() == 1 / edited


@pytest.mark.parametrize("curvature", [0.0, 1e-13, C])
def test_qtype_lens_json_roundtrip(curvature, tmp_path, lenses_dir):
    """Full-lens JSON keeps Q surfaces and emits finite numbers for flat radii."""
    lens = GeoLens(
        f"{lenses_dir}/singlet/example1.json", device="cpu", dtype=torch.float64
    )
    surface = QTypeFreeform(
        r=5.123456789,
        d_next=torch.tensor(3.123456789, dtype=torch.float64),
        c=curvature,
        k=-0.123456789,
        qm=[1.234567891e-4, -2.345678912e-5],
        mat2="bk7",
        r_norm=5.987654321,
        pos_xy=[0.01, -0.02],
        vec_local=[0.001, 0.0, 1.0],
        is_square=True,
    )
    lens.surfaces[0] = surface
    lens.post_computation()
    path = tmp_path / "qtype.json"
    lens.write_lens_json(path)
    data = json.loads(path.read_text(), parse_constant=pytest.fail)
    assert data["surfaces"][0]["roc"] == (1 / curvature if curvature else 0.0)
    restored = GeoLens(str(path), device="cpu", dtype=torch.float64).surfaces[0]
    assert isinstance(restored, QTypeFreeform)
    assert restored.is_square and restored.r == surface.r
    assert restored.r_norm == surface.r_norm
    assert restored.mat2.get_name() == surface.mat2.get_name()
    for attr in ("c", "k", "d_next", "q0", "q1", "pos_x", "pos_y"):
        assert torch.equal(getattr(restored, attr), getattr(surface, attr))
    torch.testing.assert_close(restored.vec_local, surface.vec_local)
    x = torch.tensor([0.5, 1.0, 3.0], dtype=torch.float64)
    assert torch.equal(restored.sag(x, x * 0), surface.sag(x, x * 0))


def test_float32_load_accepts_round_off_terms_but_not_real_ones(tmp_path):
    # Regression: a real AutoLens design (imgh_22mm, 10 elements) stores
    # a18 = -1.364865e-42, which adds 3e-17 mm of sag at r = 25.6 mm. The
    # precision check refused it at the default float32 because the value
    # is subnormal there. A term that moves the surface is still refused.
    source = json.loads(open("datasets/lenses/cooke.json").read())
    first = source["surfaces"][0]
    first.update(type="Aspheric", k=0.0, use_ai2=False)
    first["ai"] = [0.0] * 7 + [-1.364865e-42]
    path = tmp_path / "lens.json"
    path.write_text(json.dumps(source))
    lens = GeoLens(str(path), device="cpu", dtype=torch.float32)
    assert isinstance(lens.surfaces[0], Aspheric)

    # A subnormal term whose rim sag is large is refused as before.
    first["r"] = 100.0
    first["ai"] = [0.0] * 8 + [1.0e-39]  # a20: 1e-39 * 100**20 = 10 mm
    path.write_text(json.dumps(source))
    with pytest.raises(ValueError, match=r"a20 .*float32.*float64"):
        GeoLens(str(path), device="cpu", dtype=torch.float32)

    # So is a term that overflows the dtype, however small its sag at the
    # rim (1e40 * 0.001**20 = 1e-20 mm): an infinite coefficient gives NaN.
    from deeplens.geolens_pkg.io import _check_asphere_precision

    with pytest.raises(ValueError, match=r"a20 .*float32"):
        _check_asphere_precision(
            [0.0] * 8 + [1.0e40], torch.float32, first_order=4, radius=0.001
        )
