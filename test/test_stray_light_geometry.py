"""Physical hit selection and single-encounter optical checks."""

import math

import pytest
import torch

from addons.deeplens_flare import stray_light, trace_path
from addons.deeplens_flare.coating import Coating, interact
from addons.deeplens_flare.scene import OpticalStack
from deeplens import GeoLens, Ray
from deeplens.geometric_surface import Aperture, Aspheric, Plane, Spheric


def system(*surfaces):
    lens = GeoLens(device="cpu", dtype=torch.float64)
    lens.surfaces = list(surfaces)
    lens.astype(torch.float64)
    lens.set_sensor((8.0, 4.0), (64, 32))
    return lens


def launch(o, d):
    return Ray(torch.tensor([o], dtype=torch.float64), [d], 0.55)


def test_plane_behind_launch_and_zero_distance_are_not_hits():
    lens = system(Plane(4, 2, "air"))
    for z in (0.0, 0.1):
        ray = launch((0, 0, z), (0, 0, 1))
        assert not trace_path(lens, ray, reflectance=[0]).is_valid.item()
        result = stray_light(lens, ray, reflectance=[0])
        assert not result.total.any()
        assert result.power_balance.residual == 0


@pytest.mark.parametrize(
    "surface",
    [
        Spheric(
            r=4.0,
            c=torch.tensor(0.2, dtype=torch.float64),
            d_next=torch.tensor(2.0, dtype=torch.float64),
            mat2="n-bk7",
        ),
        Aspheric(
            r=4.0,
            c=0.0,
            d_next=torch.tensor(2.0, dtype=torch.float64),
            ai2=1 / 9,
            k=0.0,
            ai=[],
            mat2="n-bk7",
        ),
    ],
)
@pytest.mark.parametrize(
    "start,side,expected", [(-4.0, 1, 1.0), (-2.0, -1, 5.0), (-3.0, -1, 6.0)]
)
def test_nearest_forward_root_on_physical_sheet(surface, start, side, expected):
    lens = system(surface)
    ray = launch((start, 0.0, 1.0), (1.0, 0.0, 0.0))
    hit = OpticalStack(lens, ray).hit(0, ray.o, ray.d, side)
    assert hit.t.item() == pytest.approx(expected, abs=1e-10)
    assert hit.clear.item() and not hit.failed.item()


def test_decenter_and_tilt_in_global_frame():
    lens = system(Plane(1, 2, "air", pos_xy=[2.0, 0.0], vec_local=[0.2, 0.0, 1.0]))
    ray = launch((2.3, 0.0, -1.0), (0.0, 0.0, 1.0))
    hit = OpticalStack(lens, ray).hit(0, ray.o, ray.d, 1)
    assert hit.t.item() == pytest.approx(0.94)
    assert hit.clear
    torch.testing.assert_close(hit.normal[0], lens.surfaces[0].vec_local)
    assert trace_path(lens, ray, reflectance=[0.0]).is_valid.item()
    ray.o[0, 0] = 0.0
    assert stray_light(lens, ray, reflectance=[0.0]).power_balance.blocked == 1


def test_fresnel_oblique_and_reciprocal_power():
    theta = math.radians(55)
    b = math.asin(math.sin(theta) / 1.5)
    expected = 0.5 * (
        (math.sin(theta - b) / math.sin(theta + b)) ** 2
        + (math.tan(theta - b) / math.tan(theta + b)) ** 2
    )
    normal = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    d = normal.new_tensor([[math.sin(theta), 0.0, math.cos(theta)]])
    reflected, transmitted, r, t = interact(d, normal, 1.0, 1.5, Coating(None))
    assert r.item() == pytest.approx(expected)
    assert t.item() == pytest.approx(1 - expected)
    assert reflected[0, 2] == pytest.approx(-math.cos(theta))
    assert transmitted[0, 0] == pytest.approx(math.sin(b))
    _, reverse, rback, _ = interact(-transmitted, -normal, 1.5, 1.0, Coating(None))
    torch.testing.assert_close(reverse, -d)
    torch.testing.assert_close(rback, r)
    assert interact(normal, normal, 1.0, 1.5, Coating(None))[2].item() == pytest.approx(
        0.04
    )


def test_total_internal_reflection_retains_the_incident_medium():
    a = math.radians(50)
    n = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    d = n.new_tensor([[math.sin(a), 0.0, math.cos(a)]])
    for coating in (Coating(None), Coating(0.0)):
        reflected, _, r, t = interact(d, n, 1.5, 1.0, coating)
        assert r.item() == 1 and t.item() == 0
        assert reflected[0, 2].item() == pytest.approx(-math.cos(a))
    lens = system(
        Plane(2, 1, "n-bk7"), Plane(2, 2, "air", vec_local=[math.tan(a), 0.0, 1.0])
    )
    source = launch((0, 0, -1), (0, 0, 1))
    for mode in ["split", "monte_carlo"]:
        result = stray_light(
            lens, source, mode=mode, reflectance=[0.0, 0.0], max_reflections=0
        )
        assert result.power_balance.truncated == 1
        assert result.power_balance.incomplete
        assert result.total.sum() == 0


@pytest.mark.parametrize(
    "file,angle",
    [
        ("singlet/example1", 0.0),
        ("singlet/example1", 3.0),
        ("cellphone/cellphone68deg", 0.0),
        ("cellphone/cellphone68deg", 12.0),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_transmitted_bundle_agrees_with_nominal(file, angle, dtype):
    lens = GeoLens("datasets/lenses/" + file + ".json", device="cpu", dtype=dtype)
    rays = lens.sample_from_fov(
        0.0, angle, num_rays=128, wvln=0.55, pupil_sampling="uniform"
    )
    reference = lens.trace2sensor(rays.clone())
    actual = trace_path(lens, rays, reflectance=[0.0] * len(lens.surfaces))
    assert torch.equal(reference.is_valid, actual.is_valid)
    valid = actual.is_valid > 0
    assert valid.any()
    atol = 5e-5 if dtype == torch.float32 else 1e-8
    torch.testing.assert_close(actual.o[valid], reference.o[valid], atol=atol, rtol=0)
    torch.testing.assert_close(actual.d[valid], reference.d[valid], atol=atol, rtol=0)


def test_stop_in_glass_is_not_a_supported_interface():
    lens = system(Plane(2, 1, "n-bk7"), Aperture(1, 1))
    with pytest.raises(NotImplementedError, match="air"):
        stray_light(lens, launch((0, 0, -1), (0, 0, 1)), reflectance=[0.0, 0.0])


def test_matched_media_at_grazing_incidence_never_reflect_at_a_stop():
    d = torch.tensor([[1.0, 0.0, 1e-5]], dtype=torch.float32)
    n = d.new_tensor([[0.0, 0.0, 1.0]])
    _, out, r, t = interact(d, n, 1.0, 1.0, Coating(0.0))
    assert float(t) == 1 and float(r) == 0
    torch.testing.assert_close(out, d)


def test_short_asphere_chord_straddling_vertex():
    lens = system(
        Aspheric(
            c=0.0,
            k=0.0,
            ai=[],
            ai2=0.1,
            r=4.0,
            d_next=torch.tensor(3.0, dtype=torch.float64),
            mat2="n-bk7",
        )
    )
    ray = launch((-3.85, 0.0, 1e-5), (1.0, 0.0, 0.0))
    hit = OpticalStack(lens, ray).hit(0, ray.o, ray.d, 1)
    assert hit.t.item() == pytest.approx(3.84, abs=1e-9)


def test_transposed_multifield_returns_the_original_shape():
    lens = system(Plane(5.0, 3.0, "air"))
    o = torch.zeros((2, 3, 3), dtype=torch.float64)
    o[..., 2] = -1.0
    o[..., 0] = torch.linspace(-1, 1, 6).reshape(2, 3)
    d = torch.zeros_like(o)
    d[..., 2] = 1.0
    ray = Ray(o.transpose(0, 1), d.transpose(0, 1), 0.55)
    actual = trace_path(lens, ray, reflectance=torch.tensor([0.25]))
    assert actual.o.shape == (3, 2, 3)
    torch.testing.assert_close(actual.o[..., :2], ray.o[..., :2])
    assert (actual.o[..., 2] == 3).all()
    assert (actual.en == 0.75).all() and actual.is_valid.all()


@pytest.mark.parametrize("side", [1, -1])
def test_opposite_side_spherical_root_does_not_shadow_the_admissible_hit(side):
    # Both intersections are on the vertex sheet. The nearer one is
    # approached from the opposite medium, beyond the clear aperture.
    ray = launch((-5.2, 0.0, -2.8 * side), (math.sqrt(3) / 2, 0.0, 0.5 * side))
    b = -5.2 * math.sqrt(3) / 2 + 2.2 * 0.5
    expected = -b + math.sqrt(b * b - (5.2**2 + 2.2**2 - 25))
    for cls in (Spheric, Aspheric):
        extra = {"ai": [], "k": 0.0} if cls is Aspheric else {}
        face = cls(
            r=4.0, c=-0.2 * side, d_next=ray.o.new_tensor(2.0), mat2="n-bk7", **extra
        )
        lens = system(face)
        hit = OpticalStack(lens, ray).hit(0, ray.o, ray.d, side)
        assert hit.t.item() == pytest.approx(expected, abs=1e-10)
        assert hit.clear and not hit.failed
        if side == 1:
            for mode in ("split", "monte_carlo"):
                result = stray_light(lens, ray, mode=mode, reflectance=[0.0])
                assert result.power_balance.direct_detected == 1.0
                assert not result.power_balance.incomplete


@pytest.mark.parametrize("kind", [Spheric, Aspheric])
def test_tilted_curved_face_uses_global_pose(kind):
    dt = torch.float64
    face = kind(
        c=0.04,
        r=4.0,
        d_next=torch.tensor(4.0, dtype=dt),
        mat2="n-bk7",
        vec_local=[0.03, 0.01, 1.0],
        pos_xy=[0.25, -0.1],
        **({"k": -0.4, "ai": [1e-6]} if kind is Aspheric else {}),
    )
    lens = system(face, Plane(4.0, 3.0, "air"))
    ray = launch((0.8, -0.4, -1.0), (0.02, 0.01, 1.0))
    nominal = lens.trace2sensor(ray.clone())
    actual = trace_path(lens, ray, reflectance=[0.0, 0.0])
    assert actual.is_valid.item() == nominal.is_valid.item() == 1
    torch.testing.assert_close(actual.o, nominal.o, atol=1e-9, rtol=0)
    torch.testing.assert_close(actual.d, nominal.d, atol=1e-9, rtol=0)


@pytest.mark.parametrize("mode", ["split", "monte_carlo"])
def test_wrong_side_plane_extension_cannot_shadow_a_return_hit(mode):
    plane = Plane(1, 2, "air", vec_local=[0.5, 0.0, 1.0])
    lens = system(Plane(5, 2, "air"), plane)
    incoming = launch((4.5, 0.0, -0.1), (-2.5, 0.0, 1.0))
    blocked = stray_light(lens, incoming, mode=mode, reflectance=[0.0, 0.0])
    assert blocked.power_balance.blocked == 1.0
    assert not blocked.power_balance.incomplete

    # This ray crosses the spherical cap twice. The tilted plane's
    # mathematical extension lies between the two crossings, outside its rim.
    lens = system(Spheric(c=0.15, r=4.0, d_next=2.0, mat2="air"), plane)
    ray = launch((24.414, 0.0, -1.0), (-2.5, 0.0, 0.2))
    result = stray_light(lens, ray, mode=mode, reflectance=[0.0, 0.0])
    assert result.interactions == 2
    assert result.power_balance.escaped == 1.0
    assert result.power_balance.residual == 0.0
    assert not result.power_balance.incomplete


@pytest.mark.parametrize("mode", ["split", "monte_carlo"])
def test_finite_spherical_cap_and_equivalent_asphere_have_same_direct_hit(mode):
    ray = launch((5.72, 0.0, -1.0), (-0.96, 0.0, 0.28))
    for cls in (Spheric, Aspheric):
        extra = {"ai": [], "k": 0.0} if cls is Aspheric else {}
        face = cls(r=1.5, c=0.25, d_next=ray.o.new_tensor(2.0), mat2="air", **extra)
        lens = system(face)
        lens.set_sensor((10.0, 4.0), (50, 20))
        nominal = lens.trace2sensor(ray.clone())
        hit = trace_path(lens, ray, reflectance=[0.0])
        assert hit.is_valid.item() == nominal.is_valid.item() == 1
        torch.testing.assert_close(hit.o, nominal.o, atol=1e-9, rtol=0)
        result = stray_light(lens, ray, reflectance=[0.0], mode=mode)
        assert result.power_balance.direct_detected == 1.0
        assert result.power_balance.residual == 0.0


@pytest.mark.parametrize("mode", ["split", "monte_carlo"])
def test_tilted_infinite_extension_and_real_black_stop_are_distinct(mode):
    ray = launch((-24.414, 0.0, -1.0), (2.5, 0.0, 0.2))
    sphere = Spheric(c=0.15, r=4.0, d_next=2.0, mat2="air")
    for cls in [Plane, Aperture]:
        extra = {"mat2": "air"} if cls is Plane else {}
        boundary = cls(r=1.0, d_next=2.0, vec_local=[0.5, 0.0, 1.0], **extra)
        result = stray_light(
            system(sphere, boundary), ray, mode=mode, reflectance=[0.0, 0.0]
        )
        assert result.power_balance.blocked == float(cls is Aperture)
        assert result.power_balance.escaped == float(cls is Plane)
        assert result.power_balance.unresolved == 0.0
