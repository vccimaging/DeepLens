"""Physical intersection and gradient checks for oblique rays."""

import pytest
import torch

from deeplens import GeoLens
from deeplens.geometric_surface import Aspheric, Plane
from deeplens.light import Ray


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["forward", "backward"])
@pytest.mark.parametrize(
    ("curvature", "slope"),
    [(0.0, 0.13851), (1.0, 0.1), (0.1, 0.13851)],
    ids=["plane", "missed-sphere", "sphere"],
)
def test_asphere_first_crossing_and_gradient(
    device_auto, dtype, sign, curvature, slope
):
    """A folded rim can cross the ray twice before a valid vertex hit."""
    # k = -1 and a2 = -c/2 cancel the base sag. At x = 0.9 the ray meets
    # z = ±(x^6 - x^4), descending in x from 1. The sag is monotonic on
    # [0.9, 1], so no earlier hit is possible.
    x = 0.9
    sag = x**6 - x**4
    z0 = sign * (sag - slope * (1 - x))
    kw = {"device": device_auto, "dtype": dtype}
    surface = Aspheric(
        r=1.1,
        d_next=torch.tensor(1.0, **kw),
        c=sign * curvature,
        k=-1.0,
        ai2=-sign * curvature / 2,
        ai=[-sign, sign],
        mat2="air",
        device=device_auto,
    )
    surface.ai4.requires_grad_()
    origin = torch.tensor(
        [[[1.0, 0.0, z0], [0.0, 0.0, sign * 0.12], [1.0, 0.0, z0]]],
        **kw,
    ).requires_grad_()
    direction = torch.tensor(
        [[[-1.0, 0.0, sign * slope], [0.0, 0.0, sign], [-1.0, 0.0, sign * slope]]],
        **kw,
    )
    ray = Ray(origin, direction, wvln=0.55, device=device_auto)
    ray.is_valid[..., 2] = 0.0
    surface.intersect(ray)
    assert ray.is_valid.tolist() == [[1.0, 1.0, 0.0]]
    expected = torch.tensor(
        [[[x, 0.0, sign * sag], [0.0, 0.0, 0.0], [1.0, 0.0, z0]]],
        **kw,
    )
    torch.testing.assert_close(ray.o, expected)

    # Implicit derivative of sag(x) - z0 - sign * slope * (1 - x) = 0.
    derivative = sign * (6 * x**5 - 4 * x**3 + slope)
    grad_a4, grad_o = torch.autograd.grad(ray.o[0, 0, 0], (surface.ai4, origin))
    assert grad_a4.item() == pytest.approx(-(x**4) / derivative, rel=2e-5)
    assert grad_o[0, 0, 2].item() == pytest.approx(1 / derivative, rel=2e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("radius", [1.99, 2.0])
def test_asphere_hit_near_oblate_conic_rim(device_auto, dtype, radius):
    """A steep rim can send the first Newton iterate outside the conic."""
    kw = {"device": device_auto, "dtype": dtype}
    surface = Aspheric(
        r=radius,
        d_next=torch.tensor(1.0, **kw),
        c=-0.25,
        k=3.0,
        ai=[0.03],
        mat2="air",
        device=device_auto,
    )
    x = 1.98
    z = (1 - x**2 / 4) ** 0.5 - 1 + 0.03 * x**4
    target = torch.tensor([[x, 0, z]], **kw)
    origin = torch.tensor([[0.0, 0.0, -2.0]], **kw)
    ray = Ray(origin, target - origin, wvln=0.55, device=device_auto)
    surface.intersect(ray)
    assert ray.is_valid.item()
    torch.testing.assert_close(ray.o, target)


@pytest.mark.parametrize("material", ["air", "n-bk7"])
@pytest.mark.parametrize("target_z", [3.0, 1.5], ids=["sensor", "exit-pupil"])
def test_coherent_image_space_path(device_auto, material, target_z):
    """Both the sensor leg and the signed pupil return leg use the last medium."""
    kw = {"device": device_auto, "dtype": torch.float64}
    lens = GeoLens(**kw)
    plane = Plane(r=5.0, d_next=3.0, mat2=material, device=device_auto)
    lens.surfaces = [plane]
    lens.astype(torch.float64)
    lens.exit_pupilz, lens.exit_pupilr = 1.5, 1.0
    plane.d_next.requires_grad_()
    ray = Ray(
        torch.tensor([[0.0, 0.0, -1.0]], **kw),
        torch.tensor([[0.0, 0.0, 1.0]], **kw),
        wvln=0.55,
        is_coherent=True,
        device=device_auto,
    )
    n = plane.mat2.ior(ray.wvln).item()
    if target_z == lens.exit_pupilz:
        ray = lens.trace2exit_pupil(ray)
        expected_gradient = 0.0
    else:
        ray, _ = lens.trace2sensor(ray, record=True)
        expected_gradient = n

    assert ray.is_valid.item()
    assert ray.o[0, 2].item() == pytest.approx(target_z)
    assert ray.opl.item() == pytest.approx(1.0 + target_z * n)
    (derivative,) = torch.autograd.grad(ray.opl.sum(), plane.d_next)
    assert derivative.item() == pytest.approx(expected_gradient, abs=1e-9)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_positive_conic_crossing_before_steep_rim(device_auto, dtype):
    """A steep turn after a valid first hit must not attract Newton's method."""
    kw = {"device": device_auto, "dtype": dtype}
    surface = Aspheric(
        r=2.0,
        d_next=torch.tensor(2.0, **kw),
        c=0.25,
        k=3.0,
        ai=[-0.03],
        mat2="air",
        device=device_auto,
    )
    x = torch.linspace(1.875, 1.955, 801, **kw)
    z = 1 - torch.sqrt(1 - x.square() / 4) - 0.03 * x**4
    target = torch.stack((x, torch.zeros_like(x), z), -1)
    origin = torch.zeros_like(target)
    origin[:, 2] = -5
    ray = Ray(origin, target - origin, wvln=0.55, device=device_auto)
    surface.intersect(ray)
    assert ray.is_valid.all()
    torch.testing.assert_close(ray.o, target, atol=2e-6, rtol=1e-6)
