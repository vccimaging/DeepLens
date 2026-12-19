"""Independent real-ray aperture and finite conjugate checks."""

import math

import pytest
import torch

from deeplens import GeoLens
from deeplens.geometric_surface import Aperture, Plane, Spheric, ThinLens


def make_lens(surfaces, stop, device):
    lens = GeoLens(device=device, dtype=torch.float64)
    lens.surfaces = surfaces
    lens.to(device).astype(torch.float64)
    lens.aper_idx = stop
    return lens


def test_snell_working_cone_ignores_clipping(device_auto):
    lens = make_lens(
        [Aperture(r=2, d_next=1), Spheric(c=0.1, r=0.1, d_next=10, mat2="1.5/1e38")],
        0,
        device_auto,
    )
    original = [s.r for s in lens.surfaces]
    expected = 0.5 / (1.5 * math.sin(math.asin(0.2) - math.asin(0.2 / 1.5)))
    result = lens.working_f_number(depth=math.inf)
    assert result["pupil_fraction"].item() == 1
    for key in ("working_f_number", "tangential", "sagittal"):
        assert result[key].item() == pytest.approx(expected, rel=1.0e-6)
    assert original == [s.r for s in lens.surfaces]


@pytest.mark.parametrize("stop_at_back", [False, True])
@pytest.mark.parametrize("depth", [-100.0, math.inf])
def test_thin_lens_marginals(stop_at_back, depth, device_auto):
    # Thin-lens image distance and cone radius at a rear stop 4 mm from it.
    f = 20.0
    z = 4.0 if stop_at_back else 0.0
    stop = Aperture(r=2, d_next=1.0)
    thin = ThinLens(r=6, d_next=z, f=f)
    lens = make_lens(
        [thin, stop] if stop_at_back else [Aperture(r=2, d_next=0), thin],
        int(stop_at_back),
        device_auto,
    )
    actual = lens.working_f_number([0.0, 10.0, -10.0], depth=depth)
    distance = 1 / (1 / f + 1 / depth) - z
    expected = math.hypot(distance, 2) / 4
    assert actual["working_f_number"][0].item() == pytest.approx(expected, rel=1e-6)
    assert torch.all(actual["pupil_fraction"] == 1)
    for value in actual.values():
        assert value.shape == (3,)
        assert value[1].item() == pytest.approx(value[2].item(), rel=1e-6)


def test_curved_stop_finite_conjugate(device_auto):
    lens = make_lens(
        [
            Plane(r=3, d_next=4, mat2="air"),
            Spheric(c=0.1, r=2, d_next=2, mat2="1.5/1e38"),
        ],
        1,
        device_auto,
    )
    sag = 10 - math.sqrt(96)
    incoming = math.atan(2 / (34 + sag))
    normal = math.asin(0.2)
    outgoing = math.asin(math.sin(normal + incoming) / 1.5) - normal
    result = lens.working_f_number(0, depth=-30)
    assert result["working_f_number"].item() == pytest.approx(
        0.5 / (1.5 * abs(math.sin(outgoing))), rel=1e-6
    )


def test_working_aperture_input_errors(sample_singlet_lens):
    lens = sample_singlet_lens
    with pytest.raises(ValueError):
        lens.working_f_number(90)
    with pytest.raises(ValueError):
        lens.working_f_number(depth=1)
    lens.surfaces[lens.aper_idx].is_square = True
    with pytest.raises(NotImplementedError):
        lens.working_f_number()


def test_working_cone_reduced_aperture_and_lost_field(device_auto):
    lens = make_lens(
        [
            Aperture(r=7, d_next=1),
            Plane(r=8, d_next=1, mat2="1.5/1e38"),
            Spheric(r=7.5, c=-0.1, d_next=20, mat2="air"),
        ],
        0,
        device_auto,
    )
    result = lens.working_f_number(depth=math.inf)
    assert result["pupil_fraction"].item() == 0.5
    angle = math.asin(0.35 * 1.5) - math.asin(0.35)
    assert result["working_f_number"].item() == pytest.approx(
        0.25 / math.sin(angle), rel=1e-6
    )
    lens.surfaces[1].d_next.fill_(100.0)
    unreachable = lens.working_f_number([0, 70], depth=math.inf)
    assert unreachable["pupil_fraction"].tolist() == [0.5, 0.0]
    assert torch.isnan(unreachable["working_f_number"][1])
