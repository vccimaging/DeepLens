"""Manufacturing limits, seeded errors, and trial geometry for optical studies."""

import json
import math

import numpy as np
import pytest
import torch

from addons.deeplens_tolerance.manufacturing import (
    TOLERANCE_DEFAULTS,
    ManufacturingPlan,
    tolerance_elements,
)
from deeplens import GeoLens, Ray
from deeplens.config import WVLN_d
from deeplens.geometric_surface import Aperture, Aspheric, Plane, Spheric
from deeplens.phase_surface import Binary2Phase

ZERO = dict.fromkeys(TOLERANCE_DEFAULTS, 0.0)


class _OneSigma:
    """Midpoint for a one-sided uniform and +1 sigma for a normal."""

    def normal(self):
        return 1.0

    def uniform(self, low, high):
        return 0.5 * (low + high)


def test_seeded_singlet_draw_order_and_truncation(sample_singlet_lens):
    plan = ManufacturingPlan(sample_singlet_lens, dict.fromkeys(ZERO, 1.0))
    rng = np.random.default_rng(17)
    actual = plan.sample(rng)
    # Radius first at each face. The front glass has eight normal variables,
    # the exit has six, followed by four draws for the complete element.
    reference = np.random.default_rng(17)
    expected = []
    rejected = 0
    for count in (8, 10):
        expected.append(reference.uniform(-1.0, 0.0))
        for _ in range(count):
            value = reference.normal()
            while abs(value) > 2:
                rejected += 1
                value = reference.normal()
            expected.append(0.5 * value)
    assert rejected
    assert actual == pytest.approx(expected)
    assert max(map(abs, actual)) <= 1
    disabled = ManufacturingPlan(sample_singlet_lens, ZERO)
    local = np.random.default_rng(17)
    assert not any(disabled.sample(local))
    assert rng.normal() == local.normal()


def test_rigid_elements_and_overrides():
    lens = GeoLens(device="cpu")
    lens.surfaces = [
        Aperture(1, 1),
        Plane(1, 1, "bk7"),
        Plane(1, 2, "sf6"),
        Plane(1, 3, "air"),
        Plane(1, 4, "bk7"),
        Plane(1, 5, "air"),
    ]
    assert tolerance_elements(lens.surfaces) == [[1, 2, 3], [4, 5]]
    row = dict(
        surface=1, center_thick_tole=0.02, d_tole=0.04, element_decenter_tole=0.06
    )
    plan = ManufacturingPlan(lens, {**ZERO, "elements": [row]})
    assert json.loads(json.dumps(plan.params))["elements"] == [row]
    case = plan.apply(plan.sample(_OneSigma()))
    assert [float(s.d_next) for s in case.surfaces] == pytest.approx(
        [1, 1.01, 2.01, 3.02, 4, 5]
    )
    assert [float(s.pos_x) for s in case.surfaces] == pytest.approx(
        [0, 0.03, 0.03, 0.03, 0, 0]
    )


def test_index_and_abbe_change_have_distinct_effects(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    wavelengths = lens.d_sensor.new_tensor([0.4861, WVLN_d, 0.6563])
    source = lens.surfaces[0].mat2
    nominal = source.ior(wavelengths)
    plan = ManufacturingPlan(lens, {**ZERO, "mat2_n_tole": 0.002, "mat2_V_tole": 10.0})
    case = plan.apply(plan.sample(_OneSigma()))
    melt = case.surfaces[0].mat2
    actual = melt.ior(wavelengths)
    assert float(actual[1] - nominal[1]) == pytest.approx(0.001)
    assert float((nominal[0] - nominal[2]) / (actual[0] - actual[2])) == pytest.approx(
        1.05
    )
    assert torch.equal(source.ior(wavelengths), nominal)
    rays = lens.sample_from_fov(0.0, 0.0, num_rays=64, pupil_sampling="uniform")
    assert not torch.equal(case.trace2sensor(rays.clone()).o, lens.trace2sensor(rays).o)


def test_clear_aperture_and_shape_terms_leave_phase_nominal():
    lens = GeoLens(device="cpu")
    lens.surfaces = [
        Aperture(2, 1, is_square=True),
        Aspheric(2, 1, 0.01, 0, [1e-6], "n-bk7"),
        Spheric(c=-0.01, r=2, d_next=1, mat2="air"),
        Binary2Phase(r=3, d_next=1),
    ]
    plan = ManufacturingPlan(
        lens, {**ZERO, "r_tole": 0.2, "k_tole": 0.02, "c_tole": 0.002, "d_tole": 0.1}
    )
    case = plan.apply(plan.sample(_OneSigma()))
    stop, front, back, phase = case.surfaces
    assert stop.r == pytest.approx(1.9)
    assert stop.w == pytest.approx(1.9 * math.sqrt(2))
    assert float(front.c) == pytest.approx(0.011)
    assert float(back.c) == pytest.approx(-0.009)
    assert float(front.k) == pytest.approx(0.01)
    assert phase.r == 3 and float(phase.d_next) == 1
    assert plan.surface_limits[-1] is None
    closed = ManufacturingPlan(lens, {**ZERO, "r_tole": 20.0})
    assert closed.apply(closed.sample(_OneSigma())).surfaces[0].r == 0


def test_tilted_element_axis_passes_through_both_vertices(sample_singlet_lens):
    lens = sample_singlet_lens.astype(torch.float64)
    plan = ManufacturingPlan(lens, {**ZERO, "element_tilt_tole": 2.0})
    case = plan.apply(plan.sample(_OneSigma()))
    theta = math.radians(1 / 60)
    axis = lens.d_sensor.new_tensor(
        [math.sin(theta), -math.cos(theta) * math.sin(theta), math.cos(theta) ** 2],
    )
    for face in case.surfaces:
        torch.testing.assert_close(face.vec_local, axis)
    hit = case.trace(Ray(-axis[None], axis[None], WVLN_d, device=lens.device))[0]
    assert hit.is_valid.item()
    torch.testing.assert_close(hit.d[0], axis, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(
        hit.o[0, :2], lens.surf_d(1) * axis[:2], atol=1e-8, rtol=1e-8
    )


def test_frozen_analysis_preserves_parameters_and_samples(sample_singlet_lens):
    lens = sample_singlet_lens
    c = lens.surfaces[0].c.requires_grad_()
    c.grad = torch.ones_like(c)
    initial = c.detach().clone()
    plan = ManufacturingPlan(lens, {**ZERO, "c_tole": 0.001})
    draws = plan.sample(np.random.default_rng(7))
    first = plan.apply(draws)
    original = first.surfaces[0].c.item()
    assert original != c.item()
    assert first.efl == lens.efl and first.rfov == lens.rfov
    with torch.no_grad():
        first.surfaces[0].c.fill_(0)
    another = plan.apply(draws)
    assert another.surfaces[0].c.item() == original
    assert lens.surfaces[0].c is c and torch.equal(c, initial)
    assert torch.equal(c.grad, torch.ones_like(c))


def test_nominal_overlaps_reported_and_new_crossings_rejected(device_auto):
    lens = GeoLens(device=device_auto, dtype=torch.float64)
    lens.surfaces = [
        Spheric(c=0.1, r=2, d_next=1, mat2="bk7"),
        Spheric(c=-0.1, r=2, d_next=8, mat2="air"),
    ]
    lens.to(device_auto).astype(torch.float64)
    # Both spherical faces sag by 10 - sqrt(10² - 2²) mm at the rim.
    # A 0.2 mm center thickness makes the edges cross while keeping a clear axis.
    shift = 0.2 - float(lens.surfaces[0].d_next)
    plan = ManufacturingPlan(lens, {**ZERO, "center_thick_tole": abs(shift)})
    assert plan.nominal_overlaps == []
    with pytest.raises(ValueError, match="clearance"):
        plan.apply([shift if name == "thickness" else 0 for _, name, _ in plan.terms])

    lens.surfaces[0].d_next.add_(shift)
    plan = ManufacturingPlan(lens, ZERO)
    assert plan.nominal_overlaps == [[0, 1]]
    case = plan.apply(plan.sample(np.random.default_rng(2)))
    ray = Ray(
        lens.d_sensor.new_tensor([[0.0, 0.0, -1.0]]),
        [[0.0, 0.0, 1.0]],
        WVLN_d,
        device=lens.device,
    )
    hit = case.trace2sensor(ray.clone())
    assert hit.is_valid.item()
    torch.testing.assert_close(hit.o, lens.trace2sensor(ray).o)


@pytest.mark.parametrize(
    "params",
    [
        {"c_tole": -1.0},
        {"tilt_tole": float("inf")},
        {"r_tole": float("nan")},
        {"typo": 1},
        {"elements": [{"surface": 1}]},
        {"elements": [{"surface": 0}, {"surface": 0}]},
        {"elements": [{"surface": 0, "typo": 1}]},
        {"elements": [{"surface": 0, "r_tole": -1.0}]},
    ],
)
def test_invalid_limits_fail_before_sampling(sample_singlet_lens, params):
    with pytest.raises(ValueError):
        ManufacturingPlan(sample_singlet_lens, params)


class _MinusOneSigma(_OneSigma):
    """-1 sigma for every normal draw."""

    def normal(self):
        return -1.0


def test_contact_gap_keeps_its_nominal_length(device_auto):
    # Regression: a stop seated on a lens vertex (gap 0, as in
    # thorlabs/acl12708u.json) took a symmetric spacing draw. Every negative
    # draw failed the spacing check, so about half of the units at the
    # default limits were rejected as defective.
    lens = GeoLens(device=device_auto, dtype=torch.float64)
    lens.surfaces = [
        Aperture(r=1.0, d_next=0.0),
        Spheric(c=0.02, r=2.0, d_next=2.0, mat2="bk7"),
        Spheric(c=-0.02, r=2.0, d_next=5.0, mat2="air"),
        Plane(r=2.0, d_next=1.0, mat2="bk7"),
        Plane(r=2.0, d_next=10.0, mat2="air"),
    ]
    lens.to(device_auto).astype(torch.float64)
    plan = ManufacturingPlan(lens, {**ZERO, "d_tole": 1.0})
    assert plan.applied_tolerances == ["d_tole"]
    for sampler in (_OneSigma(), _MinusOneSigma()):
        case = plan.apply(plan.sample(sampler))
        # The contact stays closed and the other air gap still moves.
        assert float(case.surfaces[0].d_next) == 0.0
        assert float(case.surfaces[2].d_next) != 5.0

    nominal = GeoLens(filename="datasets/lenses/thorlabs/acl12708u.json")
    plan = ManufacturingPlan(nominal)
    assert float(nominal.surfaces[0].d_next) == 0.0
    rng = np.random.default_rng(0)
    for _ in range(32):
        plan.apply(plan.sample(rng))
