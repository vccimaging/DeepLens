"""Regression tests for accepted and rejected least-squares steps."""

import pytest
import torch


@pytest.mark.parametrize("objective", ["rms", "mtf"])
def test_expanded_lm_acceptance_and_frozen_fields(
    sample_singlet_lens, objective, tmp_path
):
    lens = sample_singlet_lens
    front, back = lens.surfaces
    fixed = [t.clone() for t in (front.c, front.d_next, back.c)]
    lens.d_sensor = lens.d_sensor.item() + 2.0
    start = back.d_next.item()
    log = []
    history = lens.optimize_lm(
        iterations=4,
        num_ring=2,
        num_arm=1,
        spp=128,
        lrs=[1e-4, 0.0, 0.0, 0.0],
        optim_surf_range=[1],
        w_reg=0.0,
        image_quality_loss=objective,
        mtf_freqs=[10] if objective == "mtf" else None,
        result_dir=tmp_path,
        progress_callback=lambda i, row: log.append(row),
    )
    assert all(
        torch.equal(f, p) for f, p in zip(fixed, (front.c, front.d_next, back.c))
    )
    assert back.d_next.item() != start
    costs = [row["loss_total"] for row in history.values()]
    assert costs[-1] < costs[0] and costs == sorted(costs, reverse=True)
    assert log and log[-1]["jacobian_columns"] == 1
    assert log[-1]["image_rows"] == 2 * 128 * 3 * 2 * (1 + (objective == "mtf"))
    assert (tmp_path / "final.json").exists()


def test_lm_trial_exception_preserves_actual_lens(sample_singlet_lens, monkeypatch):
    lens = sample_singlet_lens
    start = lens.surfaces[-1].d_next.item()
    original = type(lens).trace2sensor

    def fault(model, *a, **k):
        if float(model.surfaces[-1].d_next.detach()) != start:
            raise RuntimeError("trial evaluation interrupted")
        return original(model, *a, **k)

    monkeypatch.setattr(type(lens), "trace2sensor", fault)
    with pytest.raises(RuntimeError, match="interrupted"):
        lens.optimize_lm(
            iterations=1,
            num_ring=2,
            num_arm=1,
            spp=48,
            w_reg=0.0,
            optim_surf_range=[1],
            lrs=[1.0, 0.0, 0.0, 0.0],
        )
    assert lens.surfaces[-1].d_next.item() == start


def test_lm_rejects_bad_setup(sample_singlet_lens):
    for kwargs in [{"damping": -1.0}, {"lrs": [0.0, 0.0, 0.0, 0.0]}, {"max_trials": 0}]:
        with pytest.raises(ValueError):
            sample_singlet_lens.optimize_lm(iterations=1, **kwargs)


@pytest.mark.parametrize("spp", [16, 37])
def test_forward_jacobian_keeps_individual_ray_rows(sample_singlet_lens, spp):
    from deeplens.geolens_pkg.optim_lm import _linearize, _RayMerit, _sample, _TrialLens

    lens = sample_singlet_lens.astype(torch.float64)
    waves = (0.55,)
    rays, ideal = _sample(lens, waves, 2, 1, spp, "uniform")
    merit = _RayMerit(lens, rays, ideal, waves, False, None, 0.0, 0.0)
    groups = lens.get_optimizer_params(optim_surf_range=[1])
    trial = _TrialLens(lens, groups)

    def rows(x):
        return merit.rows(trial.at(x))

    x = trial.initial
    fwd = _linearize(rows, x, chunk=1)
    assert fwd.shape == (2 * 2 * spp, 2)
    assert fwd.isfinite().all()
    # A fixed sensor displacement shifts the individual x/y samples.
    shift = x.new_tensor([1e-5, 0.0])
    numerical = (rows(x + shift) - rows(x - shift)) / (2e-5)
    torch.testing.assert_close(fwd[:, 0], numerical, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(fwd, _linearize(rows, x, chunk=2), rtol=1e-5, atol=1e-8)


def test_lm_mtf_sine_rows_are_contrast_gap():
    from deeplens.geolens_pkg.optim_lm import _contrast_rows

    offset = torch.tensor([[[[[0.0, 0.0], [0.0025, 0.0]]]]], dtype=torch.float64)
    valid = torch.ones_like(offset[..., 0], dtype=torch.bool)
    dirs = torch.eye(2, dtype=offset.dtype).reshape(1, 1, 2, 2)
    limit = offset.new_tensor([[0.65]])
    rows = _contrast_rows(offset, valid, dirs, offset.new_tensor([100.0]), limit)
    assert rows.shape == (1, 1, 1, 1, 2, 2)
    assert rows.square().sum().item() == pytest.approx(0.65 * (1 - 2 ** (-0.5)) / 2)


def test_lm_rejected_trials_keep_last_prescription(sample_singlet_lens, monkeypatch):
    # Losing every ray in a field invalidates the candidate regardless of its cost.
    lens = sample_singlet_lens
    start = lens.surfaces[-1].d_next.item()
    original = type(lens).trace2sensor

    def vignette(model, *a, **k):
        ray = original(model, *a, **k)
        if float(model.surfaces[-1].d_next.detach()) != start:
            ray.is_valid[-1].zero_()
        return ray

    monkeypatch.setattr(type(lens), "trace2sensor", vignette)
    out = lens.optimize_lm(
        iterations=2,
        max_trials=3,
        num_ring=2,
        spp=64,
        optim_surf_range=[1],
        lrs=[1.0, 0.0, 0.0, 0.0],
        w_reg=0.0,
    )
    assert not out[1]["accepted"] and out[1]["trials"] == 3
    assert out[1]["lambda"] > out[0]["lambda"]
    assert out[1]["loss_total"] == out[0]["loss_total"]
    assert lens.surfaces[-1].d_next.item() == start


def test_lm_asphere_and_constraint_rows(sample_cellphone_lens):
    lens = sample_cellphone_lens
    out = lens.optimize_lm(
        iterations=1,
        optim_surf_range=[11, 12],
        num_ring=2,
        spp=32,
        lrs=[1.0, 1.0, 0.0, 0.0],
        jacobian_chunk_size=2,
    )
    assert out[1]["accepted"]
    assert out[1]["jacobian_rows"] > out[1]["image_rows"]
    assert out[1]["jacobian_columns"] == 4
    assert out[1]["loss_total"] < out[0]["loss_total"]


@pytest.mark.parametrize("failure", ["cutoff", "reject", "zero_steps", "nonfinite"])
def test_lm_no_accepted_trial_preserves_dispersion(
    sample_singlet_lens, monkeypatch, failure
):
    from deeplens.geolens_pkg import optim_lm

    lens = sample_singlet_lens
    front = lens.surfaces[0]
    glass = front.mat2
    lens.foclen = 40.0
    before = (
        glass.name,
        glass.dispersion,
        glass.ior(0.55).item(),
        front.c.requires_grad,
        lens.foclen,
    )
    args = dict(optim_mat=True, iterations=1, num_ring=2, spp=32, max_trials=2)
    if failure == "cutoff":
        with pytest.raises(ValueError, match="cutoff"):
            lens.optimize_lm(**args, image_quality_loss="mtf", mtf_freqs=[10000])
    elif failure == "nonfinite":
        derivative = optim_lm._linearize

        def bad(*a, **k):
            return derivative(*a, **k) * float("nan")

        monkeypatch.setattr(optim_lm, "_linearize", bad)
        with pytest.raises(FloatingPointError, match="Jacobian"):
            lens.optimize_lm(**args)
    elif failure == "zero_steps":
        args["iterations"] = 0
        assert len(lens.optimize_lm(**args)) == 1
    else:
        old = type(lens).trace2sensor
        gap = lens.surfaces[-1].d_next.item()

        def clipped(model, *a, **k):
            ray = old(model, *a, **k)
            if model.surfaces[-1].d_next.item() != gap:
                ray.is_valid[-1] = 0
            return ray

        monkeypatch.setattr(type(lens), "trace2sensor", clipped)
        assert not lens.optimize_lm(**args)[1]["accepted"]
    assert front.mat2 is glass
    assert before == (
        glass.name,
        glass.dispersion,
        glass.ior(0.55).item(),
        front.c.requires_grad,
        lens.foclen,
    )


def test_mtf_regularizer_repairs_existing_glass_intersection(sample_cellphone_lens):
    """The 68 degree phone starts with crossed surfaces at the shared rim of surfaces 5 and 6."""
    import math

    lens = sample_cellphone_lens
    lens.set_sensor_res((2000, 2000))
    lens.rfov = math.radians(34)
    lens.obj_depth = -20000.0
    lens.calc_pupil()
    thickness = []

    def measure(i, row):
        left, right = lens.surfaces[5:7]
        radius = torch.linspace(0, min(left.r, right.r), 257, device=lens.device)
        gap = right.surface_with_offset(
            radius, 0.0, d=lens.surf_d(6)
        ) - left.surface_with_offset(radius, 0.0, d=lens.surf_d(5))
        thickness.append(float(gap.min()))

    history = lens.optimize_lm(
        iterations=3,
        num_ring=3,
        num_arm=1,
        spp=64,
        w_reg=0.1,
        image_quality_loss="mtf",
        mtf_freqs=[50, 100, 150],
        jacobian_chunk_size=128,
        progress_callback=measure,
    )
    assert thickness[0] < -0.007
    assert all(b >= min(a, 0) for a, b in zip(thickness, thickness[1:]))
    assert thickness[-1] > 0
    assert history[max(history)]["loss_total"] < history[0]["loss_total"]
    assert history[0]["image_rows"] == 4608


@pytest.mark.parametrize("change", ["worse_glass", "new_air", "new_sensor"])
def test_lm_overlapping_start_does_not_disable_other_gaps(
    sample_cellphone_lens, change
):
    """Keep geometry guarded even when the soft regularizer is off."""
    from deeplens.geolens_pkg.optim_lm import _RayMerit, _sample

    lens = sample_cellphone_lens
    waves = (0.587,)
    rays, ideal = _sample(lens, waves, 2, 1, 32, "uniform")
    merit = _RayMerit(lens, rays, ideal, waves, False, None, 0.0, 0.0)
    assert merit.rows(lens) is not None
    with torch.no_grad():
        lens.surfaces[5].d_next.add_(0.002)
        assert merit.rows(lens) is not None
        if change == "worse_glass":
            lens.surfaces[5].d_next.sub_(0.003)
        elif change == "new_air":
            lens.surfaces[6].d_next.sub_(0.017)
        else:
            lens.surfaces[-1].d_next.sub_(0.60)
    assert merit.rows(lens) is None


def test_gap_recovery_follows_constraints_without_weakening_after_acceptance(
    sample_cellphone_lens,
):
    from deeplens.geolens_pkg.optim_lm import _RayMerit, _sample

    lens = sample_cellphone_lens
    lens.init_constraints({"thick_edge_min": 0.1, "air_edge_min": 0.0})
    rays, ideal = _sample(lens, [0.587], 2, 1, 32, "uniform")
    merit = _RayMerit(lens, rays, ideal, [0.587], False, None, 0, 0.1)
    left = lens.surfaces[5]
    with torch.no_grad():
        left.d_next.add_(0.005)
        assert merit.rows(lens) is not None
        merit.accept_geometry(lens)
        left.d_next.sub_(0.001)
        assert merit.rows(lens) is None
        left.d_next.add_(0.01)
        assert merit.rows(lens) is not None
        merit.accept_geometry(lens)
        left.d_next.sub_(0.01)
        assert merit.rows(lens) is None

    # Resolving the overlap alone must not turn off the incentive to reach
    # the design's own minimum thickness. Zero minimums must remain finite.
    gaps = torch.zeros_like(merit.minimum_gaps)
    gaps[5] = 0.05
    gaps.requires_grad_(True)
    costs = sum(row.sum() for row in merit.recovery.costs(gaps))
    grad = torch.autograd.grad(costs, gaps)[0]
    assert grad.isfinite().all() and grad[5] < 0
    with torch.no_grad():
        gaps[5] = 0.1
    assert all(row.sum().item() == 0 for row in merit.recovery.costs(gaps))


@pytest.fixture
def unequal_rim_lens(device_auto):
    """Two optical faces that share a 1 mm radius but have different rims."""
    from deeplens import GeoLens
    from deeplens.geometric_surface import Aperture, Spheric

    lens = GeoLens(device=device_auto, dtype=torch.float64, pupil_sampling="uniform")
    lens.surfaces = [
        Aperture(r=0.35, d_next=0.1),
        Spheric(c=0.4, r=1.3, d_next=0.21071215252208, mat2="bk7"),
        Spheric(c=0.0, r=1.0, d_next=19.35, mat2="air"),
    ]
    lens.to(device_auto).astype(torch.float64)
    lens.aper_idx = 0
    lens.set_sensor((3.0, 3.0), (2000, 2000))
    lens.calc_foclen()
    lens.calc_pupil()
    lens.rfov = 0.03
    lens.obj_depth = -20000.0
    lens.init_constraints()
    return lens


def test_lm_improving_rim_bracket_cannot_create_glass_overlap(unequal_rim_lens):
    """A decreasing residual at the two different rims can hide a real crossing."""
    import math

    lens = unequal_rim_lens
    front = lens.surfaces[1]

    def thickness_at(radius):
        c = float(front.c.detach())
        return float(front.d_next.detach()) - c * radius**2 / (
            1 + math.sqrt(1 - (c * radius) ** 2)
        )

    assert thickness_at(1.0) == pytest.approx(0.002, abs=1e-7)
    assert thickness_at(1.3) < 0
    lens.optimize_lm(
        iterations=1,
        num_ring=1,
        num_arm=1,
        spp=64,
        wvln_list=[0.587],
        w_reg=0.001,
        lrs=[0.01, 0.01, 0, 0],
        optim_surf_range=[1],
        damping=10.0,
    )
    assert thickness_at(1.0) >= 0


@pytest.mark.parametrize("weight", [0.0, 0.1])
def test_lm_keeps_independent_clearance_floors_for_different_radii(
    unequal_rim_lens, weight
):
    from deeplens.geolens_pkg.optim_lm import _RayMerit, _sample

    lens = unequal_rim_lens
    rays, ideal = _sample(lens, [0.587], 1, 1, 64, "uniform")
    merit = _RayMerit(lens, rays, ideal, [0.587], False, None, 0.0, weight)
    assert merit.rows(lens) is not None
    front = lens.surfaces[1]
    with torch.no_grad():
        # The 1.3 mm rim improves, but the glass crosses at 1 mm.
        front.c.fill_(0.1)
        front.d_next.fill_(0.047)
        assert merit.rows(lens) is None
        front.d_next.fill_(0.07)
        assert merit.rows(lens) is not None
        merit.accept_geometry(lens)
        # The new physical gap remains positive but the rim bracket regresses.
        front.c.fill_(0.2)
        front.d_next.fill_(0.13)
        assert merit.rows(lens) is None


@pytest.mark.parametrize("initial", [0.002, -0.005])
def test_gap_cost_uses_actual_common_aperture_thickness(unequal_rim_lens, initial):
    from deeplens.geolens_pkg.optim_lm import _RayMerit, _sample

    lens = unequal_rim_lens
    lens.surfaces[1].d_next.add_(initial - 0.002)
    rays, ideal = _sample(lens, [0.587], 1, 1, 64, "uniform")
    merit = _RayMerit(lens, rays, ideal, [0.587], False, None, 0, 0.1)
    gaps = lens._bound_terms()[2]
    assert gaps[1].item() == pytest.approx(initial, abs=1e-7)
    penetration, shortfall = merit.recovery.costs(gaps)
    if initial > 0:
        assert penetration[1].item() == shortfall[1].item() == 0
    else:
        assert penetration[1].item() == pytest.approx(1.0)
        assert shortfall[1].item() == pytest.approx(
            (1 - initial / lens.thick_edge_min) ** 2
        )


def test_lm_material_tensors_on_the_lens_do_not_track_gradients(
    sample_singlet_lens,
):
    # Regression: an accepted material step put the model's requires_grad
    # n/V tensors on the real lens, so later traces built autograd graphs.
    lens = sample_singlet_lens
    history = lens.optimize_lm(
        optim_mat=True, iterations=2, num_ring=2, spp=64, w_reg=0.0
    )
    assert any(row.get("accepted") for row in history.values())
    glass = lens.surfaces[0].mat2
    assert glass.dispersion == "optimizable"
    assert not glass.n.requires_grad and not glass.V.requires_grad


def test_image_optimization_refreshes_the_pupil_without_shape_control(
    sample_singlet_lens, monkeypatch
):
    # Regression: optimize_image refreshed the pupil only inside the
    # shape-control branch, so with shape_control=False every checkpoint
    # sampled rays from the starting pupil.
    lens = sample_singlet_lens
    calls = []
    original = type(lens).calc_pupil

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(lens), "calc_pupil", counted)
    lens.optimize(
        iterations=4, test_per_iter=2, num_ring=2, spp=64, shape_control=False
    )
    # Checkpoints at 0 and 2, plus the final refresh.
    assert len(calls) >= 3
