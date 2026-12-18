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
