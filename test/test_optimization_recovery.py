"""Physical chief-ray feasibility and optical state after optimizer failures."""

import pytest
import torch


def _clip_green_chief(lens, monkeypatch, *, trials_only):
    """Block one primary sample after the stop while leaving the rim intact."""
    trace = type(lens).trace2sensor
    initial_gap = lens.surfaces[-1].d_next.item()

    def clip(model, *args, **kwargs):
        ray = trace(model, *args, **kwargs)
        if trials_only and model.surfaces[-1].d_next.item() == initial_gap:
            return ray
        if ray.is_valid.ndim == 3 and abs(ray.wvln.item() - model.primary_wvln) < 1e-6:
            index = ray.stop_dist[-1, 0].argmin()
            ray.is_valid[-1, 0, index] = 0
        return ray

    monkeypatch.setattr(type(lens), "trace2sensor", clip)


@pytest.mark.parametrize("w_reg", [0.0, 0.1])
def test_lm_rejects_primary_chief_loss_despite_high_survival(
    sample_singlet_lens, monkeypatch, w_reg
):
    lens = sample_singlet_lens
    lens.d_sensor = lens.d_sensor.item() + 2
    before = lens.d_sensor.item()
    _clip_green_chief(lens, monkeypatch, trials_only=True)
    history = lens.optimize_lm(
        iterations=1,
        max_trials=2,
        num_ring=2,
        spp=64,
        w_reg=w_reg,
        optim_surf_range=[1],
        lrs=[1e-4, 0, 0, 0],
    )
    assert not history[1]["accepted"]
    assert lens.d_sensor.item() == before


def test_lm_keeps_geometric_only_lenses_without_a_stop(sample_singlet_lens):
    lens = sample_singlet_lens
    lens.d_sensor = lens.d_sensor.item() + 2
    lens.aper_idx = None
    history = lens.optimize_lm(
        iterations=1,
        num_ring=2,
        spp=64,
        w_reg=0.1,
        optim_surf_range=[1],
        lrs=[1e-4, 0, 0, 0],
    )
    assert history[1]["accepted"]
    assert history[1]["loss_total"] < history[0]["loss_total"]


@pytest.mark.parametrize("driver", ["optimize_lm", "optimize"])
def test_clipped_chief_cannot_start_regularized_optimization(
    sample_singlet_lens, monkeypatch, driver
):
    lens = sample_singlet_lens
    _clip_green_chief(lens, monkeypatch, trials_only=False)
    with pytest.raises(ValueError, match="chief"):
        getattr(lens, driver)(
            iterations=1,
            num_ring=2,
            num_arm=1,
            spp=64,
            w_reg=0.1,
            pupil_sampling="uniform",
            shape_control=False,
        )


@pytest.mark.parametrize("failure", ["callback", "next_step"])
def test_lm_interruption_preserves_accepted_optics(
    sample_singlet_lens, monkeypatch, tmp_path, failure
):
    from deeplens.geolens_pkg import optim_lm

    lens = sample_singlet_lens.astype(torch.float64)
    lens.d_sensor = lens.d_sensor.item() + 2
    before = lens.surfaces[-1].c.item()

    def interrupt(*args, **kwargs):
        raise RuntimeError("optimization interrupted")

    def progress(i, row):
        if i == 1:
            assert row["accepted"]
            if failure == "callback":
                interrupt()
            monkeypatch.setattr(optim_lm, "_linearize", interrupt)

    with pytest.raises(RuntimeError, match="optimization interrupted"):
        lens.optimize_lm(
            iterations=2,
            num_ring=2,
            spp=64,
            w_reg=0,
            optim_surf_range=[1],
            lrs=[0, 1e-4, 0, 0],
            result_dir=tmp_path,
            progress_callback=progress,
        )
    assert lens.surfaces[-1].c.item() != before
    assert not (tmp_path / "final.json").exists()
    cached = lens.efl, lens.fnum, lens.rfov_eff
    lens.calc_foclen()
    lens.calc_pupil()
    lens.calc_fov()
    assert cached == pytest.approx((lens.efl, lens.fnum, lens.rfov_eff))
