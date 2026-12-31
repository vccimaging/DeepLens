"""Tests for deeplens/optics/geolens_pkg/eval.py — GeoLensEval mixin.

All methods are tested via GeoLens instances (mixin architecture).
"""

import logging
import os

import numpy as np
import pytest
import torch

from deeplens.config import SPP_PSF
from deeplens.light import Ray


class TestChiefRay:
    """Tests for physical-stop chief-ray extraction and PSF integration."""

    def test_extracts_closest_stop_sample_even_if_later_invalid(
        self, sample_cellphone_lens
    ):
        lens = sample_cellphone_lens
        device = lens.device
        o = torch.tensor(
            [
                [[0.0, 0.0, 1.0], [1.0, 2.0, 1.0], [2.0, 4.0, 1.0]],
                [[3.0, 6.0, 1.0], [4.0, 8.0, 1.0], [5.0, 10.0, 1.0]],
            ],
            device=device,
            dtype=lens.dtype,
        )
        d = torch.tensor(
            [
                [[0.0, 0.0, 1.0], [0.1, 0.2, 1.0], [0.2, 0.4, 1.0]],
                [[0.3, 0.6, 1.0], [0.4, 0.8, 1.0], [0.5, 1.0, 1.0]],
            ],
            device=device,
            dtype=lens.dtype,
        )
        ray = Ray(o, d, wvln=lens.primary_wvln, device=device)
        ray.stop_dist = torch.tensor(
            [[0.8, 0.05, 0.4], [0.5, 0.1, 0.2]],
            device=device,
            dtype=lens.dtype,
        )
        ray.is_valid = torch.tensor(
            [[1.0, 1.0, 1.0], [1.0, 0.0, 1.0]],
            device=device,
            dtype=lens.dtype,
        )

        chief = lens.calc_chief_ray(ray=ray)

        assert chief.o.shape == (2, 1, 3)
        torch.testing.assert_close(chief.o[:, 0], ray.o[:, 1])
        torch.testing.assert_close(
            chief.is_valid,
            torch.tensor([[1.0], [0.0]], device=device, dtype=lens.dtype),
        )
        expected_residual = torch.tensor(
            [[0.05], [0.1]], device=device, dtype=lens.dtype
        )
        torch.testing.assert_close(chief.stop_dist, expected_residual)
        assert torch.isfinite(chief.stop_dist).all()

    def test_extracts_from_recorded_distances_without_stop_geometry(
        self, sample_cellphone_lens
    ):
        lens = sample_cellphone_lens
        ray = Ray(
            torch.tensor(
                [[0.0, 0.0, 1.0], [1.0, 2.0, 1.0]],
                device=lens.device,
                dtype=lens.dtype,
            ),
            torch.tensor([[0.0, 0.0, 1.0]], device=lens.device).expand(2, 3),
            wvln=lens.primary_wvln,
            device=lens.device,
        )
        ray.stop_dist = ray.o.new_tensor([0.8, 0.05])

        # A traced bundle already contains everything needed for selection.
        lens.surfaces = []
        lens.aper_idx = None
        chief = lens.calc_chief_ray(ray=ray)

        torch.testing.assert_close(chief.o, ray.o[1:2])
        torch.testing.assert_close(chief.stop_dist, ray.o.new_tensor([0.05]))
        assert chief.is_valid.all()

    def test_requires_one_input_mode_and_sampling_for_path(self, sample_cellphone_lens):
        lens = sample_cellphone_lens
        device = lens.device
        points = torch.tensor(
            [[0.0, 0.0, lens.obj_depth]], device=device, dtype=lens.dtype
        )
        bare_ray = Ray(
            torch.zeros(4, 3, device=device, dtype=lens.dtype),
            torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=lens.dtype).repeat(
                4, 1
            ),
            wvln=lens.primary_wvln,
            device=device,
        )

        with pytest.raises(ValueError, match="exactly one"):
            lens.calc_chief_ray()
        with pytest.raises(ValueError, match="exactly one"):
            lens.calc_chief_ray(points, ray=bare_ray)
        with pytest.raises(ValueError, match="does not contain its earlier path"):
            lens.calc_chief_ray(ray=bare_ray, record=True)

    @pytest.mark.parametrize("recorded_dist", [None, float("inf"), float("nan")])
    def test_reports_when_no_sample_reaches_stop(
        self, sample_cellphone_lens, recorded_dist
    ):
        lens = sample_cellphone_lens
        device = lens.device
        ray = Ray(
            torch.zeros(3, 3, device=device, dtype=lens.dtype),
            torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=lens.dtype).repeat(
                3, 1
            ),
            wvln=lens.primary_wvln,
            device=device,
        )
        if recorded_dist is not None:
            ray.stop_dist = torch.full(
                (3,), recorded_dist, device=device, dtype=lens.dtype
            )

        chief = lens.calc_chief_ray(ray=ray)

        assert not chief.is_valid.any()
        assert torch.isinf(chief.stop_dist).all()
        assert ray.is_valid.all()

    def test_samples_points_and_returns_selected_path(self, sample_cellphone_lens):
        lens = sample_cellphone_lens
        torch.manual_seed(11)
        points = torch.tensor(
            [[0.0, 0.0, lens.obj_depth]],
            device=lens.device,
            dtype=lens.dtype,
        )

        chief, path = lens.calc_chief_ray(points, num_rays=256, record=True)

        assert chief.o.shape == (1, 1, 3)
        assert chief.is_valid.shape == (1, 1)
        assert chief.is_valid.all()
        assert torch.isfinite(chief.stop_dist).all()
        assert (chief.stop_dist < 0.25).all()
        assert len(path) == len(lens.surfaces) + 2
        assert all(p.shape == (1, 1, 3) for p in path)
        torch.testing.assert_close(path[-1], chief.o)

    def test_psf_center_uses_chief_ray_and_falls_back_per_field(
        self, sample_cellphone_lens, monkeypatch, caplog
    ):
        lens = sample_cellphone_lens
        device = lens.device
        points = torch.tensor(
            [[0.0, 0.0, lens.obj_depth], [0.0, 100.0, lens.obj_depth]],
            device=device,
            dtype=lens.dtype,
        )
        fake = Ray(
            torch.tensor(
                [[[1.25, -0.75, 0.0]], [[9.0, 9.0, 0.0]]],
                device=device,
                dtype=lens.dtype,
            ),
            torch.tensor(
                [[[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]]],
                device=device,
                dtype=lens.dtype,
            ),
            wvln=lens.primary_wvln,
            device=device,
        )
        fake.is_valid = torch.tensor([[1.0], [0.0]], device=device, dtype=lens.dtype)

        def fake_calc_chief_ray(points_obj, num_rays):
            assert points_obj is points
            assert num_rays > 0
            return fake

        monkeypatch.setattr(lens, "calc_chief_ray", fake_calc_chief_ray)
        caplog.set_level(logging.INFO, logger="deeplens.geolens_pkg.psf_compute")
        pinhole = lens.psf_center(points, method="pinhole")
        center = lens.psf_center(points, method="chief_ray")

        torch.testing.assert_close(center[0], -fake.o[0, 0, :2])
        torch.testing.assert_close(center[1], pinhole[1])
        assert "1 of 2 chief rays are invalid" in caplog.text

    def test_psf_center_extracts_from_supplied_bundle(self, sample_cellphone_lens):
        lens = sample_cellphone_lens
        torch.manual_seed(3)
        points = torch.tensor(
            [[0.0, 0.0, lens.obj_depth], [0.0, 100.0, lens.obj_depth]],
            device=lens.device,
            dtype=lens.dtype,
        )
        ray = lens.trace2sensor(lens.sample_from_points(points, num_rays=512))

        center = lens.psf_center(points, method="chief_ray", ray=ray)
        chief = lens.calc_chief_ray(ray=ray)

        assert center.shape == (2, 2)
        torch.testing.assert_close(center, -chief.o[:, 0, :2])
        assert chief.is_valid.all()

    def test_psf_reuses_traced_bundle_at_primary_wavelength(
        self, sample_cellphone_lens, monkeypatch
    ):
        lens = sample_cellphone_lens
        calls = []
        real_psf_center = lens.psf_center

        def spy_psf_center(points_obj, method="chief_ray", ray=None):
            calls.append((method, ray is not None))
            return real_psf_center(points_obj, method=method, ray=ray)

        monkeypatch.setattr(lens, "psf_center", spy_psf_center)
        point = torch.tensor([0.0, 0.3, -10000.0], device=lens.device)

        lens.psf(point, ks=16, spp=SPP_PSF)
        lens.psf(point, ks=16, spp=SPP_PSF, wvln=lens.primary_wvln + 0.05)
        lens.psf(point, ks=16, spp=SPP_PSF, recenter=False)

        assert calls == [("chief_ray", True), ("chief_ray", False), ("pinhole", False)]

    def test_psf_center_no_stop_falls_back_to_pinhole(
        self, sample_cellphone_lens, caplog
    ):
        lens = sample_cellphone_lens
        points = torch.tensor(
            [[0.0, 20.0, lens.obj_depth]], device=lens.device, dtype=lens.dtype
        )
        pinhole = lens.psf_center(points, method="pinhole")

        lens.aper_idx = None
        center = lens.psf_center(points, method="chief_ray")

        torch.testing.assert_close(center, pinhole)
        assert "no aperture stop" in caplog.text

    def test_chief_or_centroid_falls_back_per_field(
        self, sample_cellphone_lens, caplog
    ):
        lens = sample_cellphone_lens
        device = lens.device
        o = torch.rand(2, 4, 3, device=device, dtype=lens.dtype)
        d = torch.tensor([[0.0, 0.0, 1.0]], device=device, dtype=lens.dtype).expand(
            2, 4, 3
        )
        ray = Ray(o.clone(), d, wvln=lens.primary_wvln, device=device)
        inf = float("inf")
        ray.stop_dist = torch.tensor(
            [[0.8, 0.05, 0.4, 0.6], [inf, inf, inf, inf]],
            device=device,
            dtype=lens.dtype,
        )

        xy = lens._chief_or_centroid_xy(ray)

        assert any(
            record.name == "deeplens.geolens_pkg.eval"
            and record.levelno == logging.WARNING
            and "using the bundle centroid" in record.getMessage()
            for record in caplog.records
        )

        # Field 0: chief-ray sample (index 1). Field 1: no sample reached the
        # stop, so the valid-ray centroid is used instead.
        torch.testing.assert_close(xy[0], ray.o[0, 1, :2])
        torch.testing.assert_close(xy[1], ray.o[1].mean(dim=0)[:2])

    def test_fov_mode_full_field_camera_lens(self, sample_camera_lens):
        # Regression for the removed fan-based ray aiming: the discrete
        # selection must stay close to the stop centre at full field, where
        # the old single-pass fan missed by ~0.12 stop radii on this lens.
        lens = sample_camera_lens
        rfov_deg = float(lens.rfov * 180.0 / torch.pi)
        angles = torch.tensor(
            [0.5 * rfov_deg, rfov_deg], device=lens.device, dtype=torch.float32
        )

        torch.manual_seed(5)
        chief = lens.calc_chief_ray(fov=angles)

        assert chief.o.shape == (2, 1, 3)
        assert chief.is_valid.all()
        assert torch.isfinite(chief.stop_dist).all()
        assert (chief.stop_dist < 0.1).all()

    def test_fov_mode_heights_increase_and_record_path(self, sample_cellphone_lens):
        lens = sample_cellphone_lens
        rfov_deg = float(lens.rfov * 180.0 / torch.pi)
        angles = torch.linspace(0.2 * rfov_deg, rfov_deg, 4, device=lens.device)

        torch.manual_seed(5)
        chief, path = lens.calc_chief_ray(fov=angles, record=True)

        assert chief.o.shape == (4, 1, 3)
        assert chief.is_valid.all()
        heights = chief.o[:, 0, 1].abs()
        assert (heights[1:] > heights[:-1]).all()
        assert len(path) == len(lens.surfaces) + 2
        assert all(p.shape == (4, 1, 3) for p in path)
        torch.testing.assert_close(path[-1], chief.o)

    def test_fov_mode_rejects_bad_inputs(self, sample_cellphone_lens):
        lens = sample_cellphone_lens
        with pytest.raises(ValueError, match="Invalid plane"):
            lens.calc_chief_ray(fov=[0.0, 5.0], plane="diagonal")
        with pytest.raises(ValueError, match="1-D"):
            lens.calc_chief_ray(fov=[[0.0, 5.0]])
        points = torch.tensor(
            [[0.0, 0.0, lens.obj_depth]], device=lens.device, dtype=lens.dtype
        )
        with pytest.raises(ValueError, match="exactly one"):
            lens.calc_chief_ray(points, fov=[5.0])


class TestRMSMap:
    """Tests for rms_map and rms_map_rgb."""

    def test_rms_map_shape(self, sample_singlet_lens):
        """rms_map returns a grid of positive RMS values."""
        lens = sample_singlet_lens
        rms, centroid = lens.rms_map(num_grid=(3, 3))
        assert rms.shape == (3, 3)
        assert (rms >= 0).all()
        assert centroid.shape == (3, 3, 2)

    def test_rms_map_rgb_shape(self, sample_singlet_lens):
        """rms_map_rgb returns [3, grid_h, grid_w] with 3 RGB channels."""
        lens = sample_singlet_lens
        rms_rgb = lens.rms_map_rgb(num_grid=(3, 3))
        assert rms_rgb.shape == (3, 3, 3)
        assert (rms_rgb >= 0).all()


class TestDistortion:
    """Tests for distortion analysis."""

    def test_calc_distortion_radial(self, sample_singlet_lens):
        """calc_distortion_radial returns field angles and distortion arrays."""
        lens = sample_singlet_lens
        rfov_samples, distortions = lens.calc_distortion_radial(num_points=5)
        assert len(rfov_samples) == 5
        assert len(distortions) == 5
        assert rfov_samples[0] == 0.0
        assert rfov_samples[-1] > 0.0

    def test_calc_distortion_map_shape(self, sample_singlet_lens):
        """calc_distortion_map returns [grid_h, grid_w, 2]."""
        lens = sample_singlet_lens
        dist_map = lens.calc_distortion_map(num_grid=(3, 3))
        assert dist_map.shape == (3, 3, 2)


class TestMTF:
    """Tests for MTF computation."""

    def test_mtf_returns_three_arrays(self, sample_singlet_lens):
        """mtf() returns (freq, mtf_tan, mtf_sag)."""
        lens = sample_singlet_lens
        freq, mtf_tan, mtf_sag = lens.mtf(fov=0.0)
        assert len(freq) > 0
        assert len(mtf_tan) == len(freq)
        assert len(mtf_sag) == len(freq)

    def test_mtf_values_in_range(self, sample_singlet_lens):
        """MTF values should be in [0, 1]."""
        lens = sample_singlet_lens
        freq, mtf_tan, mtf_sag = lens.mtf(fov=0.0)
        assert all(0 <= v <= 1.01 for v in mtf_tan)
        assert all(0 <= v <= 1.01 for v in mtf_sag)

    def test_psf2mtf_static(self, sample_singlet_lens):
        """psf2mtf is a static method that converts PSF to MTF."""
        lens = sample_singlet_lens
        psf = torch.rand(64, 64)
        psf /= psf.sum()
        freq, mtf_tan, mtf_sag = lens.psf2mtf(psf, pixel_size=lens.pixel_size)
        assert len(freq) > 0

    def test_draw_mtf_plots_tangential_and_sagittal_curves(
        self, sample_singlet_lens, test_output_dir, monkeypatch
    ):
        """draw_mtf plots both T and S curves for every RGB wavelength."""
        from matplotlib.axes import Axes

        lens = sample_singlet_lens
        path = os.path.join(test_output_dir, "test_mtf_ts_curves.png")

        def fake_psf_rgb(points, ks, recenter=True):
            return torch.ones(3, 8, 8, device=lens.device)

        def fake_psf2mtf(psf, pixel_size):
            freq = np.array([10.0, 20.0])
            mtf_tan = np.array([0.8, 0.5])
            mtf_sag = np.array([0.7, 0.4])
            return freq, mtf_tan, mtf_sag

        labels_and_styles = []
        original_plot = Axes.plot

        def spy_plot(ax, *args, **kwargs):
            label = kwargs.get("label")
            linestyle = kwargs.get("linestyle")
            if label and label.endswith(("-T", "-S")):
                labels_and_styles.append((label, linestyle))
            return original_plot(ax, *args, **kwargs)

        monkeypatch.setattr(lens, "psf_rgb", fake_psf_rgb)
        monkeypatch.setattr(lens, "psf2mtf", fake_psf2mtf)
        monkeypatch.setattr(Axes, "plot", spy_plot)

        lens.draw_mtf(
            save_name=path,
            relative_fov_list=[0.0],
            depth_list=[lens.obj_depth],
            psf_ks=8,
        )

        assert os.path.exists(path)
        assert sum(label.endswith("-T") for label, _ in labels_and_styles) == 3
        assert sum(label.endswith("-S") for label, _ in labels_and_styles) == 3
        assert {style for _, style in labels_and_styles} == {"-", "--"}


class TestSpotSampling:
    """Regression tests for field-angle spot diagram sampling."""

    def test_radial_sampling_defaults_to_rfov_eff(self, sample_singlet_lens):
        """The final radial sample reaches rfov_eff by default, rfov on request."""
        lens = sample_singlet_lens

        for fov_max, expected in ((None, lens.rfov_eff), (lens.rfov, lens.rfov)):
            ray = lens.sample_radial_rays(
                num_field=3,
                depth=float("inf"),
                num_rays=8,
                direction="y",
                fov_max=fov_max,
            )
            field_angles = torch.atan2(ray.d[..., 1], ray.d[..., 2])

            assert torch.allclose(
                field_angles[0], torch.zeros_like(field_angles[0]), atol=1e-6
            )
            assert torch.allclose(
                field_angles[-1],
                torch.full_like(field_angles[-1], expected),
                atol=1e-5,
            )

    def test_radial_diagonal_lands_at_radial_fov(self, sample_singlet_lens):
        """Diagonal fields sit at the requested radial angle, not sqrt(2) beyond."""
        lens = sample_singlet_lens
        ray = lens.sample_radial_rays(
            num_field=3,
            depth=float("inf"),
            num_rays=8,
            direction="diagonal",
        )

        # Radial angle of the chief direction: atan(hypot(dx, dy) / dz)
        radial = torch.atan2(ray.d[..., :2].norm(dim=-1), ray.d[..., 2])

        assert torch.allclose(
            radial[-1],
            torch.full_like(radial[-1], lens.rfov_eff),
            atol=1e-5,
        )
        # 45 degree azimuth: the two components stay equal
        assert torch.allclose(ray.d[-1, :, 0], ray.d[-1, :, 1], atol=1e-6)


class TestVignetting:
    """Tests for vignetting analysis."""

    def test_vignetting_shape_and_range(self, sample_singlet_lens):
        """vignetting() returns values in [0, 1] with center ~ 1."""
        lens = sample_singlet_lens
        vig = lens.vignetting(num_grid=(3, 3))
        assert vig.shape == (3, 3)
        assert (vig >= 0).all()
        assert (vig <= 1.01).all()
        # Center vignetting should be close to 1
        center = vig[1, 1]
        assert center > 0.5


class TestDrawSmoke:
    """Smoke tests for visualization methods (just verify they don't crash)."""

    def test_draw_spot_radial(self, sample_singlet_lens, test_output_dir):
        """draw_spot_radial produces a file."""
        lens = sample_singlet_lens
        path = os.path.join(test_output_dir, "test_spot_radial.png")
        lens.draw_spot_radial(save_name=path, num_fov=2, num_rays=64)
        assert os.path.exists(path)

    def test_draw_spot_map(self, sample_singlet_lens, test_output_dir):
        """draw_spot_map produces a file."""
        lens = sample_singlet_lens
        path = os.path.join(test_output_dir, "test_spot_map.png")
        lens.draw_spot_map(save_name=path, num_grid=2, num_rays=64)
        assert os.path.exists(path)

    def test_draw_distortion_radial(self, sample_singlet_lens, test_output_dir):
        """draw_distortion_radial produces a file."""
        lens = sample_singlet_lens
        path = os.path.join(test_output_dir, "test_distortion_radial.png")
        lens.draw_distortion_radial(save_name=path)
        assert os.path.exists(path)

    def test_draw_mtf(self, sample_singlet_lens, test_output_dir):
        """draw_mtf produces a file."""
        lens = sample_singlet_lens
        path = os.path.join(test_output_dir, "test_mtf.png")
        lens.draw_mtf(save_name=path)
        assert os.path.exists(path)

    def test_draw_vignetting(self, sample_singlet_lens, test_output_dir):
        """draw_vignetting produces a file."""
        lens = sample_singlet_lens
        path = os.path.join(test_output_dir, "test_vignetting.png")
        lens.draw_vignetting(filename=path)
        assert os.path.exists(path)


def test_rms_map_at_infinity_matches_a_distant_grid():
    """depth=inf traces collimated bundles instead of failing on infinite points."""
    from deeplens import GeoLens

    # float64: a 10 km point-source grid is itself too coarse in float32.
    lens = GeoLens("datasets/lenses/camera/rf24mm_f1.8.json", dtype=torch.float64)
    torch.manual_seed(0)
    far, far_center = lens.rms_map(num_grid=3, depth=-1e7)
    torch.manual_seed(0)
    inf, inf_center = lens.rms_map(num_grid=3, depth=float("inf"))
    assert torch.allclose(inf, far, atol=2e-4)  # mm
    assert torch.allclose(inf_center, far_center, atol=2e-4)
    assert lens.rms_map_rgb(num_grid=3, depth=float("inf")).shape == (3, 3, 3)


def test_distortion_masks_invalid_edge_and_axis_helpers(
    sample_singlet_lens, monkeypatch
):
    """Ignore positions of chief rays that never reached the sensor."""
    lens = sample_singlet_lens
    trace = lens.calc_chief_ray

    def clipped(**kwargs):
        chief = trace(**kwargs)
        # The last sampled field and first on-axis helper are lost.
        chief.is_valid[-3:-1] = 0
        return chief

    monkeypatch.setattr(lens, "calc_chief_ray", clipped)
    _, distortion = lens.calc_distortion_radial(num_points=5)
    assert np.isnan(distortion[[0, -1]]).all()
    assert np.isfinite(distortion[1:-1]).all()


def test_distortion_on_axis_limit_is_stable():
    """The on-axis value is extrapolated, not measured at a noisy tiny angle."""
    from deeplens import GeoLens

    lens = GeoLens("datasets/lenses/cooke.json", dtype=torch.float64)
    peaks, axis = [], []
    for seed in range(3):
        torch.manual_seed(seed)
        _, distortion = lens.calc_distortion_radial()
        peaks.append(np.abs(distortion).max())
        axis.append(distortion[0])
    # The Cooke triplet stays within about 0.16%; the tiny-angle sample used to
    # read between -1.3% and -5.3% from call to call.
    assert max(peaks) < 0.003 and max(peaks) - min(peaks) < 5e-4
    assert max(abs(a) for a in axis) < 0.003

    wide = GeoLens("datasets/lenses/camera/rf24mm_f1.8.json", dtype=torch.float64)
    for num_points in (1, 2, 5):
        angles, distortion = wide.calc_distortion_radial(num_points=num_points)
        assert angles[0] == 0 and len(distortion) == num_points
        assert abs(distortion[0]) < 5e-4  # on-axis limit, not the edge value


def test_relative_field_one_is_the_full_field_at_the_corner():
    """Relative field 1 places the PSF object at the half-diagonal FoV, imaged at the corner."""
    from deeplens import GeoLens

    lens = GeoLens("datasets/lenses/cellphone/cellphone68deg.json", dtype=torch.float64)
    half_h = lens.sensor_size[1] / 2
    y = lens.relative_field_to_sensor_y(1.0)
    assert y * half_h == pytest.approx(float(lens.foclen) * np.tan(float(lens.rfov)))
    assert y > 1.0  # beyond the sensor half-height
    depth = -1e4
    scale = lens.calc_scale(depth)
    center = lens.psf_center(
        torch.tensor([[0.0, -y * scale * half_h, depth]], dtype=torch.float64)
    )
    assert float(center.norm()) == pytest.approx(lens.r_sensor, rel=0.01)


def test_lateral_color_is_the_chief_ray_shift_from_the_primary(tmp_path):
    """Lateral colour matches dense chief rays and vanishes without dispersion."""
    import json

    from deeplens import GeoLens

    source = "datasets/lenses/cellphone/cellphone68deg.json"
    lens = GeoLens(source, dtype=torch.float64)
    torch.manual_seed(7)
    state = torch.get_rng_state()
    angles, lateral = lens.calc_lateral_color(num_points=5)
    assert torch.equal(torch.get_rng_state(), state)  # caller's samples untouched
    assert lateral.shape == (3, 5)
    assert angles[-1] == pytest.approx(np.degrees(float(lens.rfov)), rel=1e-6)
    primary = lens.wvln_rgb.index(lens.primary_wvln)
    assert np.all(lateral[primary] == 0) and np.abs(lateral[:, 0]).max() < 1e-4

    # This lens has a front stop. Use the exact center of a dense grid as
    # the reference so random offsets cannot masquerade as lateral color.
    lens.pupil_sampling = "uniform"
    fov = torch.tensor(angles, dtype=torch.float64)
    dense = [
        lens.calc_chief_ray(fov=fov, wvln=wvln, num_rays=65536).o[..., 0, 1].abs()
        for wvln in (lens.primary_wvln, 0.486)
    ]
    np.testing.assert_allclose(
        lateral[2], (dense[1] - dense[0]).cpu().numpy(), atol=2e-4
    )
    assert lateral[2, -1] < -0.004

    # Without dispersion every wavelength traces the same shared pupil samples.
    prescription = json.loads(open(source).read())
    for surface in prescription["surfaces"]:
        if surface.get("mat2", "air") != "air":
            surface["mat2"] = "1.55/1e9"
    flat_path = tmp_path / "flat.json"
    flat_path.write_text(json.dumps(prescription))
    flat = GeoLens(str(flat_path), dtype=torch.float64)
    _, flat_lateral = flat.calc_lateral_color(num_points=5)
    assert np.abs(flat_lateral).max() < 1e-6
