# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""GeoLens evaluation methods, figures, and combined analysis reports."""

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..analysis import distortion, illumination, spot
from ..analysis import mtf as transfer
from ..config import (
    GEO_GRID,
    INFINITY_DISTANCE,
    SPP_PSF,
    SPP_RENDER,
)

# RGB color definitions for wavelength visualization
RGB_RED = "#CC0000"
RGB_GREEN = "#006600"
RGB_BLUE = "#0066CC"
RGB_COLORS = [RGB_RED, RGB_GREEN, RGB_BLUE]
RGB_LABELS = ["R", "G", "B"]


class GeoLensEval:
    """Bind nominal measurements to GeoLens and prepare plots and reports."""

    calc_chief_ray = spot.calc_chief_ray
    _chief_or_centroid_xy = spot._chief_or_centroid_xy
    spot_points = spot.spot_points
    rms_map = spot.rms_map
    rms_map_rgb = spot.rms_map_rgb
    distortion_ftan = distortion.distortion_ftan
    calc_distortion_radial = distortion.calc_distortion_radial
    calc_distortion_map = distortion.calc_distortion_map
    calc_inv_distortion_map = distortion.calc_inv_distortion_map
    distortion_center = distortion.distortion_center
    calc_lateral_color = distortion.calc_lateral_color
    relative_field_to_sensor_y = transfer.relative_field_to_sensor_y
    mtf = transfer.mtf
    psf2mtf = staticmethod(transfer.psf2mtf)
    vignetting = illumination.vignetting

    @torch.no_grad()
    def draw_spot_radial(
        self,
        save_name="./lens_spot_radial.png",
        num_fov=5,
        depth=None,
        num_rays=SPP_PSF,
        wvln_list=None,
        direction="y",
        show=False,
    ):
        """Draw spot diagrams at evenly-spaced field angles along a chosen direction.

        A *spot diagram* visualizes the transverse ray-intercept distribution on
        the sensor plane for a point source at a given field angle and depth.
        It reveals the combined effect of all aberrations (spherical, coma,
        astigmatism, field curvature, chromatic, …).

        Field positions are sampled by **field angle** uniformly from on-axis
        (0) to full-field (``self.rfov``), so the ``FoV 1.0`` subplot reaches
        the full image height — consistent with ``analysis_spot()``.

        Algorithm:
            For each wavelength in ``wvln_list``:
                1. ``self.sample_radial_rays(direction)`` samples rays at
                   ``num_fov`` field angles in ``[0, self.rfov]`` along the
                   chosen direction.
                2. ``self.trace2sensor()`` traces them to the sensor.
                3. Valid ray (x, y) positions are scatter-plotted per subplot.
            All wavelengths are overlaid in a single figure with RGB coloring.

        Args:
            save_name (str): File path for the output PNG.
                Defaults to ``'./lens_spot_radial.png'``.
            num_fov (int): Number of field positions sampled uniformly from
                on-axis (0) to full-field. Defaults to 5.
            depth (float): Object distance in mm (negative = real object).
                When ``None`` or ``float('inf')`` (default ``None``), falls
                back to ``self.obj_depth``.
            num_rays (int): Rays per field position per wavelength.
                Defaults to ``SPP_PSF``.
            wvln_list (list[float]): Wavelengths in µm.  When ``None``
                (default), falls back to ``self.wvln_rgb``.
            direction (str): Sampling direction —
                ``"y"`` (meridional, default), ``"x"`` (sagittal),
                ``"diagonal"`` (45°).
            show (bool): If ``True``, display the figure interactively instead
                of saving to disk. Defaults to ``False``.
        """
        wvln_list = self.wvln_rgb if wvln_list is None else wvln_list
        assert isinstance(wvln_list, list), "wvln_list must be a list"
        if depth is None or depth == float("inf"):
            depth = self.obj_depth

        # Field fractions for subplot titles (0 -> on-axis, 1 -> full field)
        fov_fracs = torch.linspace(0, 1, num_fov)

        # Prepare figure
        fig, axs = plt.subplots(1, num_fov, figsize=(num_fov * 3.5, 3))
        axs = np.atleast_1d(axs)

        # Trace and draw each wavelength separately, overlaying results
        for wvln_idx, wvln in enumerate(wvln_list):
            # Sample rays by field angle (0 .. self.rfov) so FoV 1.0 reaches the
            # full image height, matching analysis_spot().
            ray = self.sample_radial_rays(
                num_field=num_fov,
                depth=depth,
                num_rays=num_rays,
                wvln=wvln,
                direction=direction,
                fov_max=self.rfov,
            )
            ray = self.trace2sensor(ray)
            ray_o = ray.o[..., :2].cpu().numpy()
            ray_valid_np = ray.is_valid.cpu().numpy()

            color = RGB_COLORS[wvln_idx % len(RGB_COLORS)]

            # Plot multiple spot diagrams in one figure
            for i in range(num_fov):
                valid = ray_valid_np[i, :]
                xi, yi = ray_o[i, :, 0], ray_o[i, :, 1]

                # Filter valid rays
                mask = valid > 0
                x_valid, y_valid = xi[mask], yi[mask]

                # Plot points and center of mass for this wavelength
                axs[i].scatter(x_valid, y_valid, 2, color=color, alpha=0.5)
                axs[i].set_aspect("equal", adjustable="datalim")
                axs[i].tick_params(axis="both", which="major", labelsize=6)
                if wvln_idx == 0:
                    axs[i].set_title(f"FoV {fov_fracs[i].item():.2f}", fontsize=8)

        if show:
            plt.show()
        else:
            assert save_name.endswith(".png"), "save_name must end with .png"
            plt.savefig(save_name, bbox_inches="tight", format="png", dpi=300)
        plt.close(fig)

    @torch.no_grad()
    def draw_spot_map(
        self,
        save_name="./lens_spot_map.png",
        num_grid=5,
        depth=None,
        num_rays=SPP_PSF,
        wvln_list=None,
        show=False,
    ):
        """Draw a 2-D grid of spot diagrams across the full field of view.

        Unlike ``draw_spot_radial`` (which samples only a radial slice),
        this method samples a ``num_grid × num_grid`` grid of field positions
        covering both the x (sagittal) and y (meridional) axes, revealing
        off-axis aberrations that are invisible in a 1-D radial scan.

        Grid field positions are sampled by **field angle**, spanning the full
        field on both axes so the corner cells reach the full image height —
        consistent with ``draw_spot_radial`` / ``analysis_spot``.

        Algorithm:
            For each wavelength in ``wvln_list``:
                1. ``self.sample_grid_rays()`` samples a ``grid_h × grid_w``
                   field-angle grid spanning horizontal ``[-hfov/2, hfov/2]``
                   and vertical ``[-vfov/2, vfov/2]`` angles.
                2. ``self.trace2sensor()`` traces them to the sensor.
                3. Valid (x, y) positions are scatter-plotted in the
                   corresponding subplot of the ``num_grid × num_grid`` figure.
            All wavelengths are overlaid with RGB coloring.

        Args:
            save_name (str): File path for the output PNG.
                Defaults to ``'./lens_spot_map.png'``.
            num_grid (int | tuple[int, int]): Number of grid points along each
                axis. Total subplots = ``grid_w * grid_h``. Defaults to 5.
            depth (float): Object distance in mm. When ``None`` (default),
                falls back to ``self.obj_depth``.
            num_rays (int): Rays per grid cell per wavelength.
                Defaults to ``SPP_PSF``.
            wvln_list (list[float]): Wavelengths in µm.  When ``None``
                (default), falls back to ``self.wvln_rgb``.
            show (bool): If ``True``, display interactively. Defaults to ``False``.
        """
        wvln_list = self.wvln_rgb if wvln_list is None else wvln_list
        depth = self.obj_depth if depth is None else depth
        assert isinstance(wvln_list, list), "wvln_list must be a list"
        if isinstance(num_grid, int):
            num_grid = (num_grid, num_grid)

        grid_w, grid_h = num_grid
        fig, axs = plt.subplots(grid_h, grid_w, figsize=(grid_w * 3, grid_h * 3))
        axs = np.atleast_2d(axs)

        # Loop wavelengths and overlay scatters
        for wvln_idx, wvln in enumerate(wvln_list):
            # Sample a field-angle grid spanning the full field so the corner
            # cells reach full image height. Shape [grid_h, grid_w, num_rays, 3].
            ray = self.sample_grid_rays(
                depth=depth, num_grid=num_grid, num_rays=num_rays, wvln=wvln
            )
            ray = self.trace2sensor(ray)

            # Convert to numpy, shape [grid_h, grid_w, num_rays, 2]
            ray_o = ray.o[..., :2].cpu().numpy()
            ray_valid_np = ray.is_valid.cpu().numpy()

            color = RGB_COLORS[wvln_idx % len(RGB_COLORS)]

            # Draw per grid cell
            for i in range(grid_h):
                for j in range(grid_w):
                    valid = ray_valid_np[i, j, :]
                    xi, yi = ray_o[i, j, :, 0], ray_o[i, j, :, 1]

                    # Filter valid rays
                    mask = valid > 0
                    x_valid, y_valid = xi[mask], yi[mask]

                    # Plot points for this wavelength
                    axs[i, j].scatter(x_valid, y_valid, 2, color=color, alpha=0.5)
                    axs[i, j].set_aspect("equal", adjustable="datalim")
                    axs[i, j].tick_params(axis="both", which="major", labelsize=6)

        if show:
            plt.show()
        else:
            assert save_name.endswith(".png"), "save_name must end with .png"
            plt.savefig(save_name, bbox_inches="tight", format="png", dpi=300)
        plt.close(fig)

    @torch.no_grad()
    def draw_distortion_radial(
        self,
        save_name=None,
        num_points=GEO_GRID,
        wvln=None,
        plane="meridional",
        show=False,
    ):
        """Draw distortion-vs-field-angle curve in Zemax style.

        Produces a plot with field angle on the y-axis and percent distortion
        on the x-axis, matching the layout convention used in Zemax OpticStudio.
        Useful for quick visual assessment of barrel / pincushion distortion.

        Algorithm:
            1. Call ``calc_distortion_radial`` to obtain field angles and
               fractional distortion values.
            2. Convert distortion to percent and plot.

        Args:
            save_name (str | None): File path for the output PNG.  If ``None``,
                auto-generates ``'./{plane}_distortion_inf.png'``.
            num_points (int): Number of field-angle samples.
                Defaults to ``GEO_GRID``.
            wvln (float): Wavelength in µm. When ``None`` (default), falls
                back to ``self.primary_wvln``.
            plane (str): ``'meridional'`` or ``'sagittal'``.
                Defaults to ``'meridional'``.
            show (bool): If ``True``, display interactively. Defaults to ``False``.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        rfov_deg = self.rfov * 180 / torch.pi

        # Calculate distortion at evenly-spaced field angles
        rfov_samples, distortions = self.calc_distortion_radial(
            num_points=num_points, wvln=wvln, plane=plane
        )

        # Missing measurements leave gaps in the plotted curve.
        values = distortions * 100

        # Create figure
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_title(f"{plane} Surface Distortion")

        # Draw distortion curve
        ax.plot(values, rfov_samples, linestyle="-", color="g", linewidth=1.5)

        # Draw reference line (vertical line)
        ax.axvline(x=0, color="k", linestyle="-", linewidth=0.8)

        # Set grid
        ax.grid(True, color="gray", linestyle="-", linewidth=0.5, alpha=1)

        # Dynamically adjust x-axis range
        value = np.abs(values[np.isfinite(values)]).max(initial=0.0)
        margin = value * 0.2  # 20% margin
        x_min, x_max = -max(0.2, value + margin), max(0.2, value + margin)

        # Set ticks
        x_ticks = np.linspace(-value, value, 3)
        y_ticks = np.linspace(0, rfov_deg, 3)

        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)

        # Format tick labels
        x_labels = [f"{x:.1f}%" for x in x_ticks]
        y_labels = [f"{y:.1f}" for y in y_ticks]

        ax.set_xticklabels(x_labels)
        ax.set_yticklabels(y_labels)

        # Set axis labels
        ax.set_xlabel("Distortion (%)")
        ax.set_ylabel("Field of View (degrees)")

        # Set axis range
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(0, rfov_deg)

        if show:
            plt.show()
        else:
            if save_name is None:
                save_name = f"./{plane}_distortion_inf.png"
            plt.savefig(save_name, bbox_inches="tight", format="png", dpi=300)
        plt.close(fig)

    @torch.no_grad()
    def draw_distortion_map(
        self, save_name=None, num_grid=16, depth=None, wvln=None, show=False
    ):
        """Draw a scatter plot of the distortion grid.

        Visualizes the output of ``calc_distortion_map()`` as a scatter plot on
        ``[-1, 1]`` normalized sensor coordinates.  An undistorted lens would
        show a perfect rectilinear grid; deviations reveal barrel or pincushion
        distortion.

        Args:
            save_name (str | None): File path for the output PNG.  If ``None``,
                auto-generates ``'./distortion_{depth}.png'``.
            num_grid (int): Grid resolution per axis. Defaults to 16.
            depth (float): Object distance in mm. When ``None`` (default),
                falls back to ``self.obj_depth``.
            wvln (float): Wavelength in µm. When ``None`` (default), falls
                back to ``self.primary_wvln``.
            show (bool): If ``True``, display interactively. Defaults to ``False``.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        depth = self.obj_depth if depth is None else depth
        # Ray tracing to calculate distortion map
        distortion_grid = self.calc_distortion_map(
            num_grid=num_grid, depth=depth, wvln=wvln
        )
        # Scale axes so the plot preserves the physical sensor aspect ratio:
        # longer side → ±1, shorter side → ±(shorter/longer).
        sensor_w, sensor_h = self.sensor_size
        max_half = max(sensor_w, sensor_h) / 2
        aspect_x = (sensor_w / 2) / max_half
        aspect_y = (sensor_h / 2) / max_half
        x1 = distortion_grid[..., 0].cpu().numpy() * aspect_x
        y1 = distortion_grid[..., 1].cpu().numpy() * aspect_y

        # Draw image
        fig, ax = plt.subplots()
        ax.set_axisbelow(True)
        ax.grid(True)
        ax.scatter(x1, y1, s=20, zorder=3)
        ax.axis("scaled")

        # Grid lines based on grid_size, scaled per axis so the overlay
        # matches the data extent (±aspect_x × ±aspect_y).
        ax.set_xticks(np.linspace(-aspect_x, aspect_x, num_grid))
        ax.set_yticks(np.linspace(-aspect_y, aspect_y, num_grid))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        if show:
            plt.show()
        else:
            depth_str = "inf" if depth == float("inf") else f"{-depth}mm"
            if save_name is None:
                save_name = f"./distortion_{depth_str}.png"
            plt.savefig(save_name, bbox_inches="tight", format="png", dpi=300)
        plt.close(fig)

    @torch.no_grad()
    def draw_mtf(
        self,
        save_name="./lens_mtf.png",
        relative_fov_list=[0.0, 0.7, 1.0],
        depth_list=None,
        psf_ks=128,
        show=False,
    ):
        """Draw a grid of MTF curves for multiple depths and field positions.

        Produces a ``len(depth_list) × len(relative_fov_list)`` subplot grid.
        Each subplot shows the tangential (T, solid) and sagittal (S, dashed)
        MTF for R, G, B wavelengths plus a vertical line at the sensor Nyquist
        frequency (``0.5 / pixel_size`` cycles/mm).

        Algorithm per subplot:
            1. Compute the RGB PSF via ``self.psf_rgb()`` at the specified
               ``(depth, relative_fov)`` with kernel size ``psf_ks``.
            2. For each wavelength channel, call ``psf2mtf()`` to obtain the
               tangential and sagittal MTF curves.
            3. Plot frequency vs MTF with RGB coloring (T solid, S dashed).

        Args:
            save_name (str): File path for the output PNG.
                Defaults to ``'./lens_mtf.png'``.
            relative_fov_list (list[float]): Relative field positions in
                ``[0, 1]`` as fractions of the half-diagonal FoV, where 0 =
                on-axis and 1 = full field at the sensor corner.
                Defaults to ``[0.0, 0.7, 1.0]``.
            depth_list (list[float]): Object depths in mm. Infinity uses
                collimated bundles. Defaults to ``[self.obj_depth]``.
            psf_ks (int): PSF kernel size in pixels (controls frequency
                resolution of the resulting MTF). Defaults to 128.
            show (bool): If ``True``, display interactively. Defaults to ``False``.
        """
        if depth_list is None:
            depth_list = [self.obj_depth]
        pixel_size = self.pixel_size
        nyquist_freq = 0.5 / pixel_size
        num_fovs = len(relative_fov_list)
        num_depths = len(depth_list)

        # Create figure and subplots (num_depths * num_fovs subplots)
        fig, axs = plt.subplots(
            num_depths, num_fovs, figsize=(num_fovs * 3, num_depths * 3), squeeze=False
        )

        # Iterate over depth and field of view
        for depth_idx, depth in enumerate(depth_list):
            for fov_idx, fov_relative in enumerate(relative_fov_list):
                # Calculate rgb PSF
                point = [0, -self.relative_field_to_sensor_y(fov_relative), depth]
                psf_rgb = self.psf_rgb(points=point, ks=psf_ks, recenter=True)
                ax = axs[depth_idx, fov_idx]

                # Calculate MTF curves for rgb wavelengths
                for wvln_idx, wvln in enumerate(self.wvln_rgb):
                    # Calculate tangential + sagittal MTF curves from PSF
                    psf = psf_rgb[wvln_idx]
                    if not torch.isfinite(psf).all() or psf.sum() <= 0:
                        ax.plot(
                            [],
                            [],
                            color=RGB_COLORS[wvln_idx],
                            label=f"{wvln * 1000:g} nm unavailable",
                        )
                        continue
                    freq, mtf_tan, mtf_sag = self.psf2mtf(psf, pixel_size)

                    # Plot MTF curves (tangential solid, sagittal dashed)
                    color = RGB_COLORS[wvln_idx % len(RGB_COLORS)]
                    wvln_label = RGB_LABELS[wvln_idx % len(RGB_LABELS)]
                    wvln_nm = int(wvln * 1000)
                    ax.plot(
                        freq,
                        mtf_tan,
                        color=color,
                        linestyle="-",
                        label=f"{wvln_label}({wvln_nm}nm)-T",
                    )
                    ax.plot(
                        freq,
                        mtf_sag,
                        color=color,
                        linestyle="--",
                        label=f"{wvln_label}({wvln_nm}nm)-S",
                    )

                # Draw Nyquist frequency
                ax.axvline(
                    x=nyquist_freq,
                    color="k",
                    linestyle=":",
                    linewidth=1.2,
                    label="Nyquist",
                )

                # Set title and label for subplot
                fov_deg = round(fov_relative * self.rfov * 180 / np.pi, 1)
                depth_str = (
                    "infinity"
                    if math.isinf(depth) or depth <= -INFINITY_DISTANCE
                    else f"{depth} mm"
                )
                ax.set_title(f"FOV: {fov_deg}deg, Depth: {depth_str}", fontsize=8)
                ax.set_xlabel("Spatial Frequency [cycles/mm]", fontsize=8)
                ax.set_ylabel("MTF", fontsize=8)
                ax.legend(fontsize=6)
                ax.tick_params(axis="both", which="major", labelsize=7)
                ax.grid(True)
                ax.set_ylim(0, 1.05)

        plt.tight_layout()
        if show:
            plt.show()
        else:
            assert save_name.endswith(".png"), "save_name must end with .png"
            plt.savefig(save_name, bbox_inches="tight", format="png", dpi=300)
        plt.close(fig)

    @torch.no_grad()
    def draw_vignetting(self, filename=None, depth=None, resolution=512, show=False):
        """Draw the vignetting map as a grayscale image with a colorbar.

        Computes the vignetting map via ``self.vignetting()``, bilinearly
        upsamples it to ``resolution × resolution``, and displays it as a
        grayscale image where white = no vignetting and black = fully vignetted.

        Args:
            filename (str | None): File path for the output PNG.  If ``None``,
                auto-generates ``'./vignetting_{depth}.png'``.
            depth (float): Object distance in mm. When ``None`` (default),
                falls back to ``self.obj_depth``.
            resolution (int): Output image size in pixels (square).
                Defaults to 512.
            show (bool): If ``True``, display interactively. Defaults to ``False``.
        """
        depth = self.obj_depth if depth is None else depth
        # Calculate vignetting map
        vignetting = self.vignetting(depth=depth)

        # Interpolate vignetting map to desired resolution
        vignetting = F.interpolate(
            vignetting.unsqueeze(0).unsqueeze(0),
            size=(resolution, resolution),
            mode="bilinear",
            align_corners=False,
        ).squeeze()

        fig, ax = plt.subplots()
        ax.set_title("Vignetting (fraction of rays transmitted)")
        im = ax.imshow(vignetting.cpu().numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])

        if show:
            plt.show()
        else:
            if filename is None:
                filename = f"./vignetting_{depth}.png"
            plt.savefig(filename, bbox_inches="tight", format="png", dpi=300)
        plt.close(fig)

    @torch.no_grad()
    def analysis_rendering(
        self,
        img_org,
        save_name=None,
        depth=None,
        spp=SPP_RENDER,
        unwarp=False,
        method="ray_tracing",
        show=False,
    ):
        """Render a test image through the lens and report PSNR / SSIM.

        Simulates what the sensor would capture if the given image were placed
        at the specified object distance.  The rendering accounts for all
        geometric aberrations (blur, distortion, vignetting, chromatic effects).
        Optionally applies an inverse distortion warp (``unwarp``) and reports
        quality metrics for both the raw and unwarped renderings.

        Algorithm:
            1. Convert ``img_org`` to a ``[1, 3, H, W]`` float tensor and
               temporarily set the sensor resolution to match.
            2. Call ``self.render()`` with the chosen method (ray tracing or
               PSF-map / PSF-patch convolution).
            3. Compute PSNR and SSIM between the original and rendered images.
            4. If ``unwarp=True``, apply ``self.unwarp()`` to correct geometric
               distortion and report metrics again.
            5. Restore the original sensor resolution.

        Args:
            img_org (np.ndarray | torch.Tensor): Source image with shape
                ``[H, W, 3]``, either uint8 ``[0, 255]`` or float ``[0, 1]``.
            save_name (str | None): Path prefix for saved PNGs.  If not
                ``None``, saves ``'{save_name}.png'`` and (if unwarped)
                ``'{save_name}_unwarped.png'``. Defaults to ``None``.
            depth (float): Object distance in mm. When ``None`` (default),
                falls back to ``self.obj_depth``.
            spp (int): Samples (rays) per pixel for rendering.
                Defaults to ``SPP_RENDER``.
            unwarp (bool): If ``True``, apply distortion correction after
                rendering. Defaults to ``False``.
            method (str): Rendering backend — ``'ray_tracing'``, ``'psf_map'``,
                or ``'psf_patch'``. Defaults to ``'ray_tracing'``.
            show (bool): If ``True``, display the result with matplotlib.
                Defaults to ``False``.

        Returns:
            img_render (torch.Tensor): Rendered (and optionally unwarped) image
                with shape ``[1, 3, H, W]``, float values in ``[0, 1]``.
        """
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
        from torchvision.utils import save_image

        depth = self.obj_depth if depth is None else depth
        # Change sensor resolution to match the image
        sensor_res_original = self.sensor_res
        if isinstance(img_org, np.ndarray):
            img = (
                torch.from_numpy(img_org).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            )
        elif torch.is_tensor(img_org):
            img = img_org.permute(2, 0, 1).unsqueeze(0).float()
            if img.max() > 1.0:
                img = img / 255.0
        img = img.to(self.device)
        self.set_sensor_res(sensor_res=img.shape[-2:])

        # Image rendering
        img_render = self.render(img, depth=depth, method=method, spp=spp)

        # Compute PSNR and SSIM
        img_np = img.squeeze(0).permute(1, 2, 0).cpu().numpy()
        render_np = (
            img_render.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().detach().numpy()
        )
        render_psnr = round(
            peak_signal_noise_ratio(img_np, render_np, data_range=1.0), 3
        )
        render_ssim = round(
            structural_similarity(img_np, render_np, channel_axis=2, data_range=1.0), 4
        )
        print(f"Rendered image: PSNR={render_psnr:.3f}, SSIM={render_ssim:.4f}")

        # Save image
        if save_name is not None:
            save_image(img_render, f"{save_name}.png")

        # Unwarp to correct geometry distortion
        if unwarp:
            img_render = self.unwarp(img_render, depth)

            # Compute PSNR and SSIM
            render_np = (
                img_render.squeeze(0)
                .permute(1, 2, 0)
                .clamp(0, 1)
                .cpu()
                .detach()
                .numpy()
            )
            render_psnr = round(
                peak_signal_noise_ratio(img_np, render_np, data_range=1.0), 3
            )
            render_ssim = round(
                structural_similarity(
                    img_np, render_np, channel_axis=2, data_range=1.0
                ),
                4,
            )
            print(
                f"Rendered image (unwarped): PSNR={render_psnr:.3f}, SSIM={render_ssim:.4f}"
            )

            if save_name is not None:
                save_image(img_render, f"{save_name}_unwarped.png")

        # Change the sensor resolution back
        self.set_sensor_res(sensor_res=sensor_res_original)

        # Show image
        if show:
            plt.imshow(img_render.cpu().squeeze(0).permute(1, 2, 0).numpy())
            plt.title("Rendered image")
            plt.axis("off")
            plt.show()
            plt.close()

        return img_render

    @torch.no_grad()
    def analysis_spot(self, num_field=3, depth=float("inf"), *, fov_max=None):
        """Compute RGB spot radii and ray throughput at multiple field positions.

        Traces rays at ``num_field`` evenly-spaced field positions along the
        meridional direction for three wavelengths (R, G, B), and computes
        polychromatic RMS and geometric spot radii referenced to the
        **combined centroid across all wavelengths** (matching Zemax's
        default "RMS Spot Radius w.r.t. Centroid").

        This provides a quick polychromatic spot-size summary used for design
        comparisons and printed to stdout during ``analysis()``.

        Algorithm (per field point):
            1. Trace R, G, B rays through the lens to the sensor.
            2. Pool all valid ray intercepts (across all three wavelengths)
               and compute one combined centroid ``c``.
            3. RMS = sqrt(mean(||xy - c||²)) over all pooled rays — a single
               polychromatic RMS that includes lateral chromatic aberration.
            4. radius = max(||xy - c||) over all pooled rays.
            5. Convert from mm to μm (× 1000).

        Args:
            num_field (int): Number of field positions sampled from on-axis
                to full-field. Defaults to 3.
            depth (float): Object distance in mm.  Use ``float('inf')`` for
                collimated light. Defaults to ``float('inf')``.
            fov_max (float, optional): Maximum object angle in radians. Defaults
                to the lens's current half-diagonal FoV. Supply a fixed angle
                to compare sensor positions at the same physical fields.

        Returns:
            rms_results (dict[str, dict[str, float]]): Spot analysis results
                keyed by field position string (e.g., ``'fov0.0'``,
                ``'fov0.5'``, ``'fov1.0'``). Each value is a dict with:
                    - ``'rms'``: Polychromatic RMS spot radius in μm.
                    - ``'radius'``: Polychromatic geometric spot radius in μm.
                    - ``'throughput'``: Fraction of sampled rays reaching the sensor;
                      zero marks a lost field even when its spot radius is zero.
        """
        avg_rms_radius_um, avg_geo_radius_um, throughput = spot.spot_radii(
            self, num_field, depth, fov_max=fov_max
        )

        # Print results
        print(f"Ray spot analysis results for depth {depth}:")
        print(
            f"RMS radius: FoV (0.0) {avg_rms_radius_um[0]:.3f} um, FoV (0.5) {avg_rms_radius_um[num_field // 2]:.3f} um, FoV (1.0) {avg_rms_radius_um[-1]:.3f} um"
        )
        print(
            f"Geo radius: FoV (0.0) {avg_geo_radius_um[0]:.3f} um, FoV (0.5) {avg_geo_radius_um[num_field // 2]:.3f} um, FoV (1.0) {avg_geo_radius_um[-1]:.3f} um"
        )
        print(
            f"Throughput: FoV (0.0) {throughput[0]:.3f}, FoV (0.5) {throughput[num_field // 2]:.3f}, FoV (1.0) {throughput[-1]:.3f}"
        )

        # Save to dict
        rms_results = {}
        fov_ls = torch.linspace(0, 1, num_field)
        for i in range(num_field):
            fov = round(fov_ls[i].item(), 2)
            rms_results[f"fov{fov}"] = {
                "rms": round(avg_rms_radius_um[i].item(), 4),
                "radius": round(avg_geo_radius_um[i].item(), 4),
                "throughput": round(throughput[i].item(), 4),
            }

        return rms_results

    @torch.no_grad()
    def analysis(
        self,
        save_name="./lens",
        depth=float("inf"),
        full_eval=False,
        render=False,
        render_unwarp=False,
        lens_title=None,
        show=False,
    ):
        """Run a comprehensive optical analysis pipeline for the lens.

        This is the main entry point for evaluating a lens design.  It chains
        multiple evaluation steps in order, saving all plots with a common
        ``save_name`` prefix.

        Execution flow:
            1. **Always**: draw the lens layout (``draw_layout``) and compute
               polychromatic spot RMS/radius (``analysis_spot``).
            2. **If** ``full_eval=True``: additionally generate:
               - Spot diagram (``draw_spot_radial``).
               - MTF grid (``draw_mtf``).
               - Distortion curve (``draw_distortion_radial``).
               - Vignetting map (``draw_vignetting``).
            3. **If** ``render=True``: render a test chart image through the
               lens and report PSNR/SSIM (``analysis_rendering``).

        Args:
            save_name (str): Path prefix for all output files.  Each plot
                appends a suffix (e.g., ``'_spot.png'``, ``'_mtf.png'``).
                Defaults to ``'./lens'``.
            depth (float): Object distance in mm.  ``float('inf')`` is replaced
                by ``self.obj_depth`` for rendering and vignetting.
                Defaults to ``float('inf')``.
            full_eval (bool): If ``True``, run all evaluation plots.  If
                ``False``, only layout + spot RMS. Defaults to ``False``.
            render (bool): If ``True``, render a test image through the lens.
                Defaults to ``False``.
            render_unwarp (bool): If ``True`` (and ``render=True``), also
                produce an unwarped rendering. Defaults to ``False``.
            lens_title (str | None): Title string for the layout plot.
                Defaults to ``None``.
            show (bool): If ``True``, display all plots interactively.
                Defaults to ``False``.
        """
        # Draw lens layout and ray path
        self.draw_layout(
            filename=f"{save_name}.png",
            lens_title=lens_title,
            depth=depth,
            show=show,
        )

        # Calculate RMS error
        self.analysis_spot(depth=depth)

        # Comprehensive optical evaluation
        if full_eval:
            # Draw spot diagram
            self.draw_spot_radial(
                save_name=f"{save_name}_spot.png",
                depth=depth,
                show=show,
            )

            # Draw MTF
            if depth == float("inf"):
                self.draw_mtf(
                    depth_list=[self.obj_depth],
                    save_name=f"{save_name}_mtf.png",
                    show=show,
                )
            else:
                self.draw_mtf(
                    depth_list=[depth],
                    save_name=f"{save_name}_mtf.png",
                    show=show,
                )

            # Draw distortion
            self.draw_distortion_radial(
                save_name=f"{save_name}_distortion.png",
                show=show,
            )

            # Draw vignetting
            eval_depth = self.obj_depth if depth == float("inf") else depth
            self.draw_vignetting(
                filename=f"{save_name}_vignetting.png",
                depth=eval_depth,
                show=show,
            )

        # Render an image, compute PSNR and SSIM
        if render:
            depth = self.obj_depth if depth == float("inf") else depth
            img_org = Image.open("./datasets/charts/NBS_1963_1k.png").convert("RGB")
            img_org = np.array(img_org)
            self.analysis_rendering(
                img_org,
                depth=depth,
                spp=SPP_RENDER,
                unwarp=render_unwarp,
                save_name=f"{save_name}_render",
                show=show,
            )
