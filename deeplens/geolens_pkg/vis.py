# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Visualization functions for GeoLens.

Functions:
    Ray Sampling (2D):
        - sample_parallel_2D(): Sample parallel rays (2D) in object space
        - sample_point_source_2D(): Sample point source rays (2D) in object space

    2D Layout Visualization:
        - draw_layout(): Plot 2D lens layout with ray tracing
        - draw_lens_2d(): Draw lens layout in a 2D plot
        - draw_ray_2d(): Plot ray paths

    Barrier Overlay:
        - create_barrier(): Draw a lens barrel overlay on the 2D layout
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from ..light import Ray


class GeoLensVis:
    """Mixin providing 2D lens layout and ray visualization for `GeoLens`.

    Generates publication-quality cross-section plots showing lens surfaces
    and traced ray bundles in either the meridional or sagittal plane.

    This class is not instantiated directly; it is mixed into
    `GeoLens`.
    """

    # ====================================================================================
    # Ray sampling functions for 2D layout
    # ====================================================================================
    @torch.no_grad()
    def sample_parallel_2D(
        self,
        fov=0.0,
        num_rays=7,
        wvln=None,
        plane="meridional",
        entrance_pupil=True,
        depth=0.0,
    ):
        """Sample parallel rays (2D) in object space.

        Used for (1) drawing lens setup, (2) 2D geometric optics calculation, for example, refocusing to infinity

        Args:
            fov (float, optional): Incident angle [degree]. Defaults to 0.0.
            num_rays (int, optional): Number of rays. Defaults to 7.
            wvln (float or None, optional): Ray wavelength [µm]. When None,
                falls back to `self.primary_wvln`. Defaults to None.
            plane (str, optional): Sampling plane, "meridional" (y-z plane) or
                "sagittal" (x-z plane). Defaults to "meridional".
            entrance_pupil (bool, optional): If True, sample on the entrance pupil;
                otherwise sample on the first surface aperture. Defaults to True.
            depth (float, optional): Sampling depth [mm] to propagate rays to.
                Defaults to 0.0.

        Returns:
            rays (Ray): Sampled rays with origin/direction tensors of shape [num_rays, 3].
        """
        wvln = self.primary_wvln if wvln is None else wvln
        # Sample points on the pupil
        if entrance_pupil:
            pupilz, pupilr = self.get_entrance_pupil()
        else:
            pupilz, pupilr = self.surf_d(0).item(), self.surfaces[0].r

        # Sample ray origins, shape [num_rays, 3]
        if plane == "sagittal":
            ray_o = torch.stack(
                (
                    torch.linspace(-pupilr, pupilr, num_rays) * 0.99,
                    torch.full((num_rays,), 0),
                    torch.full((num_rays,), pupilz),
                ),
                axis=-1,
            )
        elif plane == "meridional":
            ray_o = torch.stack(
                (
                    torch.full((num_rays,), 0),
                    torch.linspace(-pupilr, pupilr, num_rays) * 0.99,
                    torch.full((num_rays,), pupilz),
                ),
                axis=-1,
            )
        else:
            raise ValueError(f"Invalid plane: {plane}")

        # Sample ray directions, shape [num_rays, 3]
        if plane == "sagittal":
            ray_d = torch.stack(
                (
                    torch.full((num_rays,), float(np.sin(np.deg2rad(fov)))),
                    torch.zeros((num_rays,)),
                    torch.full((num_rays,), float(np.cos(np.deg2rad(fov)))),
                ),
                axis=-1,
            )
        elif plane == "meridional":
            ray_d = torch.stack(
                (
                    torch.zeros((num_rays,)),
                    torch.full((num_rays,), float(np.sin(np.deg2rad(fov)))),
                    torch.full((num_rays,), float(np.cos(np.deg2rad(fov)))),
                ),
                axis=-1,
            )
        else:
            raise ValueError(f"Invalid plane: {plane}")

        # Form rays and propagate to the target depth
        rays = Ray(ray_o, ray_d, wvln, device=self.device)
        rays.prop_to(depth)
        return rays

    @torch.no_grad()
    def sample_point_source_2D(
        self,
        fov=0.0,
        depth=None,
        num_rays=7,
        wvln=None,
        entrance_pupil=True,
    ):
        """Sample point source rays (2D) in object space.

        Used for (1) drawing lens setup.

        Args:
            fov (float, optional): Incident angle [degree]. Defaults to 0.0.
            depth (float or None, optional): Object-plane depth [mm]. When None,
                falls back to `self.obj_depth`. Defaults to None.
            num_rays (int, optional): Number of rays. Defaults to 7.
            wvln (float or None, optional): Ray wavelength [µm]. When None,
                falls back to `self.primary_wvln`. Defaults to None.
            entrance_pupil (bool, optional): If True, aim rays at the entrance pupil;
                otherwise aim at the first surface aperture. Defaults to True.

        Returns:
            ray (Ray): Sampled rays with origin/direction tensors of shape [num_rays, 3].
        """
        wvln = self.primary_wvln if wvln is None else wvln
        depth = self.obj_depth if depth is None else depth
        # Sample point on the object plane
        ray_o = torch.tensor([depth * float(np.tan(np.deg2rad(fov))), 0.0, depth])
        ray_o = ray_o.unsqueeze(0).repeat(num_rays, 1)

        # Sample points (second point) on the pupil
        if entrance_pupil:
            pupilz, pupilr = self.calc_entrance_pupil_rayaiming()
        else:
            pupilz, pupilr = self.surf_d(0).item(), self.surfaces[0].r

        x2 = torch.linspace(-pupilr, pupilr, num_rays) * 0.99
        y2 = torch.zeros_like(x2)
        z2 = torch.full_like(x2, pupilz)
        ray_o2 = torch.stack((x2, y2, z2), axis=1)

        # Form the rays
        ray_d = ray_o2 - ray_o
        ray = Ray(ray_o, ray_d, wvln, device=self.device)

        # Propagate rays to the sampling depth
        ray.prop_to(depth)
        return ray

    # ====================================================================================
    # Lens 2D layout
    # ====================================================================================
    def draw_layout(
        self,
        filename,
        depth=float("inf"),
        zmx_format=True,
        multi_plot=False,
        lens_title=None,
        show=False,
        return_fig=False,
    ):
        """Plot 2D lens layout with ray tracing.

        The title is auto-generated when ``lens_title`` is None: it includes
        focal length, F-number, FoV, IMGH, RGB wavelengths, and a second line
        with per-FoV RMS spot radii from ``analysis_spot()``.

        As in Zemax's default layout, ray colours mark fields, not wavelengths:
        red is on-axis, green mid-field, and blue the edge (0.99 of the
        half-diagonal FoV), with a legend giving each field's half-angle. Each
        field is traced at every wavelength in ``wvln_rgb``.

        Args:
            filename (str): Output filename.
            depth (float, optional): Object distance for ray tracing [mm]. Use ``float('inf')``
                for collimated input. Defaults to ``float('inf')``.
            zmx_format (bool, optional): If True, draw surfaces in Zemax style. Defaults to True.
            multi_plot (bool, optional): If True, create one sub-plot per wavelength,
                titled with that wavelength. Defaults to False.
            lens_title (str or None, optional): Title string. If None, auto-generated. Defaults to None.
            show (bool, optional): If True, display the figure interactively instead of
                saving. Defaults to False.
            return_fig (bool, optional): If True, return the axes and figure without
                saving or closing them (for overlay drawing by callers such as
                `create_barrier`). Defaults to False.

        Returns:
            result (tuple or None): When `return_fig` is True, returns (ax, fig)
                matplotlib axes and figure objects; otherwise returns None.
        """
        num_rays = 11
        num_views = 3

        # Lens title
        if lens_title is None:
            eff_foclen = round(self.foclen, 2)
            fov_deg = round(2 * self.rfov * 180 / torch.pi, 1)
            imgh = round(self.r_sensor, 1)
            wvl_nm = [int(round(w * 1000)) for w in self.wvln_rgb]  # µm → nm

            if self.aper_idx is not None:
                _, pupil_r = self.calc_entrance_pupil_rayaiming()
                fnum = round(eff_foclen / pupil_r / 2, 2)
                line1 = (
                    f"FocLen{eff_foclen}mm - F/{fnum} - FoV{fov_deg} - "
                    f"IMGH{imgh}mm - RGB({wvl_nm[0]}/{wvl_nm[1]}/{wvl_nm[2]}nm)"
                )
            else:
                line1 = (
                    f"FocLen{eff_foclen}mm - FoV{fov_deg} - "
                    f"IMGH{imgh}mm - RGB({wvl_nm[0]}/{wvl_nm[1]}/{wvl_nm[2]}nm)"
                )

            spot = self.analysis_spot(num_field=3)
            rms0 = spot["fov0.0"]["rms"]
            rms5 = spot["fov0.5"]["rms"]
            rms10 = spot["fov1.0"]["rms"]
            line2 = f"RMS spot: 0.0FoV={rms0:.2f}\u03bcm  0.5FoV={rms5:.2f}\u03bcm  1.0FoV={rms10:.2f}\u03bcm"
            lens_title = f"{line1}\n{line2}"

        # Draw lens layout. As in Zemax's default layout, colours mark fields
        # (on-axis, mid, edge) and every field is traced at each RGB wavelength.
        colors_list = ["#CC0000", "#006600", "#0066CC"]
        rfov_deg = float(np.rad2deg(self.rfov))
        fov_ls = np.linspace(0, rfov_deg * 0.99, num=num_views)
        field_legend = [
            Line2D([], [], color=color, linewidth=0.8, label=f"{fov:.1f}°")
            for color, fov in zip(colors_list, fov_ls)
        ]

        if not multi_plot:
            ax, fig = self.draw_lens_2d(zmx_format=zmx_format)
            fig.suptitle(lens_title, fontsize=10, fontfamily="Nimbus Sans")
            panels = [(ax, self.wvln_rgb)]
        else:
            fig, axs = plt.subplots(1, 3, figsize=(15, 5))
            fig.suptitle(lens_title, fontsize=10, fontfamily="Nimbus Sans")
            panels = [(ax, [wvln]) for ax, wvln in zip(axs, self.wvln_rgb)]

        for ax, wvlns in panels:
            if multi_plot:
                ax, fig = self.draw_lens_2d(ax=ax, fig=fig, zmx_format=zmx_format)
                ax.set_title(f"{wvlns[0] * 1000:.0f} nm", fontsize=9)
            for color, fov in zip(colors_list, fov_ls):
                for wvln in wvlns:
                    # Sample rays, shape (num_rays, 3)
                    if depth == float("inf"):
                        ray = self.sample_parallel_2D(
                            fov=fov,
                            wvln=wvln,
                            num_rays=num_rays,
                            depth=-1.0,
                            plane="sagittal",
                        )
                    else:
                        ray = self.sample_point_source_2D(
                            fov=fov,
                            depth=depth,
                            num_rays=num_rays,
                            wvln=wvln,
                        )
                        ray.prop_to(-1.0)

                    # Trace rays to sensor and plot ray paths
                    _, ray_o_record = self.trace2sensor(ray=ray, record=True)
                    ax, fig = self.draw_ray_2d(
                        ray_o_record, ax=ax, fig=fig, color=color
                    )
            ax.legend(
                handles=field_legend,
                title="Field",
                loc="best",
                fontsize=7,
                title_fontsize=7,
                frameon=False,
            )
            ax.axis("off")

        # Let an internal caller (e.g. create_barrier) keep drawing on the same
        # axes instead of saving and closing the figure here.
        if return_fig:
            return ax, fig

        if show:
            fig.show()
        else:
            fig.savefig(filename, format="png", dpi=300)
            # Close the specific figure to avoid leaking it.
            plt.close(fig)

    def draw_lens_2d(
        self,
        ax=None,
        fig=None,
        color="k",
        linestyle="-",
        zmx_format=False,
        fix_bound=False,
    ):
        """Draw lens cross-section layout in a 2D plot.

        Renders each surface profile, connects lens elements with edge lines,
        and draws the sensor plane.

        Args:
            ax (matplotlib.axes.Axes, optional): Existing axes to draw on. If None,
                creates a new figure. Defaults to None.
            fig (matplotlib.figure.Figure, optional): Existing figure. Defaults to None.
            color (str, optional): Line colour for lens outlines. Defaults to 'k'.
            linestyle (str, optional): Line style. Defaults to '-'.
            zmx_format (bool, optional): If True, draw stepped edge connections
                matching Zemax layout style. Defaults to False.
            fix_bound (bool, optional): If True, use fixed axis limits [-1,7]x[-4,4].
                Defaults to False.

        Returns:
            ax (matplotlib.axes.Axes): The axes with the lens layout drawn.
            fig (matplotlib.figure.Figure): The figure.
        """
        # If no ax is given, generate a new one.
        if ax is None and fig is None:
            # fig, ax = plt.subplots(figsize=(6, 6))
            fig, ax = plt.subplots()

        # Draw lens surfaces
        for i, s in enumerate(self.surfaces):
            s.draw_widget(ax, d=self.surf_d(i).item())

        # Connect two surfaces. The last surface's mat2 is the medium before
        # the sensor (non-air for immersion), with no next surface to join.
        for i in range(len(self.surfaces) - 1):
            if self.surfaces[i].mat2.n > 1.1:
                s_prev = self.surfaces[i]
                s = self.surfaces[i + 1]

                r_prev = float(s_prev.draw_r())
                r = float(s.draw_r())
                sag_prev = s_prev.surface_with_offset(
                    r_prev, 0.0, valid_check=False, d=self.surf_d(i)
                ).item()
                sag = s.surface_with_offset(
                    r, 0.0, valid_check=False, d=self.surf_d(i + 1)
                ).item()

                if r_prev >= r:
                    # Front surface wider: go axially forward at r_prev, then step radially inward
                    z = np.array([sag_prev, sag, sag])
                    x = np.array([r_prev, r_prev, r])
                else:
                    # Rear surface wider: step radially outward at z_prev, then go axially forward
                    z = np.array([sag_prev, sag_prev, sag])
                    x = np.array([r_prev, r, r])

                if not zmx_format:
                    # In non-zmx mode use a direct diagonal between the two outer edges
                    z = np.array([z[0], z[-1]])
                    x = np.array([x[0], x[-1]])

                ax.plot(z, -x, color, linewidth=0.75)
                ax.plot(z, x, color, linewidth=0.75)
                s_prev = s

        # Draw sensor
        ax.plot(
            [self.d_sensor.item(), self.d_sensor.item()],
            [-self.r_sensor, self.r_sensor],
            color,
        )

        # Set figure size
        if fix_bound:
            ax.set_aspect("equal")
            ax.set_xlim(-1, 7)
            ax.set_ylim(-4, 4)
        else:
            ax.set_aspect("equal", adjustable="datalim", anchor="C")
            ax.minorticks_on()
            ax.set_xlim(-0.5, 7.5)
            ax.set_ylim(-4, 4)
            ax.autoscale()

        return ax, fig

    def draw_ray_2d(self, ray_o_record, ax, fig, color="b"):
        """Plot ray paths onto an existing 2D layout.

        Each recorded ray origin is a [num_rays, 3] (or [num_view, num_rays, 3])
        tensor; stacking them yields [num_view, num_rays, num_path, 3] where the
        last axis holds (x, y, z) in [mm]. The z (axial) and x (radial) components
        are drawn as polylines.

        Args:
            ray_o_record (list): List of ray-origin tensors, one per traced surface,
                each of shape [num_rays, 3] or [num_view, num_rays, 3].
            ax (matplotlib.axes.Axes): Matplotlib axes to draw on.
            fig (matplotlib.figure.Figure): Matplotlib figure.
            color (str, optional): Line colour for the ray paths. Defaults to 'b'.

        Returns:
            ax (matplotlib.axes.Axes): The axes with ray paths drawn.
            fig (matplotlib.figure.Figure): The figure.
        """
        # shape (num_view, num_rays, num_path, 2)
        ray_o_record = torch.stack(ray_o_record, dim=-2).cpu().numpy()
        if ray_o_record.ndim == 3:
            ray_o_record = ray_o_record[None, ...]

        for idx_view in range(ray_o_record.shape[0]):
            for idx_ray in range(ray_o_record.shape[1]):
                ax.plot(
                    ray_o_record[idx_view, idx_ray, :, 2],
                    ray_o_record[idx_view, idx_ray, :, 0],
                    color,
                    linewidth=0.8,
                )

                # ax.scatter(
                #     ray_o_record[idx_view, idx_ray, :, 2],
                #     ray_o_record[idx_view, idx_ray, :, 0],
                #     "b",
                #     marker="x",
                # )

        return ax, fig

    # ====================================================================================
    # Lens 3D barrier generation
    # ====================================================================================
    def create_barrier(
        self, filename, barrier_thickness=1.0, ring_height=0.5, ring_size=1.0
    ):
        """Draw a lens barrel (barrier) overlay on the 2D lens layout and save it.

        Computes barrier segments spanning each air gap (extending to the midpoint
        of the following air space, or to the sensor for the last segment), overlays
        them in green on the layout from `draw_layout`, and saves the figure as a PNG.

        Args:
            filename (str): Path to save the output PNG figure.
            barrier_thickness (float, optional): Barrier thickness [mm]. Defaults to 1.0.
            ring_height (float, optional): Annular ring height [mm]. Currently unused
                (ring drawing is not implemented). Defaults to 0.5.
            ring_size (float, optional): Annular ring size [mm]. Currently unused
                (ring drawing is not implemented). Defaults to 1.0.
        """
        barriers = []
        rings = []

        # Create barriers
        barrier_z = 0.0
        barrier_r = 0.0
        barrier_length = 0.0
        for i in range(len(self.surfaces)):
            barrier_r = max(self.surfaces[i].r, barrier_r)

            if self.surfaces[i].mat2.get_name() != "air":
                # Update the barrier radius
                # barrier_r = max(geolens.surfaces[i].r, barrier_r)
                pass
            else:
                # Extend the barrier till middle of the air space to the next surface
                max_curr_surf_d = self.surf_d(i).item() + max(
                    self.surfaces[i].surface_sag(0.0, self.surfaces[i].r), 0.0
                )
                if i < len(self.surfaces) - 1:
                    min_next_surf_d = self.surf_d(i + 1).item() + min(
                        self.surfaces[i + 1].surface_sag(0.0, self.surfaces[i + 1].r),
                        0.0,
                    )
                    extra_space = (min_next_surf_d - max_curr_surf_d) / 2
                else:
                    min_next_surf_d = self.d_sensor.item()
                    extra_space = min_next_surf_d - max_curr_surf_d

                barrier_length = max_curr_surf_d + extra_space - barrier_z

                # Create a barrier
                barrier = {
                    "pos_z": barrier_z,
                    "pos_r": barrier_r,
                    "length": barrier_length,
                    "thickness": barrier_thickness,
                }
                barriers.append(barrier)

                # Reset the barrier parameters
                barrier_z = barrier_length + barrier_z
                barrier_r = 0.0
                barrier_length = 0.0

        # # Create rings
        # for i in range(len(self.surfaces)):
        #     if self.surfaces[i].mat2.get_name() != "air":
        #         ring = {
        #             "pos_z": self.surf_d(i).item(),

        # Plot lens layout (keep the figure open so we can overlay the barrier)
        ax, fig = self.draw_layout(filename, return_fig=True)

        # Plot barrier
        barrier_z_ls = []
        barrier_r_ls = []
        for b in barriers:
            barrier_z_ls.append(b["pos_z"])
            barrier_z_ls.append(b["pos_z"] + b["length"])
            barrier_r_ls.append(b["pos_r"])
            barrier_r_ls.append(b["pos_r"])
        ax.plot(barrier_z_ls, barrier_r_ls, "green", linewidth=1.0)
        ax.plot(barrier_z_ls, [-i for i in barrier_r_ls], "green", linewidth=1.0)

        # Plot rings

        fig.savefig(filename, format="png", dpi=300)
        plt.close()

        pass
