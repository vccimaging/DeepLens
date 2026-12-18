# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Ray-wave model for hybrid refractive-diffractive lens. A hybrid lens consists of a GeoLens and a DOE in the back. A differentiable ray-wave model is used for optical simulation: first calculating the complex wavefield at the DOE plane by coherent ray tracing, then propagating the wavefield to the sensor plane by angular spectrum method. This hybrid lens model can simulate: (1) GeoLens aberration, and (2) DOE phase modulation.

Technical Paper:
    Xinge Yang, Matheus Souza, Kunyi Wang, Praneeth Chakravarthula, Qiang Fu, Wolfgang Heidrich, "End-to-End Hybrid Refractive-Diffractive Lens Design with Differentiable Ray-Wave Model," Siggraph Asia 2024.
"""

import json

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    DEFAULT_WAVE,
    DEPTH,
    EPSILON,
    PSF_KS,
    SPP_COHERENT,
    WAVE_RGB,
)
from .diffractive_surface import (
    Binary2,
    Fresnel,
    Grating,
    Pixel2D,
    Zernike,
)
from .geolens import GeoLens
from .geometric_surface import Plane
from .imgsim import forward_integral
from .lens import Lens
from .light import AngularSpectrumMethod
from .phase_surface import Phase
from .utils import diff_float


class HybridLens(Lens):
    """Hybrid refractive-diffractive lens using a differentiable ray-wave model.

    Combines a `GeoLens` (refractive module) with a diffractive optical element
    (DOE) placed behind it. The pipeline is: (1) coherent ray tracing through the
    embedded `GeoLens` to obtain a complex wavefront at the DOE plane (including
    all geometric aberrations); (2) DOE phase modulation applied to the
    wavefront; (3) Angular Spectrum Method (ASM) propagation from the DOE to the
    sensor plane to produce the final intensity PSF.

    This enables end-to-end gradient flow from image-quality metrics back to both
    refractive surface parameters and the DOE phase profile. Operates in
    `torch.float64` by default for numerical stability of the wave-propagation
    step.

    Attributes:
        geolens (GeoLens): Embedded refractive module. The DOE plane is appended
            to its surface list as a `Plane` placeholder.
        doe (Binary2 or Pixel2D or Fresnel or Zernike or Grating): Diffractive
            optical element behind the refractive group.
        foclen (float): Focal length [mm], copied from the embedded `GeoLens`.

    Reference:
        Xinge Yang et al., "End-to-End Hybrid Refractive-Diffractive Lens
        Design with Differentiable Ray-Wave Model," SIGGRAPH Asia 2024.
    """

    def __init__(
        self,
        filename=None,
        device=None,
        dtype=torch.float64,
        primary_wvln=DEFAULT_WAVE,
        wvln_rgb=WAVE_RGB,
        obj_depth=DEPTH,
    ):
        """Initialize a hybrid refractive-diffractive lens.

        Args:
            filename (str, optional): Path to the lens configuration JSON file. Defaults to None.
            device (str, optional): Computation device ('cpu' or 'cuda'). Defaults to None.
            dtype (torch.dtype, optional): Data type for computations. Defaults to `torch.float64`.
            primary_wvln (float, optional): Primary design wavelength [µm].
                Used as fallback when a method is called without an explicit
                `wvln`. Defaults to `DEFAULT_WAVE`.
            wvln_rgb (list of float, optional): Three wavelengths [µm] used
                for RGB computations, ordered [R, G, B]. Defaults to `WAVE_RGB`.
            obj_depth (float, optional): Default object depth [mm], used
                when a method is called without an explicit `depth`. Defaults
                to `DEPTH`.
        """
        super().__init__(
            device=device,
            dtype=dtype,
            primary_wvln=primary_wvln,
            wvln_rgb=wvln_rgb,
            obj_depth=obj_depth,
        )

        # Load lens file
        if filename is not None:
            self.read_lens_json(filename)
        else:
            self.geolens = None
            self.doe = None
            # Set default sensor size and resolution if no file provided
            self.sensor_size = (8.0, 8.0)
            self.sensor_res = (2000, 2000)
            print(
                f"No lens file provided. Using default sensor_size: {self.sensor_size} mm, "
                f"sensor_res: {self.sensor_res} pixels. Use set_sensor() to change."
            )

        self.double()

    def read_lens_json(self, filename):
        """Read the lens configuration from a JSON file.

        Loads a `GeoLens` and associated DOE from the specified file. A `Plane`
        surface is appended to the GeoLens surface list as a placeholder for the
        DOE plane, matching the DOE aperture (square vs circular). Also sets
        `self.foclen` and the sensor size/resolution from the loaded GeoLens.

        Supported DOE types: binary2, pixel2d, fresnel, zernike, grating.

        Args:
            filename (str): Path to the JSON configuration file. Must contain a
                "DOE" key with a "type" field.

        Raises:
            ValueError: If the DOE type in the file is not supported.
        """
        # Load geolens
        geolens = GeoLens(filename=filename, device=self.device)

        # Load DOE (diffractive surface)
        with open(filename, "r") as f:
            data = json.load(f)

            doe_dict = dict(data["DOE"])
            sensor_d = geolens.d_sensor.detach().clone()
            if "d_next" in doe_dict:
                doe_gap = torch.as_tensor(doe_dict["d_next"], device=self.device)
                doe_vertex_d = sensor_d - doe_gap
            elif "d" in doe_dict:
                # Backward compatibility for legacy hybrid files whose DOE
                # stored an absolute plane position.
                doe_vertex_d = torch.as_tensor(doe_dict["d"], device=self.device)
                doe_gap = sensor_d - doe_vertex_d
                doe_dict["d_next"] = float(doe_gap)
            else:
                raise ValueError("Hybrid DOE must define d_next.")

            doe_param_model = doe_dict["type"].lower()
            if doe_param_model == "binary2":
                doe = Binary2.init_from_dict(doe_dict)
            elif doe_param_model == "pixel2d":
                doe = Pixel2D.init_from_dict(doe_dict)
            elif doe_param_model == "fresnel":
                doe = Fresnel.init_from_dict(doe_dict)
            elif doe_param_model == "zernike":
                doe = Zernike.init_from_dict(doe_dict)
            elif doe_param_model == "grating":
                doe = Grating.init_from_dict(doe_dict)
            else:
                raise ValueError(f"Unsupported DOE parameter model: {doe_param_model}")
            self.doe = doe

        # Add a Plane/Phase surface to GeoLens (DOE placeholder).
        # Match the DOE's actual aperture (square vs circular) so that rays
        # outside the DOE region are correctly culled at the placeholder.
        # Split the existing last-surface-to-sensor gap at the DOE plane. Both
        # the geometric placeholder and wave-optics DOE use d_next.
        last_vertex_d = geolens.surf_d(-1).detach().clone()
        geolens.surfaces[-1].d_next = doe_vertex_d - last_vertex_d
        geolens.surfaces.append(
            Plane(
                d_next=doe.d_next,
                r=doe.r,
                mat2="air",
                is_square=doe.is_square,
            )
        )
        self.geolens = geolens
        self.foclen = geolens.foclen

        # Update hybrid lens sensor resolution and pixel size
        self.set_sensor(sensor_size=geolens.sensor_size, sensor_res=geolens.sensor_res)
        self.to(self.device)

    def write_lens_json(self, lens_path):
        """Write the lens configuration to a JSON file.

        Serialises the `GeoLens` surfaces (excluding the DOE placeholder) and the
        DOE configuration into a single JSON file that can be reloaded with
        `read_lens_json`.

        Args:
            lens_path (str): Output file path.
        """
        geolens = self.geolens
        data = {}
        data["info"] = geolens.lens_info if hasattr(geolens, "lens_info") else "None"
        data["foclen"] = round(geolens.foclen, 4)
        data["fnum"] = round(geolens.fnum, 4)
        data["r_sensor"] = round(geolens.r_sensor, 4)
        data["d_sensor"] = round(geolens.d_sensor.item(), 4)
        data["sensor_size"] = [round(i, 4) for i in geolens.sensor_size]
        data["sensor_res"] = geolens.sensor_res

        # Geolens
        data["surfaces"] = []
        for i, s in enumerate(geolens.surfaces[:-1]):
            surf_dict = s.surf_dict()

            # Exclude the DOE placeholder. Its sensor gap is folded back into
            # the final serialized refractive surface for reload compatibility.
            d_next = s.d_next
            if i == len(geolens.surfaces) - 2:
                d_next = d_next + geolens.surfaces[-1].d_next
            surf_dict["d_next"] = round(float(d_next), 3)

            data["surfaces"].append(surf_dict)

        # DOE
        data["DOE"] = self.doe.surf_dict()

        with open(lens_path, "w") as f:
            json.dump(data, f, indent=4)

    # =====================================================================
    # Utils
    # =====================================================================
    def analysis(self, save_name="./test.png"):
        """Run a quick visual analysis of the hybrid lens.

        Generates two figures: the 2D lens layout (saved to `save_name`) and the
        DOE phase map (saved to `<save_name>_doe.png`).

        Args:
            save_name (str, optional): Base file path for the layout image. The
                DOE phase-map image path is formed by appending `_doe.png`.
                Defaults to "./test.png".
        """
        self.draw_layout(save_name=save_name)
        self.doe.draw_phase_map(save_name=f"{save_name}_doe.png")

    def double(self):
        """Convert the GeoLens and DOE to `float64` precision.

        Double precision is required for numerically stable phase accumulation
        during coherent ray tracing and ASM propagation. Called automatically by
        `__init__`.
        """
        self.dtype = torch.float64
        self.geolens.astype(torch.float64)
        self.doe.astype(torch.float64)

    def refocus(self, foc_dist):
        """Refocus the hybrid lens to a given object distance.

        Delegates to `GeoLens.refocus`, which adjusts the sensor distance; the
        DOE remains fixed relative to the refractive group (it is physically
        cemented to the lens barrel).

        Args:
            foc_dist (float): Target focus distance in [mm] (negative,
                towards the object).
        """
        self.geolens.refocus(foc_dist)

    def calc_scale(self, depth):
        """Calculate the object-to-image magnification scale factor.

        Delegates to the embedded `GeoLens`.

        Args:
            depth (float): Object distance in [mm] (negative, towards the
                object).

        Returns:
            scale (float): Magnification factor (object height / image height),
                computed as $-\\text{depth} / \\text{foclen}$.
        """
        return self.geolens.calc_scale(depth)

    # =====================================================================
    # PSF-related functions
    # =====================================================================
    def doe_field(self, point, wvln=None, spp=SPP_COHERENT, upsample_factor=None):
        """Compute the complex wave field at the DOE plane via coherent ray tracing.

        Similar to `GeoLens.pupil_field`, but evaluates the field at the last
        surface (DOE plane) instead of the exit pupil. The returned wavefront
        encodes amplitude, phase, and all diffraction-order information needed
        for subsequent DOE modulation and ASM propagation.

        Args:
            point (torch.Tensor): Point source position, shape [3] or [1, 3] as
                [x, y, z]. x/y are in normalised sensor coordinates [-1, 1]; z is
                depth in [mm].
            wvln (float, optional): Wavelength [µm]. When None (default), falls
                back to `self.primary_wvln`.
            spp (int, optional): Number of rays to sample. Must be at least
                1,000,000 for accurate coherent simulation. Defaults to
                `SPP_COHERENT`.
            upsample_factor (int or None, optional): Field upsampling factor to
                meet the Nyquist sampling constraint. The field is sampled on a
                `doe.res * upsample_factor` grid with a `doe.ps / upsample_factor`
                pitch (same physical aperture, finer sampling). When None
                (default), a factor is chosen so the field resolution is close to
                4000 x 4000.

        Returns:
            wavefront (torch.Tensor): Complex wavefront at the DOE plane, shape
                [H, W] where H = W = `doe.res[0] * upsample_factor`.
            psf_center (list of float): Estimated PSF centre on the sensor in
                normalised coordinates [x, y].

        Raises:
            AssertionError: If `spp` is less than 1,000,000 or the default dtype
                is not `float64`.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        assert spp >= 1_000_000, (
            "Coherent ray tracing spp is too small, "
            "which may lead to inaccurate simulation."
        )
        if self.dtype != torch.float64 or self.geolens.dtype != torch.float64:
            raise ValueError(
                "Coherent phase tracing requires float64 lens state; call double()."
            )

        geolens, doe = self.geolens, self.doe

        # Field-plane upsampling to satisfy the ASM Nyquist constraint
        if upsample_factor is None:
            upsample_factor = max(1, round(4000 / doe.res[0]))

        if point.dim() == 1:
            point = point.unsqueeze(0)
        point = point.to(self.device)

        # Calculate ray origin in the object space
        scale = geolens.calc_scale(point[:, 2].item())
        point_obj = point.clone()
        # sensor_size is (W, H): x scales with width [0], y with height [1].
        # (Matches the chief-ray center below and base Lens / DiffractiveLens.)
        point_obj[:, 0] = point[:, 0] * scale * geolens.sensor_size[0] / 2
        point_obj[:, 1] = point[:, 1] * scale * geolens.sensor_size[1] / 2

        # Determine ray center via chief ray
        pointc_chief_ray = geolens.psf_center(point_obj, method="chief_ray")[
            0
        ]  # shape [2]

        # Ray tracing to the DOE plane
        ray = geolens.sample_from_points(points=point_obj, num_rays=spp, wvln=wvln)
        ray.is_coherent = True
        ray, _ = geolens.trace(ray)
        ray = ray.prop_to(geolens.surf_d(-1))

        # Calculate full-resolution complex field for exit-pupil diffraction
        wavefront = forward_integral(
            ray.flip_xy(),
            ps=doe.ps / upsample_factor,
            ks=doe.res[0] * upsample_factor,
            pointc=torch.zeros_like(point[:, :2]),
        ).squeeze(0)  # shape [H, W]

        # Compute PSF center based on chief ray
        psf_center = [
            pointc_chief_ray[0] / geolens.sensor_size[0] * 2,
            pointc_chief_ray[1] / geolens.sensor_size[1] * 2,
        ]

        return wavefront, psf_center

    def psf(self, points=None, wvln=None, ks=PSF_KS, **kwargs):
        """Compute a single-point monochromatic PSF using the ray-wave model.

        The returned PSF includes all diffraction orders with physically correct
        diffraction efficiencies. The pipeline is: (1) coherent ray tracing
        through the `GeoLens` to obtain the complex wavefront at the DOE plane;
        (2) DOE phase modulation applied to the wavefront; (3) ASM propagation to
        the sensor, intensity calculation, cropping, and normalisation.

        Args:
            points (list or torch.Tensor, optional): [x, y, z] point source
                coordinates. x, y are in normalised sensor coordinates [-1, 1];
                z is depth in [mm]. When None (default), uses
                [0.0, 0.0, -10000.0].
            wvln (float, optional): Wavelength [µm]. When None (default), falls
                back to `self.primary_wvln`.
            ks (int or None, optional): Output PSF patch size. When None, the
                centre half of the field is returned instead. Defaults to
                `PSF_KS`.
            **kwargs: Model-specific options. `spp` (int): number of coherent
                rays to sample, defaults to `SPP_COHERENT`. `upsample_factor`
                (int): field upsampling factor to meet the Nyquist sampling
                constraint; when None (default), a factor is chosen so the field
                resolution is close to 4000 x 4000.

        Returns:
            psf (torch.Tensor): Normalised PSF patch (sums to 1), shape [ks, ks]
                (or roughly half the field per side when `ks` is None). Returned
                in `float32` precision.

        Raises:
            ValueError: If the default dtype is not `float64` (call `double`
                first).
        """
        if points is None:
            points = [0.0, 0.0, -10000.0]
        spp = kwargs.get("spp", SPP_COHERENT)
        upsample_factor = kwargs.get("upsample_factor", None)
        wvln = self.primary_wvln if wvln is None else wvln
        # Check double precision
        if self.dtype != torch.float64 or self.geolens.dtype != torch.float64:
            raise ValueError(
                "Please call HybridLens.double() for accurate phase tracing."
            )

        # Check lens last surface
        assert isinstance(self.geolens.surfaces[-1], Phase) or isinstance(
            self.geolens.surfaces[-1], Plane
        ), "The last lens surface should be a DOE."
        geolens, doe = self.geolens, self.doe

        # Compute pupil field by coherent ray tracing
        if isinstance(points, list):
            point0 = torch.as_tensor(points, device=self.device, dtype=self.dtype)
        elif isinstance(points, torch.Tensor):
            point0 = points.to(device=self.device, dtype=self.dtype)
        else:
            raise ValueError("point should be a list or a torch.Tensor.")

        # Field-plane upsampling to satisfy the ASM Nyquist constraint
        if upsample_factor is None:
            upsample_factor = max(1, round(4000 / doe.res[0]))

        wavefront, psfc = self.doe_field(
            point=point0, wvln=wvln, spp=spp, upsample_factor=upsample_factor
        )
        wavefront = wavefront.squeeze(0)  # shape of [H, W]

        # DOE phase modulation. We have to flip the phase map because the
        # wavefront has been flipped. The phase map is upsampled (nearest, so
        # each flat DOE pixel is preserved) to the field resolution.
        phase_map = torch.flip(doe.get_phase_map(wvln), [-1, -2])
        if phase_map.shape != wavefront.shape:
            phase_map = F.interpolate(
                phase_map[None, None], size=wavefront.shape, mode="nearest"
            )[0, 0]
        wavefront = wavefront * torch.exp(1j * phase_map)

        # Propagate wave field to sensor plane
        h, w = wavefront.shape
        wavefront = F.pad(
            wavefront.unsqueeze(0).unsqueeze(0),
            [h // 2, h // 2, w // 2, w // 2],
            mode="constant",
            value=0,
        )
        sensor_field = AngularSpectrumMethod(
            wavefront,
            z=doe.d_next,
            wvln=wvln,
            ps=doe.ps / upsample_factor,
            padding=False,
        )

        # Compute PSF (intensity distribution)
        psf_inten = sensor_field.abs() ** 2
        psf_inten = (
            F.interpolate(
                psf_inten,
                scale_factor=geolens.sensor_res[0] / h,
                mode="bilinear",
                align_corners=False,
            )
            .squeeze(0)
            .squeeze(0)
        )

        # Calculate PSF center index and crop valid PSF region (Consider both interplation and padding)
        if ks is not None:
            h, w = psf_inten.shape[-2:]
            psfc_idx_i = ((2 - psfc[1]) * h / 4).round().long()
            psfc_idx_j = ((2 + psfc[0]) * w / 4).round().long()

            # Pad to avoid invalid edge region
            psf_inten_pad = F.pad(
                psf_inten,
                [ks // 2, ks // 2, ks // 2, ks // 2],
                mode="constant",
                value=0,
            )
            psf = psf_inten_pad[
                psfc_idx_i : psfc_idx_i + ks, psfc_idx_j : psfc_idx_j + ks
            ]
        else:
            h, w = psf_inten.shape[-2:]
            psf = psf_inten[
                int(h / 2 - h / 4) : int(h / 2 + h / 4),
                int(w / 2 - w / 4) : int(w / 2 + w / 4),
            ]

        # Normalize and convert to float precision.
        psf = psf / (psf.sum() + EPSILON)  # shape of [ks, ks] or [h, w]
        return diff_float(psf)

    # =====================================================================
    # Visualization
    # =====================================================================
    @torch.no_grad()
    def draw_layout(
        self,
        save_name="./DOELens.png",
        depth=-10000.0,
        ax=None,
        fig=None,
        dpi=600,
    ):
        """Draw the hybrid-lens layout with ray paths and wave-propagation arcs.

        Renders the refractive elements via `GeoLens.draw_lens_2d`, traces rays
        at three field angles (on-axis, 0.707x, 0.99x full field), and overlays
        concentric arcs between the DOE and sensor to illustrate the
        wave-propagation region. Colours mark fields (red on-axis, green mid,
        blue edge); each field is traced at every wavelength in `wvln_rgb`, and
        its arcs follow the primary-wavelength rays.

        Args:
            save_name (str, optional): File path to save the figure (used only
                when `ax` is None). Defaults to "./DOELens.png".
            depth (float, optional): Object depth [mm] for the traced rays.
                Defaults to -10000.0.
            ax (matplotlib.axes.Axes, optional): Pre-existing axes to draw into.
                If None, a new figure is created and saved.
            fig (matplotlib.figure.Figure, optional): Pre-existing figure.
                Required when `ax` is provided.
            dpi (int, optional): Resolution used when saving a new figure.
                Defaults to 600.

        Returns:
            ax (matplotlib.axes.Axes): The axes, returned only when `ax` was
                provided. When `ax` is None the figure is saved to `save_name`
                and nothing is returned.
            fig (matplotlib.figure.Figure): The figure, returned only when `ax`
                was provided.
        """
        geolens = self.geolens

        # Draw lens layout
        if ax is None:
            ax, fig = geolens.draw_lens_2d()
            save_fig = True
        else:
            save_fig = False

        # Draw DOE as orange Fresnel-style widget
        self.doe.draw_widget(ax, color="orange")

        # Draw light path
        color_list = ["#CC0000", "#006600", "#0066CC"]
        views = [
            0.0,
            float(np.rad2deg(geolens.rfov) * 0.707),
            float(np.rad2deg(geolens.rfov) * 0.99),
        ]
        arc_radi_list = [0.1, 0.4, 0.7, 1.0, 1.4, 1.8]
        num_rays = 11
        arc_half_angle = 20
        for i, view in enumerate(views):
            # Draw ray tracing: colours mark fields, as in GeoLens.draw_layout, and
            # each field is traced at every RGB wavelength.
            for wvln in self.wvln_rgb:
                ray = geolens.sample_point_source_2D(
                    depth=depth,
                    fov=view,
                    num_rays=num_rays,
                    entrance_pupil=True,
                    wvln=wvln,
                )
                ray.prop_to(-1.0)
                _, ray_o_record = geolens.trace(ray=ray, record=True)
                ax, fig = geolens.draw_ray_2d(
                    ray_o_record, ax=ax, fig=fig, color=color_list[i]
                )

            # Draw wave propagation, centred on the primary-wavelength rays
            ray = geolens.sample_point_source_2D(
                depth=depth,
                fov=view,
                num_rays=num_rays,
                entrance_pupil=True,
                wvln=self.primary_wvln,
            )
            ray.prop_to(-1.0)
            ray, _ = geolens.trace(ray=ray)
            # Calculate ray center for wave propagation visualization
            ray_center_doe = (
                ((ray.o * ray.is_valid.unsqueeze(-1)).sum(dim=0) / ray.is_valid.sum())
                .cpu()
                .numpy()
            )  # shape [3]
            ray.prop_to(geolens.d_sensor)  # shape [num_rays, 3]
            ray_center_sensor = (
                ((ray.o * ray.is_valid.unsqueeze(-1)).sum(dim=0) / ray.is_valid.sum())
                .cpu()
                .numpy()
            )  # shape [3]

            arc_radi = ray_center_sensor[2] - ray_center_doe[2]
            chief_theta = np.rad2deg(
                np.arctan2(
                    ray_center_sensor[0] - ray_center_doe[0],
                    ray_center_sensor[2] - ray_center_doe[2],
                )
            )
            theta1 = chief_theta - arc_half_angle
            theta2 = chief_theta + arc_half_angle

            for j in arc_radi_list:
                arc_radi_j = arc_radi * j
                arc = patches.Arc(
                    (ray_center_sensor[2], ray_center_sensor[0]),
                    arc_radi_j,
                    arc_radi_j,
                    angle=180.0,
                    theta1=theta1,
                    theta2=theta2,
                    color=color_list[i],
                )
                ax.add_patch(arc)

        if save_fig:
            # Save figure
            ax.axis("off")
            ax.set_title("DOE Lens")
            fig.savefig(save_name, bbox_inches="tight", dpi=dpi)
            plt.close()
        else:
            return ax, fig

    # =====================================================================
    # Optimization
    # =====================================================================
    def get_optimizer(self, doe_lr=1e-4, lens_lr=[1e-4, 1e-4, 1e-2, 1e-5]):
        """Build an Adam optimiser for joint lens + DOE design.

        Collects trainable parameters from both the `GeoLens` (surface
        thicknesses, curvatures, conic constants, aspheric coefficients) and the
        DOE phase profile into a single optimiser with per-group learning rates.

        Args:
            doe_lr (float, optional): Learning rate for DOE phase parameters.
                Defaults to 1e-4.
            lens_lr (list of float, optional): Per-parameter-group learning rates
                for the GeoLens, ordered as
                [thickness_d, curvature_c, conic_k, aspheric_a]. Defaults to
                [1e-4, 1e-4, 1e-2, 1e-5].

        Returns:
            optimizer (torch.optim.Adam): Configured optimiser over all trainable
                parameters.
        """
        params = []
        params += self.geolens.get_optimizer_params(lrs=lens_lr)
        params += self.doe.get_optimizer_params(lr=doe_lr)

        optimizer = torch.optim.Adam(params)
        return optimizer
