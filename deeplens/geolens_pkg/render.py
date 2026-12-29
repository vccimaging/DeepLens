# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Image simulation for geometric lens systems.

This module provides a mixin class ``GeoLensRender`` whose ``render()`` entry
point dispatches differentiable image simulation to one of two families:

    - **Reverse ray tracing** (``method="ray_tracing"``, the default),
      implemented here. Rays start at sensor pixels, propagate through the
      lens in reverse, and are integrated against the object-space image.
      Spatially varying aberration and distortion come out for free — no
      shift-invariance assumption anywhere — at the cost of ``spp`` traced
      rays per pixel per wavelength.
    - **PSF-based convolution** (``method="psf_map"`` / ``"psf_patch"``),
      inherited from ``Lens`` and fed by the PSFs of ``psf_compute``. Far
      cheaper, but each kernel is shift-invariant over its patch, so the
      geometric distortion it cannot represent is applied separately: the
      ``psf_map`` path pre-warps the object with ``warp()`` before convolving.

``warp``/``unwarp`` apply and remove that distortion and are useful on their
own, independent of which rendering method is chosen.

Coordinate convention (shared with the rest of DeepLens):
    - **z-axis**: optical axis, light travels in +z direction.
    - Sensor plane is at ``z = self.d_sensor``.

Key dependencies consumed from the parent ``GeoLens`` instance:
    - ``self.trace2obj(ray)``: reverse sequential ray tracing to object space.
    - ``self.sample_circle()``, ``self.get_exit_pupil()``: exit-pupil sampling.
    - ``self.render_psf_map()``, ``self.render_psf_patch()``: PSF-convolution
      rendering, inherited from ``Lens``.
    - ``self.calc_scale()``, ``self.calc_distortion_map()``,
      ``self.calc_inv_distortion_map()``: object-space scaling and distortion.
    - ``self.d_sensor``, ``self.sensor_size``, ``self.sensor_res``,
      ``self.pixel_size``, ``self.obj_depth``, ``self.primary_wvln``,
      ``self.wvln_rgb``, ``self.device``, ``self.dtype``: lens attributes.

Functions:
    render: Dispatch image simulation to the PSF or ray-tracing methods.
    sample_sensor: Sample backward rays from sensor pixels through the exit pupil.
    sample_sensor_points: Sample backward rays at explicit physical sensor positions.
    render_raytracing: Render an RGB image, one pass per wavelength in `wvln_rgb`.
    render_raytracing_mono: Render a single wavelength.
    render_compute_image: Integrate traced rays against the object image.
    warp: Apply the lens distortion to an image.
    unwarp: Remove the lens distortion from an image.
"""

import math
from numbers import Real

import torch
import torch.nn.functional as F

from ..config import PSF_KS, SPP_PSF, SPP_RENDER
from ..imgsim import backward_integral
from ..light import Ray


class GeoLensRender:
    """Mixin providing image simulation for `GeoLens`.

    Hosts `render`, the entry point that dispatches to reverse ray tracing or
    to the PSF-convolution methods inherited from `Lens`. The ray-tracing path
    is implemented here: rays are sampled at the sensor, traced backward
    through the lens to the object plane, and integrated against the object
    image. `warp`/`unwarp` apply and remove the corresponding geometric
    distortion, which the PSF path needs because its kernels are locally
    shift-invariant.
    """

    # Overrides `Lens._default_render_method` ("psf_patch"): a GeoLens has
    # surfaces to trace, so `render()` defaults to reverse ray tracing.
    _default_render_method = "ray_tracing"

    def render(self, img_obj, depth=None, method=None, **kwargs):
        """Differentiable image simulation.

        Image simulation methods:
            [1] PSF map block convolution.
            [2] PSF patch convolution.
            [3] Ray tracing rendering.

        Args:
            img_obj (torch.Tensor): Input image object in raw space. Shape [N, C, H, W].
            depth (float, optional): Object depth [mm]. When None (default),
                falls back to `self.obj_depth`.
            method (str, optional): Image simulation method. One of 'psf_map', 'psf_patch',
                or 'ray_tracing'. When None (default), falls back to
                `self._default_render_method` ('ray_tracing' for `GeoLens`).
            **kwargs: Additional arguments for different methods:
                - psf_grid (tuple): Grid size for PSF map method. Defaults to (10, 10).
                - psf_ks (int): Kernel size for PSF methods. Defaults to PSF_KS.
                - psf_spp (int): Rays per PSF for PSF map method. Defaults to SPP_PSF.
                - warp_grid (int): Inverse-distortion grid resolution for PSF map method. Defaults to 128.
                - patch_center (tuple): Center position for PSF patch method. Defaults to (0.0, 0.0).
                - spp (int): Samples per pixel for ray tracing. Defaults to SPP_RENDER.

        Returns:
            img_render (torch.Tensor): Rendered image tensor. Shape of [N, C, H, W].
        """
        method = self._default_render_method if method is None else method
        depth = self.obj_depth if depth is None else depth
        B, C, Himg, Wimg = img_obj.shape
        Wsensor, Hsensor = self.sensor_res

        # Image simulation
        if method == "psf_map":
            # PSF rendering - uses PSF map to render image
            assert Wimg == Wsensor and Himg == Hsensor, (
                f"Sensor resolution {Wsensor}x{Hsensor} must match input image {Wimg}x{Himg}."
            )
            psf_grid = kwargs.get("psf_grid", (10, 10))
            psf_ks = kwargs.get("psf_ks", PSF_KS)
            psf_spp = kwargs.get("psf_spp", SPP_PSF)
            warp_grid = kwargs.get("warp_grid", 128)
            img_obj = self.warp(img_obj, depth=depth, num_grid=warp_grid)
            img_render = self.render_psf_map(
                img_obj,
                depth=depth,
                psf_grid=psf_grid,
                psf_ks=psf_ks,
                psf_spp=psf_spp,
            )

        elif method == "psf_patch":
            # PSF patch rendering - uses a single PSF to render a patch of the image
            patch_center = kwargs.get("patch_center", (0.0, 0.0))
            psf_ks = kwargs.get("psf_ks", PSF_KS)
            img_render = self.render_psf_patch(
                img_obj, depth=depth, patch_center=patch_center, psf_ks=psf_ks
            )

        elif method == "ray_tracing":
            # Ray tracing rendering
            assert Wimg == Wsensor and Himg == Hsensor, (
                f"Sensor resolution {Wsensor}x{Hsensor} must match input image {Wimg}x{Himg}."
            )
            spp = kwargs.get("spp", SPP_RENDER)
            img_render = self.render_raytracing(img_obj, depth=depth, spp=spp)

        else:
            raise Exception(f"Image simulation method {method} is not supported.")

        return img_render

    @torch.no_grad()
    def sample_sensor_points(
        self, points_sensor, wvln=None, pupil_samples=None, pupil_scale=1.0
    ):
        """Sample one backward ray per physical sensor position.

        Positions use the lens frame in millimetres, with no raster ordering or
        image inversion. The circular exit pupil is a fitted sampling proposal;
        clipping by the real lens is determined by ``trace2obj()`` afterwards.

        Args:
            points_sensor (torch.Tensor or array-like): Finite sensor-plane
                ``(x, y)`` positions [mm], shape ``(..., 2)``. The batch axes
                are preserved; repeat positions to request multiple rays.
            wvln (float, optional): Wavelength [µm]. Defaults to the lens's
                ``primary_wvln``.
            pupil_samples (torch.Tensor or array-like, optional): Unit-square
                samples with exactly the same shape as ``points_sensor``.
                A sample ``(u, v)`` maps to azimuth ``2*pi*u`` and radius
                ``pupil_radius*pupil_scale*sqrt(v)``. Uniform samples therefore
                give uniform pupil area. Defaults to fresh random samples.
            pupil_scale (float, optional): Positive radius multiplier for the
                fitted exit-pupil disk. Defaults to 1.0.

        Returns:
            Ray: Untraced rays with shape ``(..., 3)``, on the lens's device
                and in its dtype. Origins lie at ``z=self.d_sensor``.

        Raises:
            ValueError: Samples are malformed, nonfinite, or outside the unit
                square, or the pupil is invalid or not in front of the sensor.
        """
        tensors = []
        for values in (points_sensor, pupil_samples):
            if values is None and tensors:
                break
            try:
                tensor = torch.as_tensor(values, device=self.device)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise ValueError(
                    "Sensor and pupil samples must be numeric arrays."
                ) from exc
            if (
                tensor.ndim < 1
                or tensor.shape[-1] != 2
                or tensor.numel() == 0
                or tensor.dtype == torch.bool
                or tensor.is_complex()
            ):
                raise ValueError("Sensor and pupil samples must have shape (..., 2).")
            # Convert the original values so Python floats do not first round
            # through the process-wide default dtype on a float64 lens.
            tensor = torch.as_tensor(values, device=self.device, dtype=self.dtype)
            if not torch.isfinite(tensor).all():
                raise ValueError("Sensor and pupil samples must be finite.")
            tensors.append(tensor)
        points_sensor = tensors[0]
        if (
            isinstance(pupil_scale, bool)
            or not isinstance(pupil_scale, Real)
            or not math.isfinite(pupil_scale)
            or pupil_scale <= 0
        ):
            raise ValueError("pupil_scale must be finite and positive.")
        pupil_z, pupil_radius = map(float, self.get_exit_pupil())
        pupil_radius *= pupil_scale
        sensor_z = float(self.d_sensor)
        if (
            not all(math.isfinite(v) for v in (pupil_z, pupil_radius, sensor_z))
            or pupil_radius <= 0
            or pupil_z >= sensor_z
        ):
            raise ValueError(
                "The exit pupil must be finite and in front of the sensor."
            )
        origins = torch.cat(
            (points_sensor, torch.full_like(points_sensor[..., :1], sensor_z)), dim=-1
        )
        if pupil_samples is None:
            # The last axis here indexes sensor positions, not rays of one
            # bundle, so the lens's uniform pupil grid does not apply.
            pupil_points = self.sample_circle(
                r=pupil_radius,
                z=pupil_z,
                shape=points_sensor.shape[:-1] or (1,),
                pupil_sampling="random",
            ).reshape(origins.shape)
        else:
            samples = tensors[1]
            if (
                samples.shape != points_sensor.shape
                or not ((samples >= 0) & (samples <= 1)).all()
            ):
                raise ValueError(
                    "Pupil samples must match sensor shape and lie in [0, 1]."
                )
            theta = 2 * torch.pi * samples[..., 0]
            radius = pupil_radius * torch.sqrt(samples[..., 1])
            pupil_points = torch.stack(
                (
                    radius * torch.cos(theta),
                    radius * torch.sin(theta),
                    torch.full_like(radius, pupil_z),
                ),
                dim=-1,
            )
        wvln = self.primary_wvln if wvln is None else wvln
        return Ray(origins, pupil_points - origins, wvln, device=self.device)

    @torch.no_grad()
    def sample_sensor(self, spp=64, wvln=None, sub_pixel=False):
        """Sample rays from sensor pixels (backward rays). Used for ray-tracing based rendering.

        Args:
            spp (int, optional): sample per pixel. Defaults to 64.
            wvln (float, optional): ray wvln in µm. When ``None`` (default),
                falls back to ``self.primary_wvln``.
            sub_pixel (bool, optional): whether to sample multiple points inside the pixel. Defaults to False.

        Returns:
            ray (Ray): Ray object. Shape [H, W, spp, 3]
        """
        if type(spp) is not int or spp <= 0:
            raise ValueError("spp must be a positive integer.")
        w, h = self.sensor_size
        W, H = self.sensor_res
        device = self.device

        # Sample points on sensor plane
        # Use top-left point as reference in rendering, so here we should sample bottom-right point
        x1, y1 = torch.meshgrid(
            torch.linspace(
                -w / 2,
                w / 2,
                W + 1,
                device=device,
                dtype=self.dtype,
            )[1:],
            torch.linspace(
                h / 2,
                -h / 2,
                H + 1,
                device=device,
                dtype=self.dtype,
            )[1:],
            indexing="xy",
        )
        points = torch.stack((x1, y1), dim=-1).unsqueeze(2).expand(H, W, spp, 2)

        # Sub-pixel sampling for more realistic rendering
        if sub_pixel:
            delta_ox = (
                -torch.rand(points.shape[:-1], device=device, dtype=self.dtype)
                * self.pixel_size
            )
            delta_oy = (
                torch.rand(points.shape[:-1], device=device, dtype=self.dtype)
                * self.pixel_size
            )
            points = points + torch.stack((delta_ox, delta_oy), -1)

        return self.sample_sensor_points(points, wvln=wvln)

    def render_raytracing(self, img, depth=None, spp=SPP_RENDER, vignetting=False):
        """Render an RGB image using ray-tracing rendering.

        Args:
            img (torch.Tensor): RGB image tensor. Shape [N, 3, H, W].
            depth (float, optional): Object depth [mm]. When None (default),
                falls back to `self.obj_depth`.
            spp (int, optional): Samples per pixel. Defaults to SPP_RENDER.
            vignetting (bool, optional): Whether to model the vignetting effect. Defaults to False.

        Returns:
            img_render (torch.Tensor): Rendered RGB image tensor. Shape [N, 3, H, W].
        """
        depth = self.obj_depth if depth is None else depth
        img_render = torch.zeros_like(img)
        for i in range(3):
            img_render[:, i, :, :] = self.render_raytracing_mono(
                img=img[:, i, :, :],
                wvln=self.wvln_rgb[i],
                depth=depth,
                spp=spp,
                vignetting=vignetting,
            )
        return img_render

    def render_raytracing_mono(self, img, wvln, depth=None, spp=64, vignetting=False):
        """Render a monochrome image at a single wavelength using ray-tracing rendering.

        Args:
            img (torch.Tensor): Monochrome image tensor. Shape [N, 1, H, W] or [N, H, W].
            wvln (float): Wavelength in µm.
            depth (float, optional): Object depth [mm]. When None (default),
                falls back to `self.obj_depth`.
            spp (int, optional): Samples per pixel. Defaults to 64.
            vignetting (bool, optional): Whether to model the vignetting effect. Defaults to False.

        Returns:
            img_mono (torch.Tensor): Rendered monochrome image tensor. Shape [N, 1, H, W] or [N, H, W].
        """
        depth = self.obj_depth if depth is None else depth
        img = torch.flip(img, [-2, -1])
        scale = self.calc_scale(depth=depth)
        ray = self.sample_sensor(spp=spp, wvln=wvln)
        ray = self.trace2obj(ray)
        img_mono = self.render_compute_image(
            img, depth=depth, scale=scale, ray=ray, vignetting=vignetting
        )
        return img_mono

    def render_compute_image(self, img, depth, scale, ray, vignetting=False):
        """Compute ray-image-plane intersections and integrate them into a rendered image.

        Propagates the traced rays to the object plane, intersects them with the
        scaled object image, and accumulates radiance following the rendering
        equation. Back-propagation gradient flow: image -> w_i -> u -> p -> ray -> surface.

        Args:
            img (torch.Tensor): Object image tensor. Shape [N, C, H, W] or [N, H, W].
            depth (float): Object depth [mm].
            scale (float): Object-to-image scale factor.
            ray (Ray): Traced sensor rays. Shape [H, W, spp, 3].
            vignetting (bool): Whether to model the vignetting effect. Defaults to False.

        Returns:
            image (torch.Tensor): Rendered image tensor. Shape [N, C, H, W] or [N, H, W].
        """
        assert torch.is_tensor(img), "Input image should be Tensor."

        H, W = img.shape[-2:]
        squeeze_channel = False
        if len(img.shape) == 3:
            img = img.unsqueeze(1)
            squeeze_channel = True
        elif len(img.shape) == 4:
            pass
        else:
            raise ValueError("Input image should be [N, C, H, W] or [N, H, W] tensor.")

        # Scale object image physical size to get 1:1 pixel-pixel alignment with sensor image
        ray = ray.prop_to(depth)
        if self.projection == "ftheta":
            from ..projection import ideal_image_xy

            xy = ideal_image_xy(
                -ray.o[..., 0] / depth,
                -ray.o[..., 1] / depth,
                self.foclen,
                self.projection,
            )
            ray.o = torch.cat((xy * scale, ray.o[..., 2:]), dim=-1)
        p = ray.o[..., :2]
        pixel_size = scale * self.pixel_size
        ray.is_valid = (
            ray.is_valid
            * (torch.abs(p[..., 0] / pixel_size) < (W / 2 + 1))
            * (torch.abs(p[..., 1] / pixel_size) < (H / 2 + 1))
        )

        image = backward_integral(
            ray=ray,
            img_obj=img,
            ps=pixel_size,
            vignetting=vignetting,
        )
        if squeeze_channel:
            image = image.squeeze(1)

        return image

    def warp(self, img, depth=None, num_grid=128):
        """Apply lens distortion to an image using inverse distortion mapping.

        Args:
            img (torch.Tensor): Undistorted image tensor, shape [B, C, H, W].
            depth (float, optional): Object depth [mm]. When None (default),
                falls back to `self.obj_depth`.
            num_grid (int or tuple): Resolution of the inverse distortion grid.

        Returns:
            img_warped (torch.Tensor): Distorted image tensor, shape ``[B, C, H, W]``.
        """
        depth = self.obj_depth if depth is None else depth
        inv_distortion_map = self.calc_inv_distortion_map(
            depth=depth, num_grid=num_grid
        )
        inv_distortion_map = inv_distortion_map.to(img).permute(2, 0, 1).unsqueeze(0)
        inv_distortion_map = F.interpolate(
            inv_distortion_map, img.shape[-2:], mode="bilinear", align_corners=True
        )
        inv_distortion_map = inv_distortion_map.permute(0, 2, 3, 1).repeat(
            img.shape[0], 1, 1, 1
        )
        img_warped = F.grid_sample(img, inv_distortion_map, align_corners=True)
        return img_warped

    def unwarp(self, img, depth=None, num_grid=128, crop=True, flip=True):
        """Unwarp (remove distortion from) a rendered image using the distortion map.

        Args:
            img (torch.Tensor): Rendered image tensor. Shape [N, C, H, W].
            depth (float, optional): Object depth [mm]. When None (default),
                falls back to `self.obj_depth`.
            num_grid (int, optional): Resolution of the distortion grid. Defaults to 128.
            crop (bool, optional): Whether to crop the image. Defaults to True.
            flip (bool, optional): Whether to flip the distortion map. Defaults to True.

        Returns:
            img_unwarpped (torch.Tensor): Unwarped image tensor. Shape [N, C, H, W].
        """
        depth = self.obj_depth if depth is None else depth
        # Calculate distortion map, shape (num_grid, num_grid, 2)
        distortion_map = self.calc_distortion_map(depth=depth, num_grid=num_grid)

        # Interpolate distortion map to image resolution
        distortion_map = distortion_map.to(img).permute(2, 0, 1).unsqueeze(1)
        # distortion_map = torch.flip(distortion_map, [-2]) if flip else distortion_map
        distortion_map = F.interpolate(
            distortion_map, img.shape[-2:], mode="bilinear", align_corners=True
        )  # shape (B, 2, Himg, Wimg)
        distortion_map = distortion_map.permute(1, 2, 3, 0).repeat(
            img.shape[0], 1, 1, 1
        )  # shape (B, Himg, Wimg, 2)

        # Unwarp using grid_sample function
        img_unwarpped = F.grid_sample(
            img, distortion_map, align_corners=True
        )  # shape (B, C, Himg, Wimg)
        return img_unwarpped
