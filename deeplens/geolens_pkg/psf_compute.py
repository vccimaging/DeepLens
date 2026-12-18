# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""PSF computation methods for geometric lens systems.

Supports four PSF models:
    1. Geometric PSF (``psf_geometric``): incoherent intensity ray tracing — fast and differentiable.
    2. Exit-pupil PSF (``psf_pupil_prop`` / ``psf_coherent``): coherent ray tracing to exit pupil,
       then Angular Spectrum Method (ASM) free-space propagation — accurate and differentiable.
    3. Huygens PSF (``psf_huygens``): coherent ray tracing to exit pupil, then Huygens-Fresnel
       integration — accurate but not differentiable.
    4. Ray-wave PSF (``psf_raywave``): carrier-shifted propagation for high field angles.

Functions:
    - psf(): Dispatcher selecting geometric, coherent, ray-wave, or Huygens propagation.
    - psf_raywave(): Angular spectrum in a window centered on the requested image point.
    - psf_geometric(): Incoherent geometric PSF via ray binning.
    - psf_coherent(): Alias for psf_pupil_prop.
    - psf_pupil_prop(): Exit-pupil diffraction PSF via coherent tracing + ASM.
    - pupil_field(): Complex wavefront at the exit pupil plane.
    - psf_huygens(): Huygens-Fresnel PSF via secondary point source integration.
    - psf_map(): Geometric PSF map across the field of view.
    - psf_center(): Reference PSF centre via chief ray or pinhole projection.
"""

import logging
import math

import torch
import torch.nn.functional as F

from ..config import (
    DEPTH,
    EPSILON,
    INFINITY_DISTANCE,
    PSF_KS,
    SPP_CALC,
    SPP_COHERENT,
    SPP_PSF,
)
from ..imgsim import forward_integral
from ..light import AngularSpectrumMethod
from ..projection import ideal_image_xy, object_slopes
from ..utils import diff_float
from .eval_mtf import GeoLensMTF
from .pupil_diffraction import pupil_psf_window

logger = logging.getLogger(__name__)


class GeoLensPSF(GeoLensMTF):
    """Mixin providing PSF computation for `GeoLens`.

    Exposes four PSF models through a single `psf` dispatcher: incoherent
    geometric ray tracing, coherent exit-pupil diffraction (ASM propagation),
    carrier-shifted propagation and Huygens-Fresnel integration. All except Huygens are
    differentiable. This class is not instantiated directly;
    it is mixed into `GeoLens`.
    """

    def psf(self, points, wvln=None, ks=PSF_KS, **kwargs):
        """Compute the Point Spread Function (PSF) for given point sources.

        Dispatches to one of four PSF models:
            - geometric: incoherent intensity ray tracing (fast, differentiable).
            - coherent: coherent tracing to exit pupil + ASM propagation (accurate, differentiable, single point).
            - raywave: carrier-shifted angular spectrum for off-axis patches.
            - huygens: Huygens-Fresnel integration (accurate, not differentiable, single point).

        Args:
            points (torch.Tensor): Normalized point source positions. Shape [N, 3]
                with x, y in [-1, 1] and z in [-Inf, 0]. The coherent, raywave and huygens
                models accept only a single point ([3] or [1, 3]).
            wvln (float, optional): Wavelength in µm. When None (default), falls
                back to `self.primary_wvln`.
            ks (int, optional): Output kernel size in pixels. Defaults to PSF_KS.
            **kwargs: Model-specific options:
                spp (int): Rays sampled per source. If None, uses the
                model-specific default (SPP_PSF / SPP_COHERENT).
                recenter (bool): If True (default), center the PSF on the chief
                ray; otherwise on the pinhole projection.
                model (str): One of 'geometric' (default), 'coherent', 'raywave', 'huygens'.
                ps (float): Sensor sample pitch [mm] for finite raywave patches.
                pupil_sampling (str): Override the geometric or raywave sampler.
                return_field (bool): For the coherent, raywave and Huygens models, return
                    the energy-normalized complex sensor-plane field instead of
                    intensity. Defaults to False.

        Returns:
            torch.Tensor: Intensity PSF normalized to sum to 1, or an
                energy-normalized complex field when ``return_field=True``.
                Shape [ks, ks] for a single point, or [N, ks, ks] for the
                geometric model with N points.

        Raises:
            ValueError: If `model` is not one of the supported names, or
                `return_field` is set for the geometric model.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        spp = kwargs.get("spp", None)
        recenter = kwargs.get("recenter", True)
        return_field = kwargs.get("return_field", False)
        model = kwargs.get("model", "geometric")
        if model == "geometric":
            if return_field:
                raise ValueError(
                    "return_field needs model='coherent', 'raywave' or 'huygens'."
                )
            spp = SPP_PSF if spp is None else spp
            return self.psf_geometric(
                points,
                ks,
                wvln,
                spp,
                recenter,
                pupil_sampling=kwargs.get("pupil_sampling"),
            )
        elif model == "raywave":
            return self.psf_raywave(
                points,
                ks,
                wvln,
                SPP_COHERENT if spp is None else spp,
                recenter,
                return_field,
                ps=kwargs.get("ps"),
                pupil_sampling=kwargs.get("pupil_sampling"),
            )
        elif model == "coherent":
            spp = SPP_COHERENT if spp is None else spp
            return self.psf_coherent(points, ks, wvln, spp, recenter, return_field)
        elif model == "huygens":
            spp = SPP_COHERENT if spp is None else spp
            return self.psf_huygens(points, ks, wvln, spp, recenter, return_field)
        else:
            raise ValueError(f"Unknown PSF model: {model}")

    def _trace_psf(self, points, spp, wvln, recenter, *, coherent, pupil_sampling=None):
        """Trace a finite or collimated batch and return its common color reference.

        The returned ray is at the exit pupil in coherent mode, otherwise
        at the detector. The center uses the flipped sensor frame.
        """
        depth = points[:, 2]
        collimated = bool((depth[0] <= -INFINITY_DISTANCE) | depth[0].isinf())
        if collimated:
            xy = points[:, :2] * points.new_tensor(self.sensor_size) / 2
            slopes = object_slopes(xy, self.foclen, self.projection)
            angles = -slopes.atan()
            # The ideal reference and chief fallback need a finite direction proxy.
            obj = torch.cat(
                (-DEPTH * slopes, torch.full_like(points[:, 2:], DEPTH)), dim=-1
            )
        else:
            obj = self._ideal_object_points(points)

        def sample(wave, count):
            if collimated:
                return self._sample_collimated(
                    angles[:, 0],
                    angles[:, 1],
                    count,
                    wave,
                    pupil_sampling=pupil_sampling,
                )
            return self.sample_from_points(
                points=obj, num_rays=count, wvln=wave, pupil_sampling=pupil_sampling
            )

        ray = sample(wvln, spp)
        ray.is_coherent = coherent
        if coherent:
            if collimated:
                # A tilted plane wave has a linear phase ramp on a fixed-z launch plane.
                ray.opl = (ray.o * ray.d).sum(dim=-1, keepdim=True)
            ray = self.trace2exit_pupil(ray)
        else:
            ray = self.trace2sensor(ray)
        if not recenter:
            return ray, self.psf_center(obj, method="pinhole")
        # Share a primary-wavelength reference across colors, including ray
        # aiming at infinity. A sparse bundle is too coarse to locate the chief.
        reference = None
        if not coherent and wvln == self.primary_wvln and spp >= SPP_CALC:
            reference = ray
        elif self.aper_idx is not None and (collimated or pupil_sampling is not None):
            with torch.no_grad():
                reference = self.trace2sensor(sample(self.primary_wvln, SPP_PSF))
        return ray, self.psf_center(obj, method="chief_ray", ray=reference)

    def psf_geometric(
        self,
        points,
        ks=PSF_KS,
        wvln=None,
        spp=SPP_PSF,
        recenter=True,
        *,
        pupil_sampling=None,
    ):
        """Compute the single-wavelength geometric PSF by incoherent ray binning.

        Samples rays from each object point, traces them incoherently to the
        sensor, and bins the hit positions into a `ks × ks` intensity kernel.
        Depths at or beyond `-INFINITY_DISTANCE` and literal infinity use
        collimated rays with the lens's ray-aiming setting. Mixed batches
        retain their original field order.

        Args:
            points (torch.Tensor): Normalized point source positions. Shape [N, 3]
                with x, y in [-1, 1] and z in [-Inf, 0].
            ks (int, optional): Output kernel size in pixels. Defaults to PSF_KS.
            wvln (float, optional): Wavelength in µm. When None (default), falls
                back to `self.primary_wvln`.
            spp (int, optional): Rays sampled per source. Defaults to SPP_PSF.
            recenter (bool, optional): If True (default), center on the chief ray;
                otherwise on the pinhole projection.
            pupil_sampling (str): Optional per-call sampler override.

        Returns:
            psf (torch.Tensor): PSF normalized to sum to 1. Shape [ks, ks] for a
                single point, or [N, ks, ks] for N points.

        Reference:
            [1] https://optics.ansys.com/hc/en-us/articles/42661723066515-What-is-a-Point-Spread-Function
        """
        wvln = self.primary_wvln if wvln is None else wvln
        pixel_size = self.pixel_size
        device = self.device

        # Points shape of [N, 3]
        if not torch.is_tensor(points):
            points = torch.as_tensor(points, device=device, dtype=self.dtype)
        else:
            points = points.to(device=device, dtype=self.dtype)

        if len(points.shape) == 1:
            single_point = True
            points = points.unsqueeze(0)
        else:
            single_point = False

        depth = points[:, 2]
        infinite = (depth <= -INFINITY_DISTANCE) | depth.isinf()
        if infinite.any() and not infinite.all():
            psf = points.new_empty((len(points), ks, ks), dtype=torch.float32)
            for mask in (infinite, ~infinite):
                psf[mask] = self.psf_geometric(
                    points[mask], ks, wvln, spp, recenter, pupil_sampling=pupil_sampling
                )
            return psf
        ray, pointc = self._trace_psf(
            points, spp, wvln, recenter, coherent=False, pupil_sampling=pupil_sampling
        )

        # Monte Carlo integration
        psf = forward_integral(ray.flip_xy(), ps=pixel_size, ks=ks, pointc=pointc)

        # Intensity normalization
        psf = psf / (torch.sum(psf, dim=(-2, -1), keepdim=True) + EPSILON)

        if single_point:
            psf = psf.squeeze(0)

        return diff_float(psf)

    def psf_raywave(
        self,
        points,
        ks=PSF_KS,
        wvln=None,
        spp=SPP_COHERENT,
        recenter=True,
        return_field=False,
        *,
        ps=None,
        pupil_sampling=None,
    ):
        """Compute a differentiable PSF using a carrier-shifted exit pupil.

        Samples the residual wavefront at a pitch determined by angular
        spread. A local inverse Fourier transform evaluates the requested
        window directly, including subpixel centering and even kernel sizes.

        Args:
            points: One normalized image position and negative depth in mm,
                shape [3] or [1, 3]. Infinity launches a tilted plane wave.
            ks: Output width and height. None selects the legacy full-grid ASM.
            wvln: Vacuum wavelength in µm. Defaults to the primary wavelength.
            spp: Coherent sample count. Use at least a million for final analysis.
            recenter: Use the primary chief ray, or the ideal image point if false.
            return_field: Return complex amplitude with an arbitrary global phase.
            ps: Output pitch in mm. Defaults to the sensor pixel pitch.
            pupil_sampling: Optional per-call sampler override.

        Returns:
            Tensor: Unit-energy complex field or unit-sum intensity [ks, ks].
                A fully blocked pupil gives zeros. See `psf_coherent` for the
                full-grid shape and sampling limitations.
        """
        if self.dtype != torch.float64:
            raise ValueError("Ray-wave propagation requires a float64 lens.")
        if ks is None:
            if ps is not None or pupil_sampling is not None:
                raise ValueError("Sampling overrides require a finite ray-wave window.")
            return self.psf_coherent(points, ks, wvln, spp, recenter, return_field)
        pitch = float(self.pixel_size if ps is None else ps)
        if not isinstance(ks, int) or ks < 1 or not math.isfinite(pitch) or pitch <= 0:
            raise ValueError("Ray-wave size and pitch must be positive.")
        if not isinstance(spp, int) or spp < 1:
            raise ValueError("spp must be a positive integer.")
        wvln = self.primary_wvln if wvln is None else wvln
        point = torch.as_tensor(points, device=self.device, dtype=self.dtype)
        if (
            point.shape not in ((3,), (1, 3))
            or not torch.isfinite(point[..., :2]).all()
        ):
            raise ValueError("Expected one PSF point with finite image coordinates.")
        depth = point[..., 2].item()
        if not (depth < 0 or math.isinf(depth)):
            raise ValueError("Expected negative depth or infinity.")
        pupil, center = self._trace_psf(
            point.reshape(1, 3),
            spp,
            wvln,
            recenter,
            coherent=True,
            pupil_sampling=pupil_sampling,
        )
        pupil_z, _ = self.get_exit_pupil()
        field = pupil_psf_window(
            pupil.flip_xy(),
            center[0],
            self.d_sensor - pupil_z,
            ks,
            pitch,
            image_ior=self._image_ior(wvln),
        )
        intensity = field.abs().square()
        energy = intensity.sum()
        scale = torch.where(energy > 0, energy, 1.0)
        if return_field:
            return field / scale.sqrt()
        return diff_float(intensity / scale)

    def psf_coherent(
        self,
        points,
        ks=PSF_KS,
        wvln=None,
        spp=SPP_COHERENT,
        recenter=True,
        return_field=False,
    ):
        """Compute the coherent exit-pupil PSF (alias for `psf_pupil_prop`).

        Traces coherent rays to the exit pupil and propagates the wavefront to
        the sensor with the Angular Spectrum Method (ASM). See `psf_pupil_prop`
        for full argument and return documentation.

        Args:
            points (torch.Tensor): Single normalized point source [3] or [1, 3]
                with x, y in [-1, 1] and z in [-Inf, 0].
            ks (int, optional): Output kernel size in pixels. Defaults to PSF_KS.
            wvln (float, optional): Wavelength in µm. When None (default), falls
                back to `self.primary_wvln`.
            spp (int, optional): Rays sampled. Defaults to SPP_COHERENT.
            recenter (bool, optional): If True (default), center on the chief ray.
            return_field (bool, optional): Return the energy-normalized complex
                sensor-plane field instead of intensity. Defaults to False.

        Returns:
            torch.Tensor: Intensity PSF normalized to sum to 1, or an
                energy-normalized complex field when ``return_field=True``.
                Shape [ks, ks].

        Note:
            The complex field has an arbitrary global phase because optical path
            length is measured relative to a reference; relative phase is meaningful.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        return self.psf_pupil_prop(
            points,
            ks=ks,
            wvln=wvln,
            spp=spp,
            recenter=recenter,
            return_field=return_field,
        )

    def psf_pupil_prop(
        self,
        points,
        ks=PSF_KS,
        wvln=None,
        spp=SPP_COHERENT,
        recenter=True,
        return_field=False,
    ):
        """Compute the single-point monochromatic PSF via the exit-pupil diffraction model.

        Steps:
            1. Compute the complex wavefront at the exit-pupil plane by coherent ray tracing.
            2. Propagate to the sensor plane with the Angular Spectrum Method (ASM)
               and return either its field or intensity. This function is differentiable.

        Args:
            points (torch.Tensor or list): Single normalized point source [3] or
                [1, 3] with x, y in [-1, 1] and z in [-Inf, 0].
            ks (int, optional): Size of the output PSF patch in pixels. If None,
                the full propagated intensity field is returned uncropped.
                Defaults to PSF_KS.
            wvln (float, optional): Wavelength in µm. When None (default), falls
                back to `self.primary_wvln`.
            spp (int, optional): Number of rays to sample. Defaults to SPP_COHERENT.
            recenter (bool, optional): If True (default), center on the chief ray;
                otherwise on the pinhole projection.
            return_field (bool, optional): Return the energy-normalized complex
                sensor-plane field instead of intensity. Defaults to False.

        Returns:
            torch.Tensor: Intensity PSF normalized to sum to 1, or an
                energy-normalized complex field when ``return_field=True``.
                Shape [ks, ks] for a patch. Samples beyond the propagated
                grid are zero. With `ks=None`, returns [1, 1, N, N], where
                N is the padded pupil size `H + 2 * (H // 2)`.

        Reference:
            [1] "End-to-End Hybrid Refractive-Diffractive Lens Design with Differentiable Ray-Wave Model", SIGGRAPH Asia 2024.

        Note:
            Similar to the ZEMAX FFT PSF, but free-space propagation uses the
            Angular Spectrum Method (ASM) instead of a single FFT. ASM is more
            accurate because the FFT approach assumes a far-field condition
            (e.g., chief ray perpendicular to the image plane).
            The complex field has an arbitrary global phase because optical path
            length is measured relative to a reference; relative phase is meaningful.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        # Pupil field by coherent ray tracing
        wavefront, psfc = self.pupil_field(
            points=points, wvln=wvln, spp=spp, recenter=recenter
        )

        # Propagate to sensor plane and get intensity
        pupilz, pupilr = self.get_exit_pupil()
        h, w = wavefront.shape
        # Manually pad wave field
        wavefront = F.pad(
            wavefront.unsqueeze(0).unsqueeze(0),
            [h // 2, h // 2, w // 2, w // 2],
            mode="constant",
            value=0,
        )
        # Propagate from the exit pupil through the image medium.
        sensor_field = AngularSpectrumMethod(
            wavefront,
            z=self.d_sensor - pupilz,
            wvln=wvln,
            ps=self.pixel_size,
            n=self._image_ior(wvln),
            padding=False,
        )
        if ks is not None:
            # The pupil grid is square, but the displacements are normalized
            # by each sensor dimension. Anchor the center at patch index ks // 2.
            h, w = sensor_field.shape[-2:]
            sensor_w, sensor_h = self.sensor_res
            center_row = h // 2 - (psfc[1] * sensor_h / 2).round().long()
            center_col = w // 2 + (psfc[0] * sensor_w / 2).round().long()
            offsets = torch.arange(ks, device=sensor_field.device) - ks // 2
            rows = center_row + offsets[:, None]
            cols = center_col + offsets
            inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
            patch = sensor_field[0, 0, rows.clamp(0, h - 1), cols.clamp(0, w - 1)]
            sensor_field = torch.where(inside, patch, 0)

        intensity = sensor_field.abs().square()
        energy = intensity.sum(dim=(-2, -1), keepdim=True)
        if return_field:
            return sensor_field / torch.sqrt(energy + EPSILON)
        return diff_float(intensity / (energy + EPSILON))

    def pupil_field(self, points, wvln=None, spp=SPP_COHERENT, recenter=True):
        """Compute the complex wavefront at the exit-pupil plane by coherent ray tracing.

        The wavefront is xy-flipped for subsequent PSF calculation and binned at
        the sensor pixel size onto a square `[H, H]` grid (H = sensor height in
        pixels). This function is differentiable.

        Args:
            points (torch.Tensor or list): Single normalized point source [3] or
                [1, 3] with x, y in [-1, 1] and z in [-Inf, 0].
            wvln (float, optional): Wavelength in µm. When None (default), falls
                back to `self.primary_wvln`.
            spp (int, optional): Number of rays to sample. Must be at least
                1,000,000 for accurate coherent simulation. Defaults to SPP_COHERENT.
            recenter (bool, optional): If True (default), center on the chief ray;
                otherwise on the pinhole projection.

        Returns:
            wavefront (torch.Tensor): Complex wavefront at the exit pupil, binned
                at pixel size. Shape [H, H].
            psf_center (list): Normalized PSF center [x, y] on the sensor in [-1, 1].

        Note:
            Default dtype must be torch.float64 for accurate phase calculation.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        assert spp >= 1_000_000, (
            f"Ray sampling {spp} is too small for coherent ray tracing, which may lead to inaccurate simulation."
        )
        if self.dtype != torch.float64:
            raise ValueError(
                "Coherent pupil propagation requires a float64 lens; call lens.astype(torch.float64)."
            )

        sensor_w, sensor_h = self.sensor_size
        device = self.device

        if isinstance(points, list):
            points = torch.as_tensor(points, device=device, dtype=self.dtype).unsqueeze(
                0
            )
        elif torch.is_tensor(points) and len(points.shape) == 1:
            points = points.unsqueeze(0).to(device=device, dtype=self.dtype)
        elif torch.is_tensor(points) and len(points.shape) == 2:
            points = points.to(device=device, dtype=self.dtype)
            assert points.shape[0] == 1, (
                f"pupil_field only supports single point input, got shape {points.shape}"
            )
        else:
            raise ValueError(f"Unsupported point type {points.type()}.")

        assert points.shape[0] == 1, (
            "Only one point is supported for pupil field calculation."
        )

        ray, pointc = self._trace_psf(points, spp, wvln, recenter, coherent=True)

        # The square pupil grid uses the sensor height and pixel pitch.
        # Complex field is flipped here for further PSF calculation
        pointc_ref = torch.zeros_like(points[:, :2])  # [N, 2]
        wavefront = forward_integral(
            ray.flip_xy(),
            ps=self.pixel_size,
            ks=self.sensor_res[1],
            pointc=pointc_ref,
        )
        wavefront = wavefront.squeeze(0)  # [H, H]

        # PSF center (on the sensor plane).
        pointc = pointc[0, :]
        psf_center = [
            pointc[0] / sensor_w * 2,
            pointc[1] / sensor_h * 2,
        ]

        return wavefront, psf_center

    def psf_huygens(
        self,
        points,
        ks=PSF_KS,
        wvln=None,
        spp=SPP_COHERENT,
        recenter=True,
        return_field=False,
    ):
        """Compute the single-wavelength Huygens PSF by spherical-wave integration.

        Not differentiable, due to the heavy computational cost.

        Steps:
            1. Trace coherent rays to the exit-pupil plane.
            2. Treat every ray as a secondary point source emitting a spherical
               wave, and coherently sum these waves over the PSF pixel grid. Each
               contribution uses the Huygens-Fresnel obliquity factor
               $0.5 (1 + \\cos\\theta)$ and $1/r$ spherical-wave amplitude decay.

        Args:
            points (torch.Tensor): Single normalized point source [3] or [1, 3]
                with x, y in [-1, 1] and z in [-Inf, 0].
            ks (int, optional): Output kernel size in pixels. Defaults to PSF_KS.
            wvln (float, optional): Wavelength in µm. When None (default), falls
                back to `self.primary_wvln`.
            spp (int, optional): Rays sampled. Defaults to SPP_COHERENT.
            recenter (bool, optional): If True (default), center on the chief ray;
                otherwise on the pinhole projection.
            return_field (bool, optional): Return the energy-normalized complex
                sensor-plane field instead of intensity. Defaults to False.

        Returns:
            torch.Tensor: Intensity PSF normalized to sum to 1, or an
                energy-normalized complex field when ``return_field=True``.
                Shape [ks, ks].

        Reference:
            [1] "Optical Aberrations Correction in Postprocessing Using Imaging Simulation", TOG 2021.

        Note:
            Different from the ZEMAX Huygens PSF, which traces rays to the image
            plane and performs plane-wave integration.
            The complex field has an arbitrary global phase because optical path
            length is measured relative to a reference; relative phase is meaningful.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        if self.dtype != torch.float64:
            raise ValueError(
                "Huygens propagation requires a float64 lens; call lens.astype(torch.float64)."
            )

        pixel_size = self.pixel_size
        device = self.device
        wvln_mm = wvln * 1e-3  # Convert wavelength to mm

        # Points shape of [N, 3]
        if not torch.is_tensor(points):
            points = torch.as_tensor(points, device=device, dtype=self.dtype)
        else:
            points = points.to(device=device, dtype=self.dtype)

        if len(points.shape) == 1:
            single_point = True
            points = points.unsqueeze(0)
        elif len(points.shape) == 2 and points.shape[0] == 1:
            single_point = True
        else:
            raise ValueError(
                f"Points must be of shape [3] or [1, 3], got {points.shape}."
            )

        ray, center = self._trace_psf(points, spp, wvln, recenter, coherent=True)
        pointc = -center

        # Build PSF pixel coordinates (sensor plane at z = d_sensor)
        sensor_z = self.d_sensor.item()
        psf_half_size = (ks / 2) * pixel_size  # Physical half-size of PSF region
        x_coords = torch.linspace(
            -psf_half_size + pixel_size / 2,
            psf_half_size - pixel_size / 2,
            ks,
            device=device,
            dtype=self.dtype,
        )
        y_coords = torch.linspace(
            psf_half_size - pixel_size / 2,
            -psf_half_size + pixel_size / 2,
            ks,
            device=device,
            dtype=self.dtype,
        )
        psf_x, psf_y = torch.meshgrid(
            pointc[0, 0] + x_coords, pointc[0, 1] + y_coords, indexing="xy"
        )  # [ks, ks] each

        # Get valid rays only
        valid_mask = ray.is_valid > 0
        valid_pos = ray.o[valid_mask]  # [num_valid, 3]
        valid_dir = ray.d[valid_mask]  # [num_valid, 3]
        valid_opl = ray.opl[valid_mask]  # [num_valid]
        num_valid = valid_pos.shape[0]

        # Sum spherical waves from the exit pupil in the image medium.
        image_ior = self._image_ior(wvln)
        psf_complex = torch.zeros(ks, ks, dtype=torch.complex128, device=device)
        opl_min = valid_opl.min()

        # Compute distance from each secondary source to each pixel
        batch_size = min(num_valid, 10_000)  # Process rays in batches
        for batch_start in range(0, num_valid, batch_size):
            batch_end = min(batch_start + batch_size, num_valid)

            # Batch ray data
            batch_pos = valid_pos[batch_start:batch_end]  # [batch, 3]
            batch_dir = valid_dir[batch_start:batch_end]  # [batch, 3]
            batch_opl = valid_opl[batch_start:batch_end].squeeze(-1)  # [batch]

            # Distance from each secondary source to each pixel
            # batch_pos: [batch, 3], psf_x: [ks, ks]
            dx = psf_x.unsqueeze(-1) - batch_pos[:, 0]  # [ks, ks, batch]
            dy = psf_y.unsqueeze(-1) - batch_pos[:, 1]  # [ks, ks, batch]
            dz = sensor_z - batch_pos[:, 2]  # [batch]

            # Distance r from secondary source to pixel
            r = torch.sqrt(dx**2 + dy**2 + dz**2)  # [ks, ks, batch]

            # Obliquity factor: cos(theta) where theta is angle from normal
            # Using ray direction at exit pupil (dz component)
            obliq = torch.abs(batch_dir[:, 2])  # [batch]
            amp = 0.5 * (1.0 + obliq)  # Huygens–Fresnel obliquity factor

            total_opl = batch_opl + image_ior * r  # [ks, ks, batch]

            # Phase relative to reference
            phase = torch.fmod((total_opl - opl_min) / wvln_mm, 1.0) * (
                2 * torch.pi
            )  # [ks, ks, batch]

            # Complex amplitude: A * exp(i * phase) / r (spherical wave decay)
            # We use 1/r for spherical wave amplitude decay
            complex_amp = (amp / r) * torch.exp(1j * phase)  # [ks, ks, batch]

            # Sum contributions from this batch
            psf_complex += complex_amp.sum(dim=-1)  # [ks, ks]

        if return_field:
            field = torch.flip(psf_complex, [-2, -1])
            energy = field.abs().square().sum(dim=(-2, -1), keepdim=True)
            return field / torch.sqrt(energy + EPSILON)

        # Convert complex field to intensity
        psf = psf_complex.abs() ** 2

        # Intensity normalization
        psf = psf / (torch.sum(psf, dim=(-2, -1), keepdim=True) + EPSILON)

        # Flip PSF
        psf = torch.flip(psf, [-2, -1])

        if single_point:
            psf = psf.squeeze(0)

        return diff_float(psf)

    def psf_map(
        self,
        depth=None,
        grid=(7, 7),
        ks=PSF_KS,
        spp=SPP_PSF,
        wvln=None,
        recenter=True,
    ):
        """Compute the geometric PSF map across the field of view at a given depth.

        Overrides the base `Lens` method to improve efficiency by tracing all
        field points in parallel.

        Args:
            depth (float, optional): Object plane depth [mm]. When None (default),
                falls back to `self.obj_depth`.
            grid (int or tuple, optional): Grid size (grid_w, grid_h); an int is
                broadcast to a square grid. Defaults to (7, 7).
            ks (int, optional): Output kernel size in pixels. Defaults to PSF_KS.
            spp (int, optional): Rays sampled per source. Defaults to SPP_PSF.
            wvln (float, optional): Wavelength in µm. When None (default), falls
                back to `self.primary_wvln`.
            recenter (bool, optional): If True (default), center on the chief ray.

        Returns:
            psf_map (torch.Tensor): PSF map. Shape [grid_h, grid_w, 1, ks, ks].
        """
        wvln = self.primary_wvln if wvln is None else wvln
        depth = self.obj_depth if depth is None else depth
        if isinstance(grid, int):
            grid = (grid, grid)
        points = self.point_source_grid(depth=depth, grid=grid)
        points = points.reshape(-1, 3)
        psfs = self.psf(
            points=points, ks=ks, recenter=recenter, spp=spp, wvln=wvln
        ).unsqueeze(1)  # [grid_h * grid_w, 1, ks, ks]

        psf_map = psfs.reshape(grid[1], grid[0], 1, ks, ks)
        return psf_map

    @torch.no_grad()
    def psf_center(self, points_obj, method="chief_ray", ray=None):
        """Compute the reference PSF center on the sensor for a given point source.

        With method "chief_ray" it returns the negated sensor intercept of the
        sampled real ray closest to the physical aperture-stop centre. Invalid
        chief rays fall back to the pinhole model independently per field, as
        does the whole computation when the lens has no aperture stop. With
        "pinhole" or "ideal" it uses the selected F-Tan or F-Theta projection.

        Args:
            points_obj (torch.Tensor): Un-normalized object-plane point(s), shape
                [..., 3] [mm], spanning [-Inf, Inf] x [-Inf, Inf] x [-Inf, 0].
            method (str, optional): "chief_ray", "pinhole" or "ideal". Defaults to "chief_ray".
            ray (Ray, optional): Bundle already traced to the sensor from
                `points_obj` at the primary wavelength, shape [..., num_rays, 3].
                When given, the chief ray is extracted from it instead of
                tracing a new bundle. Ignored for "pinhole".

        Returns:
            psf_center (torch.Tensor): Un-normalized PSF center on the sensor
                plane [mm], shape [..., 2].

        Raises:
            ValueError: If `method` does not name a supported reference.
        """
        if method == "chief_ray":
            if self.aper_idx is None:
                logger.warning(
                    "Lens has no aperture stop; using the pinhole model for "
                    "PSF centers."
                )
                return self.psf_center(points_obj, method="pinhole")

            if ray is None:
                chief_ray = self.calc_chief_ray(points_obj, num_rays=SPP_PSF)
            else:
                chief_ray = self.calc_chief_ray(ray=ray)
            psf_center = -chief_ray.o[..., 0, :2]

            # Info level: a vignetted chief ray is routine mid-optimization, and
            # psf()/psf_map() run every iteration, so a warning would flood logs.
            valid = chief_ray.is_valid[..., 0].bool()
            if not valid.all():
                failed = int((~valid).sum().item())
                logger.info(
                    "%d of %d chief rays are invalid; using the pinhole model "
                    "for those PSF centers.",
                    failed,
                    valid.numel(),
                )
                pinhole_center = self.psf_center(points_obj, method="pinhole")
                psf_center = torch.where(
                    valid.unsqueeze(-1), psf_center, pinhole_center
                )

        elif method in ("pinhole", "ideal"):
            if points_obj[..., 2].min().abs() < 100:
                print(
                    "Point source is too close, pinhole model may be inaccurate for PSF center calculation."
                )
            psf_center = ideal_image_xy(
                -points_obj[..., 0] / points_obj[..., 2],
                -points_obj[..., 1] / points_obj[..., 2],
                self.foclen,
                self.projection,
            ).to(self.device)

        else:
            raise ValueError(
                f"Unsupported method for PSF center calculation: {method}."
            )

        return psf_center
