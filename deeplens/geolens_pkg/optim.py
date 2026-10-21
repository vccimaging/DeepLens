# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Optimization and constraint functions for GeoLens.

Differentiable lens design has several advantages over conventional lens design:
    1. AutoDiff gradient calculation is faster and numerically more stable, which is important for complex optical systems.
    2. First-order optimization with momentum (e.g., Adam) is typically more stable than second-order optimization, and also has promising convergence speed.
    3. Efficient definition of loss functions can prevent the lens from violating constraints.

References:
    Xinge Yang, Qiang Fu, and Wolfgang Heidrich, "Curriculum learning for ab initio deep learned refractive optics," Nature Communications 2024.

Functions:
    - init_constraints: Initialize constraints for the lens design, with persistent
      overrides, widening any maximum bound the loaded lens already exceeds
    - bound_extents: Measure the gaps, thicknesses, BFL and TTL that loss_bound checks
    - loss_reg: An empirical regularization loss for lens design
    - loss_infocus: Sample parallel rays and compute RMS loss on the sensor plane
    - loss_profile: Penalize per-surface profile shape (sag, slope)
    - loss_bound: Penalize geometry-bound violations (clearance and envelope)
    - loss_cra: Penalize chief ray angle at sensor exceeding chief_ray_angle_max
    - loss_ray_bend: Penalize accumulated per-surface bend angles exceeding bend_angle_max
    - loss_mat: Penalize refractive index and Abbe number outside manufacturable ranges
    - loss_rms: RGB spot RMS with optional centroid reference and distortion regularization
    - sample_ring_arm_rays: Sample rays from object space using a ring-arm pattern
    - optimize: Optimize the lens by minimizing rms errors
    - find_diff_surf: List the surfaces holding optimizable parameters
    - get_optimizer_params, get_optimizer: Build parameter groups and the optimizer
"""

import logging
import math
import os
from datetime import datetime

import numpy as np
import torch
from torch.nn.functional import relu

# Bounds that init_constraints sets and constraint_params may override.
CONSTRAINT_NAMES = (
    "air_center_min",
    "air_edge_min",
    "air_center_max",
    "air_edge_max",
    "thick_center_min",
    "thick_edge_min",
    "thick_center_max",
    "thick_edge_max",
    "bfl_min",
    "bfl_max",
    "ttl_min",
    "ttl_max",
    "sag2diam_max",
    "diam2thick_max",
    "tmax2tmin_max",
    "surf_angle_max",
    "chief_ray_angle_max",
    "bend_angle_max",
    "distortion_max",
)
from tqdm import tqdm

from ..config import (
    EPSILON,
    GEO_GRID,
    SPP_CALC,
    SPP_PSF,
)
from ..geometric_surface import Aperture, Aspheric, Plane, Spheric, ThinLens
from ..phase_surface import Phase


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Build an LR scheduler with linear warmup then half-cosine decay to zero.

    The learning-rate multiplier ramps linearly from 0 to 1 over the warmup
    steps, then follows a half cosine from 1 down to 0 over the remaining steps.

    Args:
        optimizer (torch.optim.Optimizer): Optimizer whose learning rate is scheduled.
        num_warmup_steps (int): Number of linear warmup steps.
        num_training_steps (int): Total number of training steps.

    Returns:
        scheduler (torch.optim.lr_scheduler.LambdaLR): Scheduler applying the
            warmup-then-cosine multiplier.
    """

    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class GeoLensOptim:
    """Mixin providing differentiable optimisation for ``GeoLens``.

    Implements gradient-based lens design using PyTorch autograd:

    * **Loss functions** – RMS spot error, focus, surface regularity, gap
      constraints, material validity.
    * **Constraint initialisation** – edge-thickness and self-intersection
      guards.
    * **Optimizer helpers** – parameter groups with per-type learning rates
      and cosine annealing schedules.
    * **High-level ``optimize()``** – curriculum-learning training loop.

    This class is not instantiated directly; it is mixed into
    `GeoLens`.

    References:
        Xinge Yang et al., "Curriculum learning for ab initio deep learned
        refractive optics," *Nature Communications* 2024.
    """

    # ================================================================
    # Lens design constraints
    # ================================================================
    def init_constraints(self, constraint_params=None):
        """Initialize geometry, ray-angle, and distortion constraints for the lens.

        Selects a cellphone or camera constraint preset based on whether the
        sensor radius is below 12 mm, sets the air-gap, thickness, BFL, TTL,
        surface-shape, CRA, bend-angle, and distortion limits, and propagates
        the bend-angle limit onto every surface.

        A preset maximum (air gap, thickness, BFL, TTL) that the lens already
        exceeds is widened to 1.1 times the measured value, with a printed
        note, so a lens is never loaded in violation of a bound it was not
        given. Minimums are manufacturing limits and are left as set.
        Overrides passed in `constraint_params` win over both, are stored in
        `self.constraint_overrides`, and are reapplied every time this runs
        (it runs from `post_computation()` after loading and `refocus()`).

        Args:
            constraint_params (dict, optional): Bound overrides by name (see
                `CONSTRAINT_NAMES`), merged into earlier overrides. Defaults to
                None, which keeps the stored overrides.

        Raises:
            ValueError: If an override names an unknown bound.

        Example:
            ```python
            lens.init_constraints({"bfl_max": 15.0, "ttl_max": 30.0})
            lens.refocus()  # the overrides survive post_computation()
            ```
        """
        overrides = dict(getattr(self, "constraint_overrides", {}))
        if constraint_params:
            unknown = sorted(set(constraint_params) - set(CONSTRAINT_NAMES))
            if unknown:
                raise ValueError(
                    f"Unknown constraint(s) {unknown}; valid names: "
                    f"{', '.join(CONSTRAINT_NAMES)}."
                )
            overrides.update(
                {name: float(value) for name, value in constraint_params.items()}
            )
        self.constraint_overrides = overrides

        if self.r_sensor < 12.0:
            self.is_cellphone = True

            self.air_edge_min = 0.05
            self.air_edge_max = 5.0
            self.air_center_min = 0.05
            self.air_center_max = 5.0

            self.thick_edge_min = 0.25
            self.thick_edge_max = 5.0
            self.thick_center_min = 0.25
            self.thick_center_max = 5.0

            self.bfl_min = 0.8
            self.bfl_max = 5.0

            self.ttl_min = 0.0
            self.ttl_max = 50.0

            # Surface shape constraints
            self.sag2diam_max = 0.5
            self.diam2thick_max = 15.0
            self.tmax2tmin_max = 5.0
            self.surf_angle_max = 45.0  # deg

            # Ray angle constraints
            self.chief_ray_angle_max = 45.0  # deg
            self.bend_angle_max = 30.0  # deg

            # Distortion constraint
            self.distortion_max = 0.10  # 10 % relative distortion

        else:
            self.is_cellphone = False

            self.air_edge_min = 0.1
            self.air_edge_max = 100.0  # float("inf")
            self.air_center_min = 0.1
            self.air_center_max = 100.0  # float("inf")

            self.thick_edge_min = 1.0
            self.thick_edge_max = 20.0
            self.thick_center_min = 2.0
            self.thick_center_max = 20.0

            self.bfl_min = 5.0
            self.bfl_max = 100.0  # float("inf")

            self.ttl_min = 0.0  # disabled by default
            self.ttl_max = 300.0  # float("inf")

            # Surface shape constraints
            self.sag2diam_max = 0.5
            self.diam2thick_max = 20.0
            self.tmax2tmin_max = 10.0
            self.surf_angle_max = 45.0  # deg

            # Ray angle constraints
            self.chief_ray_angle_max = 45.0  # deg
            self.bend_angle_max = 30.0  # deg

            # Distortion constraint
            self.distortion_max = 0.02  # 2 % relative distortion

        # Widen preset maxima the loaded lens already exceeds; keep minimums.
        self.widened_constraints = {}
        if self.surfaces:
            notes = []
            with torch.no_grad():
                extents = self.bound_extents()
            for group, (_, high) in extents.items():
                upper = f"{group}_max"
                if high > getattr(self, upper) and upper not in overrides:
                    widened = round(1.1 * high, 3)
                    self.widened_constraints[upper] = (getattr(self, upper), widened)
                    notes.append(
                        f"{upper} {getattr(self, upper):g} -> {widened:g} "
                        f"(lens has {high:.3g})"
                    )
                    setattr(self, upper, widened)
            if notes:
                print(
                    "Constraint preset widened to fit the loaded lens: "
                    + "; ".join(notes)
                    + ". Set bounds with init_constraints({...})."
                )

        for name, value in overrides.items():
            setattr(self, name, value)

        # Propagate bend angle limit onto every surface so refract() reads it.
        for s in self.surfaces:
            s.bend_angle_max = self.bend_angle_max

    def bound_extents(self):
        """Measure the gaps, thicknesses, BFL and TTL that `loss_bound` checks.

        Samples each surface pair exactly as `loss_bound` does.

        Returns:
            extents (dict): `(lowest, highest)` in mm for `air_center`,
                `air_edge`, `thick_center`, `thick_edge`, `bfl` and `ttl`;
                groups with no samples are omitted.
        """
        samples = {
            "air_center": [],
            "air_edge": [],
            "thick_center": [],
            "thick_edge": [],
        }
        for is_air, center, edge_lo, edge_hi in self._pair_distances():
            kind = "air" if is_air else "thick"
            samples[f"{kind}_center"].append(float(center))
            samples[f"{kind}_edge"] += [float(edge_lo), float(edge_hi)]
        extents = {k: (min(v), max(v)) for k, v in samples.items() if v}
        bfl_lo, bfl_hi = self._bfl_range()
        extents["bfl"] = (float(bfl_lo), float(bfl_hi))
        extents["ttl"] = (float(self.d_sensor), float(self.d_sensor))
        return extents

    def _pair_distances(self):
        """Yield `(is_air, center, edge_low, edge_high)` for each surface pair."""
        for i in range(len(self.surfaces) - 1):
            current_surf = self.surfaces[i]
            next_surf = self.surfaces[i + 1]

            # Sample surfaces once and reuse for both clearance and envelope
            r_center = torch.tensor(0.0, device=self.device) * current_surf.r
            z_prev_center = current_surf.surface_with_offset(
                r_center, 0.0, valid_check=False, d=self.surf_d(i)
            )
            z_next_center = next_surf.surface_with_offset(
                r_center, 0.0, valid_check=False, d=self.surf_d(i + 1)
            )

            r_edge = torch.linspace(0.0, 1.0, 16, device=self.device) * min(
                current_surf.r, next_surf.r
            )
            z_prev_edge = current_surf.surface_with_offset(
                r_edge, 0.0, valid_check=False, d=self.surf_d(i)
            )
            z_next_edge = next_surf.surface_with_offset(
                r_edge, 0.0, valid_check=False, d=self.surf_d(i + 1)
            )

            dist_center = z_next_center - z_prev_center
            dist_edges = z_next_edge - z_prev_edge
            # Keep the same physical-rim sag bracket used by prune_surf.
            rim_gap = next_surf.surface_with_offset(
                torch.as_tensor(next_surf.r, device=self.device),
                0.0,
                valid_check=False,
                d=self.surf_d(i + 1),
            ) - current_surf.surface_with_offset(
                torch.as_tensor(current_surf.r, device=self.device),
                0.0,
                valid_check=False,
                d=self.surf_d(i),
            )
            dist_edges = torch.cat((dist_edges, rim_gap.reshape(1)))
            yield (
                current_surf.mat2.name == "air",
                dist_center,
                torch.min(dist_edges),
                torch.max(dist_edges),
            )

    def _bfl_range(self):
        """Return the lowest and highest last-surface-to-sensor distance [mm]."""
        last_surf = self.surfaces[-1]
        r = torch.linspace(0.0, 1.0, 32, device=self.device) * last_surf.r
        z_last_surf = self.d_sensor - last_surf.surface_with_offset(
            r, 0.0, d=self.surf_d(-1)
        )
        return torch.min(z_last_surf), torch.max(z_last_surf)

    def loss_reg(
        self,
        w_focus=1.0,
        w_cra=1.0,
        w_ray_bend=1.0,
        w_clearance=1.0,
        w_envelope=1.0,
        w_profile=1.0,
    ):
        """Compute combined regularization loss for lens design.

        Aggregates multiple constraint losses to keep the lens physically valid
        during gradient-based optimisation.

        Args:
            w_focus (float, optional): Weight for focus loss. Defaults to 1.0.
            w_cra (float, optional): Weight for chief ray angle loss. Defaults to 1.0.
            w_ray_bend (float, optional): Weight for per-surface bend penalty. Defaults to 1.0.
            w_clearance (float, optional): Weight for the clearance penalty
                (min air gap, min thickness, min BFL, min TTL). Defaults to 1.0.
            w_envelope (float, optional): Weight for the envelope penalty
                (max air gap, max thickness, max BFL, max TTL). Defaults to 1.0.
            w_profile (float, optional): Weight for per-surface profile
                feasibility (sag, slope). Defaults to 1.0.

        Returns:
            loss_reg (torch.Tensor): Scalar combined regularization loss.
            loss_dict (dict): Per-component loss values for logging.
        """
        # Loss functions for regularization
        # loss_focus = self.loss_infocus()
        loss_cra = self.loss_cra()
        loss_ray_bend = self.loss_ray_bend()
        loss_clearance, loss_envelope = self.loss_bound()
        loss_profile = self.loss_profile()
        # loss_mat = self.loss_mat()
        loss_reg = (
            # w_focus * loss_focus
            +w_clearance * loss_clearance
            + w_envelope * loss_envelope
            + w_profile * loss_profile
            + w_cra * loss_cra
            + w_ray_bend * loss_ray_bend
            # w_mat * loss_mat
        )

        # Return loss and loss dictionary
        loss_dict = {
            # "loss_focus": loss_focus.item(),
            "loss_clearance": loss_clearance.item(),
            "loss_envelope": loss_envelope.item(),
            "loss_profile": loss_profile.item(),
            "loss_cra": loss_cra.item(),
            "loss_ray_bend": loss_ray_bend.item(),
            # 'loss_mat': loss_mat.item(),
        }
        return loss_reg, loss_dict

    def loss_infocus(self, target=0.005, wvln=None):
        """Sample on-axis parallel rays and penalize the sensor-plane spot RMS.

        Traces a zero-field ray bundle to the sensor and applies a one-sided
        penalty $\\mathrm{relu}(\\text{rms} - \\text{target})$ that activates
        only when the RMS spot radius exceeds the target.

        Args:
            target (float, optional): Target on-axis RMS spot radius in mm.
                Defaults to 0.005.
            wvln (float, optional): Wavelength in µm. When None (default),
                falls back to the green channel of `self.wvln_rgb`. Defaults to None.

        Returns:
            loss (torch.Tensor): Scalar focus penalty (at least 0).
        """
        if wvln is None:
            wvln = self.wvln_rgb[1]
        loss = torch.tensor(0.0, device=self.device)

        # Ray tracing and calculate RMS error
        ray = self.sample_from_fov(fov_x=0.0, fov_y=0.0, wvln=wvln, num_rays=SPP_CALC)
        ray = self.trace2sensor(ray)
        rms_error = ray.rms_error()

        # Smooth penalty: activates when rms_error exceeds target
        loss += relu(rms_error - target)

        return loss

    def loss_profile(self):
        """Penalize infeasible per-surface profile shapes.

        The "profile" is the z(r) curve of a single surface. This loss makes
        sure each surface is physically manufacturable by checking:
            1. Sag-to-diameter ratio exceeding ``sag2diam_max``.
            2. Maximum surface slope angle exceeding ``surf_angle_max`` (deg).

        Returns:
            loss (torch.Tensor): Scalar profile feasibility penalty.
        """
        sag2diam_max = self.sag2diam_max
        grad_max = math.tan(math.radians(self.surf_angle_max))

        loss_grad = torch.tensor(0.0, device=self.device)
        loss_sag2diam = torch.tensor(0.0, device=self.device)
        for i in self.find_diff_surf():
            # Sample points on the surface
            x_ls = torch.linspace(0.0, 1.0, 32, device=self.device) * self.surfaces[i].r
            y_ls = torch.zeros_like(x_ls)

            # Sag
            sag_ls = self.surfaces[i].sag(x_ls, y_ls)
            sag2diam = sag_ls.abs().max() / self.surfaces[i].r / 2
            loss_sag2diam += relu((sag2diam - sag2diam_max) / sag2diam_max)

            # 1st-order derivative
            grad_ls = self.surfaces[i].dfdxyz(x_ls, y_ls)[0]
            grad = grad_ls.abs().max()
            loss_grad += relu((grad - grad_max) / grad_max)

            # # Diameter to thickness ratio, thick_max to thick_min ratio
            # if not self.surfaces[i].mat2.name == "air":
            #     surf2 = self.surfaces[i + 1]
            #     surf1 = self.surfaces[i]

            #     # Penalize diameter to thickness ratio
            #     diam2thick = 2 * max(surf2.r, surf1.r) / surf1.d_next
            #     loss_diam2thick += torch.nn.functional.relu(diam2thick - diam2thick_max)

            #     # Penalize thick_max to thick_min ratio.
            #     # Use torch.maximum/minimum for differentiable max/min.
            #     r_edge = min(surf2.r, surf1.r)
            #     thick_center = surf1.d_next
            #     thick_edge = surf2.surface_with_offset(
            #         r_edge, 0.0, d=self.surf_d(i + 1)
            #     ) - surf1.surface_with_offset(r_edge, 0.0, d=self.surf_d(i))
            #     thick_max = torch.maximum(thick_center, thick_edge)
            #     thick_min = torch.minimum(thick_center, thick_edge).clamp(min=0.01)
            #     tmax2tmin = thick_max / thick_min

            #     loss_tmax2tmin += torch.nn.functional.relu(tmax2tmin - tmax2tmin_max)

        return loss_sag2diam + loss_grad

    def loss_bound(self):
        """Penalize geometry-bound violations in a single surface-sampling pass.

        Each surface pair is sampled over its shared physical radius and at
        each surface's own rim. These distances feed both the clearance (min)
        and envelope (max) relu penalties for air gaps, glass thickness, BFL,
        and TTL, without extrapolating beyond either surface.

        Returns:
            loss_clearance (torch.Tensor): Scalar clearance penalty for parts
                that are too close / too thin.
            loss_envelope (torch.Tensor): Scalar envelope penalty for the
                overall assembly growing beyond its spatial budget.  Returned
                separately so callers can weight the two independently.
        """
        # Min bounds (clearance)
        air_center_min = self.air_center_min
        air_edge_min = self.air_edge_min
        thick_center_min = self.thick_center_min
        thick_edge_min = self.thick_edge_min
        bfl_min = self.bfl_min
        ttl_min = self.ttl_min

        # Max bounds (envelope)
        air_center_max = self.air_center_max
        air_edge_max = self.air_edge_max
        thick_center_max = self.thick_center_max
        thick_edge_max = self.thick_edge_max
        bfl_max = self.bfl_max
        ttl_max = self.ttl_max

        loss_clearance = torch.tensor(0.0, device=self.device)
        loss_envelope = torch.tensor(0.0, device=self.device)
        air_c_range = air_center_max - air_center_min
        air_e_range = air_edge_max - air_edge_min
        thick_c_range = thick_center_max - thick_center_min
        thick_e_range = thick_edge_max - thick_edge_min
        bfl_range = bfl_max - bfl_min
        ttl_range = ttl_max - ttl_min

        for is_air, dist_center, dist_edge_lo, dist_edge_hi in self._pair_distances():
            if is_air:
                loss_clearance += relu((air_center_min - dist_center) / air_c_range)
                loss_clearance += relu((air_edge_min - dist_edge_lo) / air_e_range)
                loss_envelope += relu((dist_center - air_center_max) / air_c_range)
                loss_envelope += relu((dist_edge_hi - air_edge_max) / air_e_range)
            else:
                loss_clearance += relu((thick_center_min - dist_center) / thick_c_range)
                loss_clearance += relu((thick_edge_min - dist_edge_lo) / thick_e_range)
                loss_envelope += relu((dist_center - thick_center_max) / thick_c_range)
                loss_envelope += relu((dist_edge_hi - thick_edge_max) / thick_e_range)

        # Back focal length
        bfl_lo, bfl_hi = self._bfl_range()
        loss_clearance += relu((bfl_min - bfl_lo) / bfl_range)
        loss_envelope += relu((bfl_hi - bfl_max) / bfl_range)

        # Total track length
        ttl = self.d_sensor
        loss_clearance += relu((ttl_min - ttl) / ttl_range)
        loss_envelope += relu((ttl - ttl_max) / ttl_range)

        return loss_clearance, loss_envelope

    def loss_cra(self):
        """Penalize chief ray angle at sensor exceeding chief_ray_angle_max.

        Uses a near-paraxial pupil sample (scale_pupil=0.2) over the full FoV.
        The penalty is $\\mathrm{relu}(\\cos\\theta_\\text{ref} - \\cos\\theta_\\text{CRA})$,
        valid-ray averaged, where $\\cos\\theta = $ `ray.d[..., 2]`.

        Returns:
            loss (torch.Tensor): Scalar CRA penalty (at least 0).
        """
        cos_cra_ref = float(np.cos(np.deg2rad(self.chief_ray_angle_max)))

        ray = self.sample_ring_arm_rays(
            num_ring=8, num_arm=2, spp=SPP_CALC, scale_pupil=0.2
        )
        ray = self.trace2sensor(ray)
        cos_cra = ray.d[..., 2]
        valid = ray.is_valid > 0
        penalty_cra = relu(cos_cra_ref - cos_cra)
        return (penalty_cra * valid).sum() / (valid.sum() + EPSILON)

    def loss_ray_bend(self):
        """Penalize accumulated per-surface bend angles exceeding bend_angle_max.

        Reads ``ray.bend_penalty``, an additive sum of per-surface relu
        contributions collected during ``trace2sensor``.  Each surface
        contributes independently, so large bends at one surface are not hidden
        by small bends at another.  Uses a full-pupil sample (scale_pupil=1.0).

        Returns:
            loss (torch.Tensor): Scalar bend penalty (at least 0).
        """
        ray = self.sample_ring_arm_rays(
            num_ring=8, num_arm=2, spp=SPP_CALC, scale_pupil=1.0
        )
        ray = self.trace2sensor(ray)
        bend_penalty = ray.bend_penalty.squeeze(-1)
        valid = ray.is_valid > 0
        return (bend_penalty * valid).sum() / (valid.sum() + EPSILON)

    def loss_mat(self):
        """Penalize material parameters outside manufacturable ranges.

        Constrains refractive index *n* to [1.5, 1.9] and Abbe number *V* to
        [30, 70] for each non-air surface material.

        Returns:
            loss_mat (torch.Tensor): Scalar material penalty loss.
        """
        n_max = 1.9
        n_min = 1.5
        V_max = 70
        V_min = 30
        loss_mat = torch.tensor(0.0, device=self.device)
        for i in range(len(self.surfaces)):
            if self.surfaces[i].mat2.name != "air":
                if self.surfaces[i].mat2.n > n_max:
                    loss_mat += (self.surfaces[i].mat2.n - n_max) / (n_max - n_min)
                if self.surfaces[i].mat2.n < n_min:
                    loss_mat += (n_min - self.surfaces[i].mat2.n) / (n_max - n_min)
                if self.surfaces[i].mat2.V > V_max:
                    loss_mat += (self.surfaces[i].mat2.V - V_max) / (V_max - V_min)
                if self.surfaces[i].mat2.V < V_min:
                    loss_mat += (V_min - self.surfaces[i].mat2.V) / (V_max - V_min)

        return loss_mat

    # ================================================================
    # Loss functions for image quality
    # ================================================================
    def loss_rms(
        self,
        num_grid=GEO_GRID,
        depth=None,
        num_rays=SPP_PSF,
        sample_more_off_axis=False,
    ):
        """Compute the RGB spot-size RMS loss over a grid of field points.

        Traces R, G, B ray bundles (green first) to the sensor and measures the
        spot radius against the green pinhole center. The green spot error sets
        a detached per-field weight mask that emphasises harder fields.

        Args:
            num_grid (int, optional): Number of field-grid points per axis.
                Defaults to GEO_GRID.
            depth (float, optional): Object-plane depth in mm. When None
                (default), falls back to `self.obj_depth`. Defaults to None.
            num_rays (int, optional): Number of rays per field point.
                Defaults to SPP_PSF.
            sample_more_off_axis (bool, optional): If True, concentrate field
                samples toward the field edge. Defaults to False.

        Returns:
            avg_rms_error (torch.Tensor): Scalar RMS spot error in mm, averaged
                over the R, G, B wavelengths.
        """
        depth = self.obj_depth if depth is None else depth
        # Iterate green first so the error-adaptive weight mask is anchored
        # on the reference (green) wavelength.
        loss_rms_ls = []
        w_mask = None
        for i, wvln in enumerate(
            [self.wvln_rgb[1], self.wvln_rgb[0], self.wvln_rgb[2]]
        ):
            ray = self.sample_grid_rays(
                depth=depth,
                num_grid=num_grid,
                num_rays=num_rays,
                wvln=wvln,
                sample_more_off_axis=sample_more_off_axis,
            )

            # Reference center from green chief-ray (pinhole), broadcast to rays.
            if i == 0:
                with torch.no_grad():
                    center_ref = -self.psf_center(
                        points_obj=ray.o[:, :, 0, :], method="pinhole"
                    )
                center_ref = center_ref.unsqueeze(-2)

            ray = self.trace2sensor(ray)

            # Per-FOV MSE → RMS, zeroing invalid rays before squaring to
            # avoid Inf*0 = NaN.
            ray_xy = ray.o[..., :2]
            ray_valid = ray.is_valid
            ray_err = ray_xy - center_ref
            ray_err = torch.where(
                ray_valid.bool().unsqueeze(-1), ray_err, torch.zeros_like(ray_err)
            )
            mse = (ray_err**2).sum(-1).sum(-1) / (ray_valid.sum(-1) + EPSILON)
            l_rms = (mse + EPSILON).sqrt()

            # First wavelength (green) defines the detached weight mask.
            if w_mask is None:
                w_mask = mse.detach()
                w_mask = w_mask / (w_mask.mean() + EPSILON)

            l_rms_weighted = (l_rms * w_mask).sum() / (w_mask.sum() + EPSILON)
            loss_rms_ls.append(l_rms_weighted)

        avg_rms_error = torch.stack(loss_rms_ls).mean(dim=0)
        return avg_rms_error

    # ================================================================
    # Example optimization function
    # ================================================================
    def sample_ring_arm_rays(
        self,
        num_ring=8,
        num_arm=2,
        spp=2048,
        depth=None,
        wvln=None,
        scale_pupil=1.0,
        sample_more_off_axis=True,
    ):
        """Sample rays from object space using a ring-arm pattern.

        This method distributes sampling points (origins of ray bundles) on a polar grid in the object plane,
        defined by field of view. This is useful for capturing lens performance across the full field.
        The points include the center and `num_ring` rings with `num_arm` points on each.

        Uses ``self.rfov`` (ray-traced real FoV, accounts for distortion) rather than
        ``self.rfov_eff`` (paraxial pinhole FoV) so the full distorted field is covered.

        Args:
            num_ring (int, optional): Number of rings to sample in the field
                of view. Defaults to 8.
            num_arm (int, optional): Number of arms (spokes) sampled per ring.
                Defaults to 2.
            spp (int, optional): Number of rays sampled per field point.
                Defaults to 2048.
            depth (float, optional): Depth of the object plane in mm. When None
                (default), falls back to `self.obj_depth`. Defaults to None.
            wvln (float, optional): Wavelength in µm. When None (default), falls
                back to `self.primary_wvln`. Defaults to None.
            scale_pupil (float, optional): Scale factor for the entrance pupil
                radius. Defaults to 1.0.
            sample_more_off_axis (bool, optional): If True, warp ring field
                angles by a square-root profile to concentrate samples toward
                the field edge. Defaults to True.

        Returns:
            rays (Ray): Ray bundle with field points laid out as
                [num_ring, num_arm] and `spp` rays each.
        """
        wvln = self.primary_wvln if wvln is None else wvln
        depth = self.obj_depth if depth is None else depth
        # Create points on rings and arms
        max_fov_rad = self.rfov
        if sample_more_off_axis:
            beta_values = torch.linspace(0.0, 1.0, num_ring, device=self.device)
            beta_transformed = beta_values**0.5
            ring_fovs = max_fov_rad * beta_transformed
        else:
            ring_fovs = max_fov_rad * torch.linspace(
                0.0, 1.0, num_ring, device=self.device
            )

        arm_angles = torch.linspace(0.0, 2 * torch.pi, num_arm + 1, device=self.device)[
            :-1
        ]
        ring_grid, arm_grid = torch.meshgrid(ring_fovs, arm_angles, indexing="ij")
        x = depth * torch.tan(ring_grid) * torch.cos(arm_grid)
        y = depth * torch.tan(ring_grid) * torch.sin(arm_grid)
        z = torch.full_like(x, depth)
        points = torch.stack([x, y, z], dim=-1)  # shape: [num_ring, num_arm, 3]

        # Sample rays
        rays = self.sample_from_points(
            points=points, num_rays=spp, wvln=wvln, scale_pupil=scale_pupil
        )
        return rays

    def optimize(
        self,
        lrs=[1e-3, 1e-4, 1e-1, 1e-4],
        iterations=5000,
        test_per_iter=100,
        optim_mat=False,
        shape_control=True,
        sample_more_off_axis=False,
        result_dir=None,
    ):
        """Optimise the lens by minimising RGB RMS spot errors.

        Runs a curriculum-learning training loop with Adam optimiser and cosine
        annealing. Periodically evaluates the lens, saves intermediate results,
        and optionally corrects surface shapes.

        Args:
            lrs (list, optional): Learning rates for [d_next, c, k, a] parameter groups.
                Defaults to [1e-3, 1e-4, 1e-1, 1e-4].
            iterations (int, optional): Total training iterations. Defaults to 5000.
            test_per_iter (int, optional): Evaluate and save every N iterations.
                Defaults to 100.
            optim_mat (bool, optional): If True, include material parameters (n, V)
                in optimisation. Defaults to False.
            shape_control (bool, optional): If True, call ``correct_shape()`` at each
                evaluation step. Defaults to True.
            sample_more_off_axis (bool, optional): If True, concentrate ray samples
                toward the edge of the field to improve off-axis correction.
                Passed directly to ``sample_ring_arm_rays``. Defaults to False.
            result_dir (str, optional): Directory to save results. If None,
                auto-generates a timestamped directory. Defaults to None.

        Note:
            Debug hints:
                1. Slowly optimise with small learning rate.
                2. FoV and thickness should match well.
                3. Keep parameter ranges reasonable.
                4. Higher aspheric order is better but more sensitive.
                5. More iterations with larger ray sampling improves convergence.
        """
        # Experiment settings
        depth = self.obj_depth
        num_ring = 32
        num_arm = 8
        spp = 2048

        # Result directory and logger
        if result_dir is None:
            result_dir = (
                f"./results/{datetime.now().strftime('%m%d-%H%M%S')}-DesignLens"
            )

        os.makedirs(result_dir, exist_ok=True)
        if not logging.getLogger().hasHandlers():
            logger = logging.getLogger()
            logger.setLevel("DEBUG")
            fmt = logging.Formatter(
                "%(asctime)s:%(levelname)s:%(message)s", "%Y-%m-%d %H:%M:%S"
            )
            sh = logging.StreamHandler()
            sh.setFormatter(fmt)
            sh.setLevel("INFO")
            fh = logging.FileHandler(f"{result_dir}/output.log")
            fh.setFormatter(fmt)
            fh.setLevel("INFO")
            logger.addHandler(sh)
            logger.addHandler(fh)
        logging.info(
            f"lr:{lrs}, iterations:{iterations}, num_ring:{num_ring}, num_arm:{num_arm}, rays_per_fov:{spp}."
        )
        logging.info(
            "If Out-of-Memory, try to reduce num_ring, num_arm, and rays_per_fov."
        )

        # Optimizer and scheduler
        optimizer = self.get_optimizer(lrs, optim_mat=optim_mat)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=100, num_training_steps=iterations
        )

        # Training loop
        pbar = tqdm(
            total=iterations + 1,
            desc="Progress",
            postfix={"loss_rms": 0},
        )
        for i in range(iterations + 1):
            # ===> Evaluate the lens
            if i % test_per_iter == 0:
                with torch.no_grad():
                    if shape_control and i > 0:
                        self.correct_shape()

                    self.write_lens_json(f"{result_dir}/iter{i}.json")
                    self.analysis(f"{result_dir}/iter{i}")

                    # Sample rays
                    self.calc_pupil()
                    rays_backup = []
                    for wv in self.wvln_rgb:
                        ray = self.sample_ring_arm_rays(
                            num_ring=num_ring,
                            num_arm=num_arm,
                            spp=spp,
                            depth=depth,
                            wvln=wv,
                            scale_pupil=1.05,
                            sample_more_off_axis=sample_more_off_axis,
                        )
                        rays_backup.append(ray)

                    # Pinhole ideal for distortion reference (distortion-free).
                    pinhole_ref = -self.psf_center(
                        points_obj=ray.o[:, :, 0, :], method="pinhole"
                    )

            # Iteration 0 is the baseline state. Stop after evaluating iteration
            # ``iterations`` so the public count equals the number of optimizer
            # updates rather than performing one extra step.
            if i == iterations:
                pbar.update(1)
                break

            # ===> Optimize lens by minimizing RMS
            # Green is traced first: its centroid sets center_ref and drives
            # the distortion penalty; red and blue reuse the same center_ref.
            loss_rms_ls = []
            loss_distortion = torch.tensor(0.0, device=self.device)
            w_mask = None
            center_ref = None
            wvln_order = [1, 0, 2]  # green, red, blue
            for wv_idx in wvln_order:
                # Ray tracing to sensor, [num_ring, num_arm, num_rays, 3]
                ray = rays_backup[wv_idx].clone()
                ray = self.trace2sensor(ray)

                if center_ref is None:
                    # Green centroid at sensor, shape [num_ring, num_arm, 2].
                    centroid_xy = ray.centroid()[..., :2]

                    # Distortion: relative displacement of green centroid from
                    # pinhole ideal, averaged equally over all off-axis fields.
                    ideal_height = pinhole_ref.norm(dim=-1)
                    field_mask = ideal_height > EPSILON
                    distortion = (centroid_xy - pinhole_ref).norm(dim=-1)
                    distortion = distortion / ideal_height.clamp_min(EPSILON)
                    violation = distortion - self.distortion_max
                    penalty = relu(violation / self.distortion_max)
                    n_fields = field_mask.sum().clamp_min(1)
                    loss_distortion = (penalty * field_mask.float()).sum() / n_fields

                    # Detach so RMS gradient moves spot shape, not its
                    # position; distortion loss handles placement.
                    center_ref = centroid_xy.detach().unsqueeze(-2)

                # Ray error to center and valid mask
                ray_valid = ray.is_valid
                ray_err = ray.o[..., :2] - center_ref
                ray_err = torch.where(
                    ray_valid.bool().unsqueeze(-1), ray_err, torch.zeros_like(ray_err)
                )

                # MSE per field point, shape [num_ring, num_arm]
                mse = (ray_err**2).sum(-1).sum(-1) / (ray_valid.sum(-1) + EPSILON)

                # Weight mask
                if w_mask is None:
                    w_mask = mse.detach().sqrt().clone()
                    w_mask = w_mask / (w_mask.mean() + EPSILON)
                    w_mask[0, :] = 1.0

                # RMS and weighted loss
                l_rms = torch.clamp(mse, min=EPSILON).sqrt()
                l_rms_weighted = (l_rms * w_mask).sum() / (w_mask.sum() + EPSILON)
                loss_rms_ls.append(l_rms_weighted)

            # RMS loss for all wavelengths
            loss_rms = sum(loss_rms_ls) / len(loss_rms_ls)

            # Total loss
            w_reg = 0.1
            loss_reg, loss_dict = self.loss_reg()
            L_total = loss_rms + w_reg * (loss_reg + loss_distortion)

            # Back-propagation
            optimizer.zero_grad()
            L_total.backward()
            optimizer.step()
            scheduler.step()

            pbar.set_postfix(
                loss_rms=loss_rms.item(),
                loss_dist=loss_distortion.item(),
                **loss_dict,
            )
            pbar.update(1)

        pbar.close()

    # ====================================================================================
    # Optimizer helpers
    # ====================================================================================
    def find_diff_surf(self):
        """Get differentiable/optimizable surface indices.

        Returns a list of surface indices that can be optimized during lens design.
        Excludes the aperture surface from optimization.

        Returns:
            diff_surf_range (list or range): Surface indices excluding the
                aperture.
        """
        if self.aper_idx is None:
            diff_surf_range = range(len(self.surfaces))
        else:
            diff_surf_range = list(range(0, self.aper_idx)) + list(
                range(self.aper_idx + 1, len(self.surfaces))
            )
        return diff_surf_range

    def get_optimizer_params(
        self,
        lrs=[1e-4, 1e-4, 1e-2, 1e-4],
        optim_mat=False,
        optim_surf_range=None,
    ):
        """Build per-surface Adam parameter groups with per-type learning rates.

        Collects trainable parameters for every surface (dispatching on surface
        type), plus the sensor distance, into a list of optimizer param groups.

        Recommendation:
            For cellphone lens: [d_next, c, k, a], [1e-4, 1e-4, 1e-1, 1e-4].
            For camera lens: [d_next, c, 0, 0], [1e-3, 1e-4, 0, 0].

        Args:
            lrs (list, optional): Learning rates for the [d_next, c, k, a] parameter
                groups. Defaults to [1e-4, 1e-4, 1e-2, 1e-4].
            optim_mat (bool, optional): Whether to optimize material parameters.
                Defaults to False.
            optim_surf_range (list or None, optional): Surface indices to
                optimize. When None, all surfaces are used. Defaults to None.

        Returns:
            params (list): List of optimizer parameter-group dicts.

        Raises:
            Exception: If a surface type is not supported for optimization.
        """
        # Find surfaces to be optimized
        if optim_surf_range is None:
            # optim_surf_range = self.find_diff_surf()
            optim_surf_range = range(len(self.surfaces))

        # Optimize lens surface parameters
        params = []
        for surf_idx in optim_surf_range:
            surf = self.surfaces[surf_idx]

            if isinstance(surf, Aperture):
                params += surf.get_optimizer_params(lrs=[lrs[0]])

            elif isinstance(surf, Aspheric):
                params += surf.get_optimizer_params(lrs=lrs[:4], optim_mat=optim_mat)

            elif isinstance(surf, Phase):
                # Phase surfaces take [d_lr, coeff_lr]. Use a dedicated 5th lr
                # when provided, otherwise fall back to the last lr so the
                # standard 4-element lrs convention does not IndexError.
                coeff_lr = lrs[4] if len(lrs) > 4 else lrs[-1]
                params += surf.get_optimizer_params(lrs=[lrs[0], coeff_lr])

            # elif isinstance(surf, GaussianRBF):
            #     params += surf.get_optimizer_params(lrs=lr, optim_mat=optim_mat)

            # elif isinstance(surf, NURBS):
            #     params += surf.get_optimizer_params(lrs=lr, optim_mat=optim_mat)

            elif isinstance(surf, Plane):
                params += surf.get_optimizer_params(lrs=[lrs[0]], optim_mat=optim_mat)

            # elif isinstance(surf, PolyEven):
            #     params += surf.get_optimizer_params(lrs=lr, optim_mat=optim_mat)

            elif isinstance(surf, Spheric):
                params += surf.get_optimizer_params(
                    lrs=[lrs[0], lrs[1]], optim_mat=optim_mat
                )

            elif isinstance(surf, ThinLens):
                params += surf.get_optimizer_params(
                    lrs=[lrs[0], lrs[1]], optim_mat=optim_mat
                )

            else:
                raise Exception(
                    f"Surface type {surf.__class__.__name__} is not supported for optimization yet."
                )

        return params

    def get_optimizer(
        self,
        lrs=[1e-4, 1e-4, 1e-1, 1e-4],
        optim_surf_range=None,
        optim_mat=False,
    ):
        """Build an Adam optimizer over all trainable lens parameters.

        Args:
            lrs (list, optional): Learning rates for the [d_next, c, k, ai] parameter
                groups. Defaults to [1e-4, 1e-4, 1e-1, 1e-4].
            optim_surf_range (list or None, optional): Surface indices to
                optimize. When None, all surfaces are included. Defaults to None.
            optim_mat (bool, optional): Whether to include material parameters
                (n, V). Defaults to False.

        Returns:
            optimizer (torch.optim.Adam): Configured Adam optimizer.
        """
        # Get optimizer
        params = self.get_optimizer_params(
            lrs=lrs, optim_surf_range=optim_surf_range, optim_mat=optim_mat
        )
        optimizer = torch.optim.Adam(params)
        # optimizer = torch.optim.SGD(params)
        return optimizer
