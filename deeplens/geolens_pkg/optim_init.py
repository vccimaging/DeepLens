# Copyright 2026 KAUST Computational Imaging Group, Xinge Yang and DeepLens contributors.
# This file is part of DeepLens (https://github.com/vccimaging/DeepLens).
#
# Licensed under the Apache License, Version 2.0.
# See LICENSE file in the project root for full license information.

"""Lens design starting-point construction.

Functions:
    - create_lens(): Create a lens design starting point with flat surfaces
    - create_surface(): Create a surface object based on the surface type
"""

import os
import random

import numpy as np
import torch

from ..geometric_surface import Aperture, Aspheric, Plane, Spheric, ThinLens
from ..material import Material, MATERIAL_data
from ..projection import image_height_ratio, normalize_projection

# Common optical glasses for random material selection
COMMON_GLASSES = [
    "n-bk7",
    "n-sk16",
    "h-k9l",
    "n-lak14",
    "n-sk2",
    "bk7",
    "n-lak7",
    "f2",
    "n-f2",
    "n-sf5",
    "n-sf11",
    "n-sf1",
    "pmma",
    "coc",
    "okp4",
]


# ====================================================================================
# Lens starting point generation
# ====================================================================================
def create_lens(
    fov,
    fnum,
    bfl,
    foclen=None,
    imgh=None,
    thickness=None,
    surf_list=None,
    save_dir="./",
    *,
    design_wavelengths=None,
    primary_wvln=None,
    projection="rectilinear",
    pupil_sampling="random",
    device=None,
    dtype=torch.float32,
):
    """Create a lens design starting point with flat surfaces.

    Build a `GeoLens` from a list of element/aperture specs, randomly
    initializing materials and curvatures, then normalize thicknesses and
    semi-apertures, attach a dummy sensor, and save the lens JSON and analysis.

    Contributor: Rayengineer

    Exactly one of `foclen` or `imgh` must be provided; the other is derived via
    $\\text{imgh} = \\text{foclen} \\cdot \\tan(\\text{fov} / 2)$.

    Args:
        fov (float): Diagonal field of view in degrees.
        fnum (float): Target f-number (focal length / entrance pupil diameter);
            sets the aperture radius via $\\text{aper\\_r} = \\text{foclen} / \\text{fnum} / 2$.
        bfl (float): Back focal length, the distance from the last surface to the sensor in mm.
        foclen (float or None, optional): Focal length in mm. Mutually exclusive with `imgh`. Defaults to None.
        imgh (float or None, optional): Half-diagonal image height in mm (= r_sensor). Mutually exclusive with `foclen`. Defaults to None.
        thickness (float or None, optional): Total thickness in mm. Defaults to None, in which case `foclen + bfl` is used.
        surf_list (list or None, optional): List of element specs; each element is a string
            ("Aperture") or a list of surface types. Defaults to None, in which case
            `[["Spheric", "Spheric"], ["Aperture"], ["Spheric", "Aspheric"]]` is used.
        save_dir (str, optional): Directory for lens JSON and analysis. Use
            None to construct the lens in memory.
        design_wavelengths: Sequence in µm. Starter glasses must cover the full band.
        primary_wvln: Reference wavelength in µm. Defaults to the middle entry.
        projection: F-Tan or F-Theta. For F-Theta, imgh = foclen times the
            half field in radians. The full field must be at most 178 degrees.
        pupil_sampling: Default sampler, "random" or "uniform".
        device: Device for the new lens.
        dtype: Floating point precision for generated surfaces and rays.

    Returns:
        lens (GeoLens): The constructed lens with a dummy 2000x2000 sensor.

    Raises:
        ValueError: If both or neither of `foclen` and `imgh` are provided.
        Exception: If a lens element spec or surface type is not supported.
    """
    from ..geolens import GeoLens

    # Avoid mutable default argument.
    if surf_list is None:
        surf_list = [["Spheric", "Spheric"], ["Aperture"], ["Spheric", "Aspheric"]]

    # Resolve foclen / imgh
    half_fov = np.deg2rad(fov / 2)
    projection = normalize_projection(projection)
    if not 0 < fov < 180 or (projection == "ftheta" and fov > 178):
        raise ValueError("Invalid full field for this projection.")
    ratio = image_height_ratio(half_fov, projection)
    if foclen is not None and imgh is not None:
        raise ValueError("Specify exactly one of foclen or imgh, not both.")
    elif foclen is not None:
        imgh = round(foclen * ratio, 2)
    elif imgh is not None:
        foclen = round(imgh / ratio, 4)
    else:
        raise ValueError("Specify exactly one of foclen or imgh.")

    # Compute lens parameters
    aper_r = foclen / fnum / 2
    if thickness is None:
        thickness = foclen + bfl
    d_opt = thickness - bfl

    lens = GeoLens(
        device=device,
        dtype=dtype,
        design_wavelengths=design_wavelengths,
        primary_wvln=primary_wvln,
        projection=projection,
        pupil_sampling=pupil_sampling,
    )
    mat_names = [m for m in COMMON_GLASSES if m in MATERIAL_data]
    if design_wavelengths is not None or primary_wvln is not None:
        waves = (*lens.design_wavelengths, lens.primary_wvln)

        def covers_band(name):
            glass = Material(name)
            return glass.wvln_range is not None and all(
                glass.covers_wavelength(w) for w in waves
            )

        mat_names = [m for m in mat_names if covers_band(m)]
        if not mat_names:
            mat_names = [
                m
                for m in ("f_silica", "caf2", "n-fk5", "n-fk58", "lithosil-q")
                if m in MATERIAL_data and covers_band(m)
            ]
        if not mat_names:
            raise ValueError(f"No starter glass covers the requested band {waves} µm.")
    surfaces = lens.surfaces

    for elem_type in surf_list:
        if elem_type == "Aperture":
            d_next = (torch.rand(1) + 0.5).item()
            surfaces.append(Aperture(r=aper_r, d_next=d_next))

        elif isinstance(elem_type, list):
            if len(elem_type) == 1 and elem_type[0] == "Aperture":
                d_next = (torch.rand(1) + 0.5).item()
                surfaces.append(Aperture(r=aper_r, d_next=d_next))

            elif len(elem_type) == 1 and elem_type[0] == "ThinLens":
                d_next = (torch.rand(1) + 1.0).item()
                surfaces.append(ThinLens(r=aper_r, d_next=d_next))

            elif len(elem_type) in [2, 3]:
                for i, surface_type in enumerate(elem_type):
                    if i == len(elem_type) - 1:
                        mat = "air"
                        d_next = (torch.rand(1) + 0.5).item()
                    else:
                        mat = random.choice(mat_names)
                        d_next = (torch.rand(1) + 1.0).item()

                    surfaces.append(
                        create_surface(surface_type, d_next, aper_r, imgh, mat)
                    )
            else:
                raise Exception("Lens element type not supported yet.")
        else:
            raise Exception("Lens type format not correct.")

    # Normalize optical part total thickness
    d_opt_actual = sum(float(s.d_next) for s in surfaces[:-1])
    for s in surfaces[:-1]:
        s.d_next = s.d_next / d_opt_actual * d_opt
    surfaces[-1].d_next = torch.tensor(bfl)

    # Update surface semi-apertures based on position relative to aperture stop.
    # Surfaces far from the stop need larger radii to pass off-axis rays.
    # r_i = aper_r + |d_i - d_stop| * tan(half_fov)
    d_list = [lens.surf_d(i).item() for i in range(len(surfaces))]
    d_stop = None
    for s, d_i in zip(surfaces, d_list):
        if isinstance(s, Aperture):
            d_stop = d_i
            break
    if d_stop is not None:
        for s, d_i in zip(surfaces, d_list):
            if isinstance(s, Aperture):
                continue
            s.r = aper_r + abs(d_i - d_stop) * float(np.tan(half_fov))

    # Lens sensor (dummy sensor resolution)
    lens = lens.to(lens.device).astype(dtype)
    lens.r_sensor = imgh
    lens.set_sensor_res(sensor_res=(2000, 2000))

    # Lens calculation
    lens.float_enpd = True
    lens.float_foclen = False
    lens.float_rfov = False
    lens.post_computation()

    if save_dir is None:
        return lens

    # Save lens
    os.makedirs(save_dir, exist_ok=True)
    filename = f"starting_point_f{foclen}mm_imgh{imgh}_fnum{fnum}"
    lens.write_lens_json(os.path.join(save_dir, f"{filename}.json"))
    lens.analysis(os.path.join(save_dir, f"{filename}"))

    return lens


def create_surface(surface_type, d_next, aper_r, imgh, mat):
    """Create a surface object based on the surface type.

    Initialize a `Spheric`, `Aspheric`, or `Plane` surface with a small random
    curvature (negative when the following medium is air, positive otherwise).

    Args:
        surface_type (str): Surface type, one of "Spheric", "Aspheric", or "Plane".
        d_next (float): Thickness to the next surface in mm.
        aper_r (float): Initial semi-aperture radius in mm (updated later after thickness normalization).
        imgh (float): Half-diagonal image height in mm. Currently unused by this function.
        mat (str): Material name of the medium following the surface ("air" or a glass name).

    Returns:
        surface (Surface): The created surface object.

    Raises:
        Exception: If `surface_type` is not supported.
    """
    if mat == "air":
        c = -float(np.random.rand()) * 0.001
    else:
        c = float(np.random.rand()) * 0.001
    # Use aper_r as initial radius; will be updated after thickness normalization
    r = aper_r

    if surface_type == "Spheric":
        return Spheric(r=r, d_next=d_next, c=c, mat2=mat)

    elif surface_type == "Aspheric":
        ai = np.random.randn(8).astype(np.float32) * 1e-24
        k = float(np.random.rand()) * 1e-6
        return Aspheric(r=r, d_next=d_next, c=c, ai=ai, k=k, mat2=mat)

    elif surface_type == "Plane":
        return Plane(r=r, d_next=d_next, mat2=mat)

    else:
        raise Exception("Surface type not supported yet.")
