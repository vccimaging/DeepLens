"""Flat plane surface with a circular (or square) aperture. Working as IR filter, lens cover glass or DOE base."""

import torch

from .base_surface import Surface


class Plane(Surface):
    """Flat plane surface with zero sag.

    Models a planar optical element such as an IR filter, lens cover glass, or
    DOE base substrate. The aperture is circular by default, or square when
    `is_square` is set. `Aperture`, `Mirror`, and `ThinLens` inherit from this
    class.

    Attributes:
        r (float): Aperture radius [mm]. For a square aperture this is the
            circumscribed-circle radius (half-diagonal).
        d_next (torch.Tensor): Axial thickness to the next vertex [mm].
        mat2 (Material): Material on the transmission side of the surface.
        is_square (bool): Whether the aperture is square rather than circular.
        w (float): Square-aperture width [mm], present only when `is_square`.
        h (float): Square-aperture height [mm], present only when `is_square`.
    """

    def __init__(
        self,
        r,
        d_next,
        mat2,
        pos_xy=[0.0, 0.0],
        vec_local=[0.0, 0.0, 1.0],
        is_square=False,
        device="cpu",
    ):
        """Initialize a flat plane surface.

        Args:
            r (float): Aperture radius [mm]. For a square aperture this is the
                circumscribed-circle radius (half-diagonal), so the side length
                is $r\\sqrt{2}$.
            d_next (float): Axial thickness to the next vertex [mm].
            mat2 (str or Material): Material on the transmission side
                (e.g. `"N-BK7"`, `"air"`).
            pos_xy (list[float], optional): Lateral offset $[x, y]$ [mm].
                Defaults to [0.0, 0.0].
            vec_local (list[float], optional): Local normal direction.
                Defaults to [0.0, 0.0, 1.0] (on-axis).
            is_square (bool, optional): Use a square aperture. Defaults to False.
            device (str, optional): Compute device. Defaults to "cpu".
        """
        Surface.__init__(
            self,
            r=r,
            d_next=d_next,
            mat2=mat2,
            pos_xy=pos_xy,
            vec_local=vec_local,
            is_square=is_square,
            device=device,
        )

    @classmethod
    def init_from_dict(cls, surf_dict):
        """Construct a Plane from a serialized surface dict.

        Args:
            surf_dict (dict): Surface parameters with keys "r" (radius [mm]),
                "d_next" (thickness [mm]), and "mat2" (transmission material).
                Legacy prescriptions may provide the aperture extent as "l".

        Returns:
            plane (Plane): The reconstructed plane surface.
        """
        radius = surf_dict.get("r", surf_dict.get("l"))
        if radius is None:
            raise KeyError("Plane surface requires 'r' (or legacy 'l').")
        return cls(
            r=radius,
            d_next=surf_dict["d_next"],
            mat2=surf_dict["mat2"],
            is_square=surf_dict.get("is_square", False),
            pos_xy=surf_dict.get("pos_xy", [0.0, 0.0]),
            vec_local=surf_dict.get("vec_local", [0.0, 0.0, 1.0]),
            device=surf_dict.get("device", "cpu"),
        )

    def intersect(self, ray, n=1.0):
        """Solve the ray-plane intersection in local coordinates and update the ray.

        Uses the closed-form solution $t = -o_z / d_z$ (the plane lies at $z = 0$
        in local coordinates), unlike the base surface which uses Newton's method.
        Rays falling outside the aperture, or already invalid, keep their original
        origin and are marked invalid. For coherent rays the optical path length is
        advanced by $n\\,t$.

        Args:
            ray (Ray): Incident ray bundle in local coordinates, with origin `o`
                and direction `d` of shape (..., 3).
            n (float, optional): Refractive index of the incident medium, used to
                accumulate optical path length for coherent rays. Defaults to 1.0.

        Returns:
            ray (Ray): The same ray with `o`, `is_valid`, and (if coherent) `opl`
                updated in place.
        """
        # Solve intersection
        t = (0.0 - ray.o[..., 2]) / ray.d[..., 2]
        new_o = ray.o + t.unsqueeze(-1) * ray.d

        # Aperture mask
        if self.is_square:
            valid = (
                (torch.abs(new_o[..., 0]) < self.w / 2)
                & (torch.abs(new_o[..., 1]) < self.h / 2)
                & (ray.is_valid > 0)
            )
        else:
            valid = (new_o[..., 0] ** 2 + new_o[..., 1] ** 2 < self.r**2) & (
                ray.is_valid > 0
            )

        # Update rays
        new_o = ray.o + ray.d * t.unsqueeze(-1)
        ray.o = torch.where(valid.unsqueeze(-1), new_o, ray.o)
        ray.is_valid = ray.is_valid * valid

        if ray.is_coherent:
            ray.opl = torch.where(
                valid.unsqueeze(-1), ray.opl + n * t.unsqueeze(-1), ray.opl
            )

        return ray

    def normal_vec(self, ray):
        """Return the plane normal at the intersection points in local coordinates.

        The plane normal is constant $(0, 0, \\pm 1)$ and is flipped so that it
        points back toward the side the light comes from (against the ray's
        z-direction).

        Args:
            ray (Ray): Ray bundle with direction `d` of shape (..., 3).

        Returns:
            normal_vec (torch.Tensor): Unit normal vectors of shape (..., 3).
        """
        normal_vec = torch.zeros_like(ray.d)
        normal_vec[..., 2] = -1

        is_forward = ray.d[..., 2].unsqueeze(-1) > 0
        normal_vec = torch.where(is_forward, normal_vec, -normal_vec)
        return normal_vec

    def _sag(self, x, y):
        """Return the surface sag, which is identically zero for a flat plane.

        Args:
            x (torch.Tensor): Local x-coordinates [mm].
            y (torch.Tensor): Local y-coordinates [mm].

        Returns:
            sag (torch.Tensor): Zeros with the same shape as `x` [mm].
        """
        return torch.zeros_like(x)

    def _dfdxy(self, x, y):
        """Return the first-order sag derivatives, both zero for a flat plane.

        Args:
            x (torch.Tensor): Local x-coordinates [mm].
            y (torch.Tensor): Local y-coordinates [mm].

        Returns:
            dfdx (torch.Tensor): Zeros with the same shape as `x` [1].
            dfdy (torch.Tensor): Zeros with the same shape as `x` [1].
        """
        return torch.zeros_like(x), torch.zeros_like(x)

    def _d2fdxy(self, x, y):
        """Return the second-order sag derivatives, all zero for a flat plane.

        Args:
            x (torch.Tensor): Local x-coordinates [mm].
            y (torch.Tensor): Local y-coordinates [mm].

        Returns:
            d2fdx2 (torch.Tensor): Zeros with the same shape as `x` [1/mm].
            d2fdxdy (torch.Tensor): Zeros with the same shape as `x` [1/mm].
            d2fdy2 (torch.Tensor): Zeros with the same shape as `x` [1/mm].
        """
        return torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)

    # =========================================
    # Optimization
    # =========================================
    def get_optimizer_params(self, lrs=[1e-4], optim_mat=False):
        """Enable gradients on `d_next` and return optimizer parameter groups.

        Args:
            lrs (list[float], optional): Learning rates; `lrs[0]` is applied to
                `d_next`. Defaults to [1e-4].
            optim_mat (bool, optional): If True, also append the material's
                optimizer parameters (skipped when the material is air).
                Defaults to False.

        Returns:
            params (list[dict]): Optimizer parameter groups, each a dict with
                "params" and "lr" keys.
        """
        params = []

        # Optimize sequential thickness.
        self.d_next.requires_grad_(True)
        params.append({"params": [self.d_next], "lr": lrs[0]})

        # Optimize material parameters
        if optim_mat and self.mat2.get_name() != "air":
            params += self.mat2.get_optimizer_params()

        return params

    # =========================================
    # IO
    # =========================================
    def surf_dict(self):
        """Serialize the plane surface to a dict for saving.

        Returns:
            surf_dict (dict): Surface parameters with keys "type", "r" (radius
                [mm]), "d_next" (thickness [mm], rounded), "is_square", and
                "mat2" (material name).
        """
        surf_dict = {
            "type": "Plane",
            "r": self.r,
            "d_next": self.d_next.item(),
            "pos_xy": [self.pos_x.item(), self.pos_y.item()],
            "vec_local": self.vec_local.tolist(),
            "is_square": self.is_square,
            "mat2": self.mat2.get_name(),
            "(mat2_n)": round(float(self.mat2.n), 4),
            "(mat2_V)": round(float(self.mat2.V), 4),
        }

        return surf_dict

    def zmx_str(self, surf_idx, d_next):
        """Format the plane as a Zemax STANDARD surface block with zero curvature.

        Args:
            surf_idx (int): Surface index in the Zemax file.
            d_next (torch.Tensor): Axial distance to the next surface [mm],
                scalar tensor.

        Returns:
            zmx_str (str): Multi-line Zemax surface description.

        Raises:
            NotImplementedError: For a subclass that is not a flat refracting
                surface (e.g. `Mirror` or `ThinLens`); `Aperture` overrides it.
        """
        if type(self) is not Plane:
            return super().zmx_str(surf_idx, d_next)

        glas_str = ""
        if self.mat2.get_name() != "air":
            glas_str = f"    GLAS {self.mat2.zmx_glass()}\n"
        zmx_str = f"""SURF {surf_idx}
    TYPE STANDARD
    CURV 0.0
    DISZ {d_next.item()}
{glas_str}{self._zmx_aperture(surf_idx)}
"""
        return zmx_str
