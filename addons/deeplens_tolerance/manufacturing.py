"""Manufacturing limits and independent optical prescriptions for Monte Carlo."""

import math
from collections.abc import Mapping
from numbers import Integral, Real

import torch

from deeplens import Material
from deeplens.config import WVLN_d
from deeplens.geometric_surface import Aspheric, QTypeFreeform, Spheric
from deeplens.phase_surface import Phase

from .perturbation import _check_spacing, _overlap_pairs

# Limits are half widths, except the clear radius can only decrease.
TOLERANCE_SIGMA_LEVEL = 2.0
TOLERANCE_DEFAULTS = {
    "d_tole": 0.002,
    "center_thick_tole": 0.002,
    "r_tole": 0.0,
    "c_tole": 0.0,
    "k_tole": 0.0,
    "mat2_n_tole": 0.0005,
    "mat2_V_tole": 0.8,
    "decenter_tole": 0.001,
    "tilt_tole": 2.0,
    "element_decenter_tole": 0.001,
    "element_tilt_tole": 2.0,
}


def tolerance_elements(surfaces):
    """Group each glass stack through its exit face, including cemented interfaces."""
    elements = []
    start = None
    for i, face in enumerate(surfaces):
        if face.mat2.name != "air":
            if start is None:
                start = i
        elif start is not None:
            elements.append(list(range(start, i + 1)))
            start = None
    if start is not None:
        elements.append(list(range(start, len(surfaces))))
    return elements


def _limits(values):
    limits = {}
    for key, value in values.items():
        if key not in TOLERANCE_DEFAULTS:
            raise ValueError(f"Unknown tolerance limit {key!r}.")
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{key} must be a finite, nonnegative limit.")
        limits[key] = float(value)
    return limits


def _resolve(params, elements):
    if params is not None and not isinstance(params, Mapping):
        raise ValueError("Expected a mapping of manufacturing limits.")
    params = dict(params or {})
    rows = params.pop("elements", [])
    if not isinstance(rows, (list, tuple)):
        raise ValueError("elements must list per-element overrides.")
    global_limits = TOLERANCE_DEFAULTS | _limits(params)
    starts = {group[0] for group in elements}
    overrides = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Each element override must be a mapping.")
        values = dict(row)
        start = values.pop("surface", None)
        if (
            isinstance(start, bool)
            or not isinstance(start, Integral)
            or start not in starts
        ):
            raise ValueError(f"Surface {start!r} is not an element start.")
        if start in overrides:
            raise ValueError(f"Duplicate element override for surface {start}.")
        overrides[int(start)] = _limits(values)
    return global_limits, overrides


class _GlassSample(Material):
    """A melt with an additive index shift and dispersion scaled about the d line."""

    def __init__(self, base, like, delta_n, delta_v):
        self.__dict__.update(vars(base))
        self._base = base
        self._delta_n = delta_n
        self._scale = 1 + delta_v / 100
        if self._scale <= 0:
            raise ValueError("An Abbe error must exceed -100%.")
        self.n = base.n + delta_n
        self.V = base.V * self._scale
        if delta_v:
            self._nd = base.ior(like.new_tensor(WVLN_d))

    def ior(self, wvln):
        n = self._base.ior(wvln)
        if self._scale != 1:
            n = self._nd + (n - self._nd) / self._scale
        return n + self._delta_n

    def get_name(self):
        raise ValueError("Retain the melt errors separately from the nominal glass.")


def _move(case, indices, values, vertices):
    """Apply local-frame tilts about x then y, pivoting at the front vertex."""
    dx = values["dx"]
    dy = values["dy"]
    tx, ty = (math.radians(values[key] / 60) for key in ("tx", "ty"))
    if tx or ty:
        sx, cx = math.sin(tx), math.cos(tx)
        sy, cy = math.sin(ty), math.cos(ty)
        pivot = vertices[indices[0]]
        # Columns are the tilted basis expressed in the parent frame.
        rotation = pivot.new_tensor(
            ((cy, 0, sy), (sx * sy, cx, -sx * cy), (-cx * sy, sx, cx * cy))
        )
    for index in indices:
        face = case.surfaces[index]
        if isinstance(face, Phase):
            continue
        face.pos_x.add_(dx)
        face.pos_y.add_(dy)
        if tx or ty:
            if index != indices[0]:
                # Use the small-tilt lateral displacement. Axial thickness
                # and air gap remain independent manufacturing variables.
                dz = vertices[index] - pivot
                face.pos_x.add_(dz * rotation[0, 2])
                face.pos_y.add_(dz * rotation[1, 2])
            previous = face._R_to_global
            face._R_to_global = rotation if previous is None else rotation @ previous
            face._R_to_local = face._R_to_global.T
            face.vec_local.copy_(face._R_to_global[:, 2])


class ManufacturingPlan:
    """Resolve bounded manufacturing errors against a nominal GeoLens.

    Use zero-based `elements` overrides keyed by each glass stack's first
    `surface`. Distances and aperture radii are in mm, curvature in 1/mm,
    tilt in arcminutes and Abbe error in percent. Index and conic limits are
    absolute. The nominal launch geometry, focal lengths and pupils stay
    fixed across cases. Phase surfaces remain nominal.

    `nominal_overlaps` lists any coaxial surface pairs that already cross at
    the declared clear radii. Their optical trials remain comparable, but
    these prescriptions require a separate mechanical clearance assessment.
    An air gap that is zero in the nominal lens, such as a stop seated on a
    lens vertex, is a contact and keeps its nominal length.
    """

    @torch.no_grad()
    def __init__(self, lens, tolerance_params=None):
        if not lens.surfaces:
            raise ValueError("Manufacturing analysis requires a populated lens.")
        self.elements = tolerance_elements(lens.surfaces)
        limits, overrides = _resolve(tolerance_params, self.elements)
        self.nominal = lens.clone()
        self.nominal_overlaps = list(_overlap_pairs(self.nominal))
        gaps = torch.stack([face.d_next for face in self.nominal.surfaces])
        self._vertices = torch.cat([gaps.new_zeros(1), gaps[:-1].cumsum(0)])
        # A symmetric draw on a zero air gap is negative half the time, and
        # every such unit would fail the spacing check as a "defect".
        self._contacts = frozenset(
            i
            for i, face in enumerate(self.nominal.surfaces)
            if face.mat2.name == "air" and float(face.d_next) == 0.0
        )
        self.params = {
            **limits,
            "elements": [dict(surface=i, **row) for i, row in overrides.items()],
        }
        self.surface_limits = [limits] * len(lens.surfaces)
        element_limits = {}
        for indices in self.elements:
            effective = limits | overrides.get(indices[0], {})
            element_limits[tuple(indices)] = effective
            for i in indices:
                self.surface_limits[i] = effective
        for i, face in enumerate(lens.surfaces):
            if isinstance(face, Phase):
                self.surface_limits[i] = None
        terms = []
        applied = set()
        for indices, parameter, key in self._terms():
            limits_for_draw = (
                element_limits[indices]
                if parameter.startswith("element_")
                else self.surface_limits[indices[0]]
            )
            limit = limits_for_draw[key]
            # The sensor policy sets the final spacing, and a contact stays
            # closed. Consume those draws for stream stability without
            # applying them.
            terms.append((indices, parameter, limit))
            fixed_gap = parameter in ("gap", "thickness") and (
                indices[0] == len(lens.surfaces) - 1
                or (parameter == "gap" and indices[0] in self._contacts)
            )
            if limit and not fixed_gap:
                applied.add(key)
        enabled = {
            k for row in (limits, *overrides.values()) for k, v in row.items() if v
        }
        self.terms = tuple(terms)
        self.applied_tolerances = sorted(applied)
        self.ignored_tolerances = sorted(enabled - applied)

    def _terms(self):
        """Map each physical draw to a configured limit in stable order."""
        for i, face in enumerate(self.nominal.surfaces):
            if self.surface_limits[i] is None:
                continue
            glass = face.mat2.name != "air"
            yield (i,), "radius", "r_tole"
            if not glass:
                yield (i,), "gap", "d_tole"
            yield from _motion_terms((i,))
            if glass:
                yield (i,), "thickness", "center_thick_tole"
                yield (i,), "index", "mat2_n_tole"
                yield (i,), "abbe", "mat2_V_tole"
            if isinstance(face, (Spheric, Aspheric, QTypeFreeform)):
                yield (i,), "curvature", "c_tole"
            if isinstance(face, (Aspheric, QTypeFreeform)):
                yield (i,), "conic", "k_tole"
        for group in self.elements:
            if any(self.surface_limits[i] is not None for i in group):
                yield from _motion_terms(tuple(group), element=True)

    def sample(self, rng):
        """Draw one tuple of errors in `terms` order from a local NumPy generator."""
        errors = []
        for indices, key, limit in self.terms:
            if key == "radius":
                draw = max(
                    -self.nominal.surfaces[indices[0]].r, float(rng.uniform(-limit, 0))
                )
            else:
                z = float(rng.normal())
                while abs(z) > TOLERANCE_SIGMA_LEVEL:
                    z = float(rng.normal())
                draw = limit * (z / TOLERANCE_SIGMA_LEVEL)
            errors.append(draw)
        return tuple(errors)

    @torch.no_grad()
    def apply(self, errors):
        """Return an independent case for tracing the nominal launch bundles."""
        case = self.nominal.clone()
        surfaces = [{} for _ in case.surfaces]
        elements = {}
        for (indices, name, _), value in zip(self.terms, errors, strict=True):
            if not math.isfinite(value):
                raise ValueError("Manufacturing errors must be finite.")
            if name.startswith("element_"):
                elements.setdefault(indices, {})[name.removeprefix("element_")] = value
            else:
                surfaces[indices[0]][name] = value
        for i, values in enumerate(surfaces):
            if not values:
                continue
            face = case.surfaces[i]
            face.r = max(0.0, face.r + values["radius"])
            if i + 1 < len(surfaces) and i not in self._contacts:
                face.d_next.add_(values.get("thickness", values.get("gap", 0.0)))
            if values.get("index") or values.get("abbe"):
                face.mat2 = _GlassSample(
                    face.mat2, face.d_next, values["index"], values["abbe"]
                )
            if "curvature" in values:
                face.c.add_(values["curvature"])
            if "conic" in values:
                face.k.add_(values["conic"])
            _move(case, (i,), values, self._vertices)
        for indices, values in elements.items():
            _move(case, indices, values, self._vertices)
        _check_spacing(case, self.nominal_overlaps)
        return case


def _motion_terms(indices, element=False):
    prefix = "element_" if element else ""
    for axis in ("x", "y"):
        yield indices, prefix + "d" + axis, prefix + "decenter_tole"
    for axis in ("x", "y"):
        yield indices, prefix + "t" + axis, prefix + "tilt_tole"
