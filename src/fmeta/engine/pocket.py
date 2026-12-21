"""Ligand-free metadynamics on a pair of binding-pocket observables.

The input holo pose defines the pocket. Principal axes are used only once to choose
two pairs of opposing groups for widths. Those CVs are distances between equal-weight Cα
centroids, so rigid translation and rotation do not affect the bias. No ligand, fixed
spatial reference, wall or per-step alignment is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np
import openmm as mm

from .adaptive_pocket import ContactsWaterCV, TorsionRgCV, map_atoms
from .bias import GridBias
from .grid import BiasGrid, BiasSettings


def _indices(group: Sequence[int]) -> tuple[int, ...]:
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) or i < 0 for i in group):
        raise ValueError("pocket groups require nonnegative Cα atom indices")
    atoms = tuple(sorted(int(i) for i in group))
    if not atoms or len(set(atoms)) != len(atoms):
        raise ValueError("each pocket group needs one or more distinct Cα atoms")
    return atoms


def _split_axes(xyz: np.ndarray, atoms: tuple[int, ...]) -> list:
    centered = xyz - xyz.mean(axis=0)
    _, widths, axes = np.linalg.svd(centered, full_matrices=False)
    if (len(atoms) < 3 or widths[1] <= 1e-8 or np.any(np.isclose(widths[:2], widths[1:]))):
        raise ValueError("pocket Cα positions do not define two unique principal axes; supply four explicit groups")
    groups = []
    for axis in axes[:2]:
        projection = centered @ axis
        # Fix the arbitrary SVD sign by atom order. Points on the splitting plane
        # always join the positive group, also under a rigid rotation of the input.
        projection[np.abs(projection) < 1e-12] = 0.0
        if projection[np.flatnonzero(projection)[0]] < 0:
            projection *= -1
        groups.extend([np.asarray(atoms)[projection < 0], np.asarray(atoms)[projection >= 0]])
    return groups


def _distances(groups: tuple, positions: np.ndarray) -> tuple[float, float]:
    a, b, c, d = (positions[list(group)].mean(axis=0) for group in groups)
    return float(np.linalg.norm(a - b)), float(np.linalg.norm(c - d))


@dataclass(frozen=True)
class PocketCV:
    """The two opposing pairs of Cα groups and their initial distances in nm."""

    groups: tuple[tuple[int, ...], ...]
    reference_nm: tuple[float, float]
    kind = "widths"
    fields = ("d1", "d2")
    water_oxygens = ()

    @property
    def reference(self):
        return self.reference_nm

    def __post_init__(self):
        if len(self.groups) != 4:
            raise ValueError("two pocket widths require four Cα groups")
        a, b, c, d = self.groups
        if not set(a).isdisjoint(b) or not set(c).isdisjoint(d):
            raise ValueError("opposing pocket groups must be disjoint")
        if {a, b} == {c, d}:
            raise ValueError("pocket distances use the same group pair twice; supply four explicit groups")
        if len(self.reference_nm) != 2 or not all(np.isfinite(x) and x > 0 for x in self.reference_nm):
            raise ValueError("the two initial pocket widths must be positive and finite")

    @classmethod
    def from_positions(cls, positions: np.ndarray, ca_atoms: Sequence[int],
                       groups: Optional[Sequence[Sequence[int]]] = None) -> "PocketCV":
        """Freeze group membership in the prepared system's atom order. Coordinates are in nm."""
        atoms = _indices(ca_atoms)
        positions = np.asarray(positions, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3 or atoms[-1] >= len(positions):
            raise ValueError("pocket Cα indices must correspond to atoms in the system")
        coords = positions[list(atoms)]
        if not np.isfinite(coords).all():
            raise ValueError("pocket Cα coordinates must be finite")
        if groups is None:
            groups = _split_axes(coords, atoms)
        if len(groups) != 4:
            raise ValueError("two pocket widths require four Cα groups")
        frozen = tuple(_indices(group) for group in groups)
        if not set(atoms).issuperset(i for group in frozen for i in group):
            raise ValueError("pocket groups must contain only the selected Cα atoms")
        return cls(frozen, _distances(frozen, positions))

    def distances(self, positions: np.ndarray) -> tuple[float, float]:
        """Evaluate the widths on whole protein coordinates in nm."""
        return _distances(self.groups, np.asarray(positions, dtype=float))

    def evaluate(self, positions, box=None):
        return self.distances(positions)

    def remap(self, saved_atoms):
        return replace(self, groups=tuple(map_atoms(saved_atoms, group) for group in self.groups))

    def to_dict(self) -> dict:
        return dict(groups=[list(group) for group in self.groups], reference_nm=list(self.reference_nm))

    @classmethod
    def from_dict(cls, data: dict) -> "PocketCV":
        return cls(tuple(_indices(group) for group in data["groups"]), tuple(data["reference_nm"]))

    def grid(self, settings: BiasSettings) -> BiasGrid:
        """Both axes start at zero by default. No axis is a funnel radius."""
        d1, d2 = self.reference_nm
        low = settings.s_min if settings.s_min is not None else 0.0
        high = settings.s_max if settings.s_max is not None else 2.0 * d1 + settings.grid_margin
        top = settings.rho_max if settings.rho_max is not None else 2.0 * d2 + settings.grid_margin
        if not (0 <= low < d1 < high and 0 < d2 < top):
            raise ValueError("the bias grid must contain both initial pocket widths")
        return BiasGrid.from_bounds(low, high, top, replace(settings, reflect=False))


Pocket = PocketCV | ContactsWaterCV | TorsionRgCV


def pocket_from_dict(data: dict) -> Pocket:
    """Load a frozen CV pair, including the original untagged width metadata."""
    kind = data.get("kind", "widths")
    if kind == "widths":
        return PocketCV.from_dict(data)
    if kind == "contacts-water":
        return ContactsWaterCV.from_dict(data)
    if kind == "torsion-rg":
        return TorsionRgCV.from_dict(data)
    raise ValueError(f"unknown pocket CV pair: {kind}")


def build_pocket_cv(kind, topology, positions, box, ca_atoms, water_oxygens=(), groups=None) -> Pocket:
    """Freeze the atom identities once, after the final solvation and membrane steps."""
    if kind == "widths":
        return PocketCV.from_positions(positions, ca_atoms, groups)
    if groups is not None:
        raise ValueError("input.pocket_groups can only be used with pocket widths")
    ca = _indices(ca_atoms)
    if kind == "contacts-water":
        return ContactsWaterCV.from_structure(topology, positions, box, ca, water_oxygens)
    if kind == "torsion-rg":
        return TorsionRgCV.from_structure(topology, positions, ca)
    raise ValueError(f"unknown pocket CV pair: {kind}")


class PocketBias(GridBias):
    """Well-tempered metadynamics on two pocket observables, using the shared spline engine."""

    def __init__(self, system: mm.System, pocket: Pocket, settings: BiasSettings,
                 grid: Optional[BiasGrid] = None, platform: str = "Reference"):
        self.pocket = pocket
        self.fields = pocket.fields
        self._n_atoms = system.getNumParticles()
        if settings.bias_factor is None:
            raise ValueError("pocket sampling requires well-tempered metadynamics")
        if grid is None:
            grid = pocket.grid(settings)
        if grid.reflect:
            raise ValueError("a pocket grid cannot mirror hills at the funnel axis")
        super().__init__(system, replace(settings, reflect=False), grid, platform,
                         joint_gpu_force=isinstance(pocket, PocketCV))

    def _cv_force(self, energy: str) -> mm.Force:
        if not isinstance(self.pocket, PocketCV):
            return self.pocket.force(energy, self._n_atoms)
        force = mm.CustomCentroidBondForce(4, f"{energy}; s = distance(g1,g2); rho = distance(g3,g4)")
        for group in self.pocket.groups:
            force.addGroup(group, [1.0] * len(group))
        force.addBond([0, 1, 2, 3], [])
        force.setUsesPeriodicBoundaryConditions(False)
        return force

    def cv_metadata(self) -> dict:
        return {"pocket": self.pocket.to_dict()}
