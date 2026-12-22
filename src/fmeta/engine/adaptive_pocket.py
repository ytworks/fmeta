"""Local observables of the ligand-free pocket.

Only water coordination sees periodic images, within a short smooth cutoff.
Protein observables are evaluated on the whole molecule in the reported coordinates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import combinations

import numpy as np
import openmm as mm

from ..system.imaging import _lattice, _wrap
from ..system.selection import WATER_RESIDUES
from .grid import BiasGrid


def map_atoms(saved, wanted):
    """Map prepared atom indices to an ordered DCD subset."""
    saved = np.asarray(saved)
    indices = np.searchsorted(saved, wanted)
    if (indices >= len(saved)).any() or not np.array_equal(saved[indices], wanted):
        raise ValueError("trajectory subset is missing required pocket atoms or solvent oxygens")
    return tuple(indices.tolist())


def _grid(settings, reference, second_limit):
    lo = settings.s_min if settings.s_min is not None else 0.0
    hi = settings.s_max if settings.s_max is not None else 1.0
    top = settings.rho_max if settings.rho_max is not None else second_limit
    if not (0 <= lo <= reference[0] < hi and 0 <= reference[1] < top):
        raise ValueError("the bias grid must contain both initial pocket CVs")
    return BiasGrid.from_bounds(lo, hi, top, replace(settings, reflect=False))


def _residues(topology, ca_atoms):
    atoms = list(topology.atoms())
    if len(ca_atoms) < 2 or max(ca_atoms) >= len(atoms) or any(atoms[i].name != "CA" for i in ca_atoms):
        raise ValueError("pocket observables need at least two protein Cα atoms")
    return [atoms[i].residue for i in ca_atoms]


@dataclass(frozen=True)
class ContactsWaterCV:
    """Mean non-neighbour contact and smooth water coordination per residue."""

    kind = "contacts-water"
    fields = ("contacts", "water")
    anchors: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]
    water_oxygens: tuple[int, ...]
    reference: tuple[float, float]
    contact_nm: float = 0.8
    water_nm: float = 0.35
    cutoff_nm: float = 0.5

    @classmethod
    def from_structure(cls, topology, positions, box, ca_atoms, water_oxygens):
        residues = _residues(topology, ca_atoms)
        # Cβ is present even in alanine. Use Cα for glycine and Cα-only models.
        anchors = tuple(next((a.index for a in r.atoms() if a.name == "CB"), i)
                        for i, r in zip(ca_atoms, residues, strict=True))
        links = {frozenset((a.residue, b.residue)) for a, b in topology.bonds() if a.residue != b.residue}
        pairs = tuple((anchors[i], anchors[j]) for i, j in combinations(range(len(anchors)), 2)
                      if (residues[i].chain != residues[j].chain or abs(residues[i].index - residues[j].index) > 1)
                      and frozenset((residues[i], residues[j])) not in links)
        if not pairs:
            raise ValueError("contacts-water needs non-neighbouring, noncovalent pocket residue pairs")
        oxygen = tuple(a.index for a in topology.atoms() if a.residue.name.upper() in WATER_RESIDUES
                       and a.element and a.element.symbol == "O")
        if not oxygen or (len(water_oxygens) and tuple(sorted(water_oxygens)) != oxygen):
            raise ValueError("contacts-water needs all solvent water oxygens")
        cv = cls(anchors, pairs, oxygen, (0.0, 0.0))
        return replace(cv, reference=cv.evaluate(positions, box))

    def to_dict(self):
        return dict(asdict(self), kind=self.kind, anchors=list(self.anchors), pairs=[list(p) for p in self.pairs],
                    water_oxygens=list(self.water_oxygens), reference=list(self.reference))

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(data["anchors"]), tuple(map(tuple, data["pairs"])), tuple(data["water_oxygens"]),
                   tuple(data["reference"]), data["contact_nm"], data["water_nm"], data["cutoff_nm"])

    def remap(self, saved_atoms):
        return replace(self, anchors=map_atoms(saved_atoms, self.anchors),
                       pairs=tuple(map_atoms(saved_atoms, p) for p in self.pairs),
                       water_oxygens=map_atoms(saved_atoms, self.water_oxygens))

    def grid(self, settings):
        return _grid(settings, self.reference, max(12.0, 2 * self.reference[1] + settings.grid_margin))

    def force(self, variable, n_atoms):
        if variable == "s":
            contacts = mm.CustomBondForce(f"1/({len(self.pairs)}*(1+(r/{self.contact_nm})^6))")
            for i, j in self.pairs:
                contacts.addBond(i, j, [])
            contacts.setUsesPeriodicBoundaryConditions(False)
            return contacts
        # Use an interaction group, never bonds to water: molecules must be free to
        # exchange images. This force lives in the CustomCVForce's inner context.
        water = mm.CustomNonbondedForce(f"1/({len(self.anchors)}*(1+(r/{self.water_nm})^6))")
        for _ in range(n_atoms):
            water.addParticle([])
        water.addInteractionGroup(set(self.anchors), set(self.water_oxygens))
        water.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        water.setCutoffDistance(self.cutoff_nm)
        water.setUseSwitchingFunction(True)
        water.setSwitchingDistance(self.water_nm)
        water.setUseLongRangeCorrection(False)
        return water

    def evaluate(self, positions, box=None):
        if box is None:
            raise ValueError("contacts-water requires periodic box vectors")
        lattice = _lattice(box)
        half = np.diag(lattice).min() / 2
        if not half > self.cutoff_nm:
            raise ValueError("water coordination cutoff must be shorter than half each periodic box width")
        xyz = np.asarray(positions)
        i, j = np.asarray(self.pairs).T
        distance = np.linalg.norm(xyz[i] - xyz[j], axis=1)
        contacts = float(np.mean(1 / (1 + (distance / self.contact_nm) ** 6)))

        anchors = xyz[list(self.anchors)]
        oxygens = xyz[list(self.water_oxygens)]
        # When the entire shell fits inside a minimum-image neighbourhood, first
        # discard distant waters once per pocket instead of once per anchor.
        centre = anchors.mean(axis=0)
        radius = np.linalg.norm(anchors - centre, axis=1).max() + self.cutoff_nm
        if radius < half:
            local = _wrap(oxygens - centre, lattice)
            local = local[np.sum(local**2, axis=1) <= radius**2]
            delta = (local[:, None] - (anchors - centre)).reshape(-1, 3)
        else:
            delta = _wrap((oxygens[:, None] - anchors).reshape(-1, 3), lattice)
        r = np.linalg.norm(delta, axis=1)
        r = r[r < self.cutoff_nm]
        # Same C2-continuous quintic switching function as CustomNonbondedForce.
        t = np.maximum(0.0, (r - self.water_nm) / (self.cutoff_nm - self.water_nm))
        switch = 1 - 10 * t**3 + 15 * t**4 - 6 * t**5
        water = np.sum(switch / (1 + (r / self.water_nm)**6)) / len(anchors)
        return contacts, float(water)


def _angles(positions, torsions):
    """Signed dihedrals in the OpenMM torsion convention."""
    a, b, c, d = np.asarray(positions)[np.asarray(torsions).T]
    u = c - b
    normal1, normal2 = np.cross(b - a, u), np.cross(u, d - c)
    x = np.sum(normal1 * normal2, axis=1)
    y = np.linalg.norm(u, axis=1) * np.sum(normal1 * (d - c), axis=1)
    if np.any(np.hypot(x, y) < 1e-15):
        raise ValueError("degenerate pocket chi1 torsion")
    return np.arctan2(y, x)


@dataclass(frozen=True)
class TorsionRgCV:
    """Circular deviation of side-chain chi1 angles and pocket Cα gyration radius."""

    kind = "torsion-rg"
    fields = ("chi1", "rg")
    water_oxygens = ()
    ca_atoms: tuple[int, ...]
    torsions: tuple[tuple[int, int, int, int], ...]
    angles_rad: tuple[float, ...]
    reference: tuple[float, float]

    @classmethod
    def from_structure(cls, topology, positions, ca_atoms):
        torsions = []
        for residue in _residues(topology, ca_atoms):
            if residue.name == "PRO":     # cyclic side chain
                continue
            atoms = {a.name: a.index for a in residue.atoms()}
            gamma = next((name for name in ("CG", "CG1", "OG", "OG1", "SG") if name in atoms), None)
            if gamma and {"N", "CA", "CB"} <= atoms.keys():
                torsions.append((atoms["N"], atoms["CA"], atoms["CB"], atoms[gamma]))
        if not torsions:
            raise ValueError("torsion-rg requires at least one pocket residue with a side-chain chi1 torsion")
        angles = tuple(_angles(positions, torsions).tolist())
        cv = cls(ca_atoms, tuple(torsions), angles, (0.0, 0.0))
        return replace(cv, reference=cv.evaluate(positions))

    def to_dict(self):
        return dict(kind=self.kind, ca_atoms=list(self.ca_atoms), torsions=[list(t) for t in self.torsions],
                    angles_rad=list(self.angles_rad), reference=list(self.reference))

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(data["ca_atoms"]), tuple(map(tuple, data["torsions"])), tuple(data["angles_rad"]),
                   tuple(data["reference"]))

    def remap(self, saved_atoms):
        return replace(self, ca_atoms=map_atoms(saved_atoms, self.ca_atoms),
                       torsions=tuple(map_atoms(saved_atoms, t) for t in self.torsions))

    def grid(self, settings):
        return _grid(settings, self.reference, 2 * self.reference[1] + settings.grid_margin)

    def force(self, variable, n_atoms):
        if variable == "s":
            torsion = mm.CustomTorsionForce(f"(1-cos(theta-theta0))/{2 * len(self.torsions)}")
            torsion.addPerTorsionParameter("theta0")
            for indices, angle in zip(self.torsions, self.angles_rad, strict=True):
                torsion.addTorsion(*indices, [angle])
            torsion.setUsesPeriodicBoundaryConditions(False)
            return torsion
        n = len(self.ca_atoms)
        terms = "+".join(f"({axis}{i}-{axis}1)^2" for i in range(2, n + 2) for axis in "xyz")
        radius = mm.CustomCentroidBondForce(n + 1, f"sqrt(({terms})/{n})")
        radius.addGroup(self.ca_atoms, [1.0] * n)
        for atom in self.ca_atoms:
            radius.addGroup([atom], [1.0])
        radius.addBond(list(range(n + 1)), [])
        radius.setUsesPeriodicBoundaryConditions(False)
        return radius

    def evaluate(self, positions, box=None):
        angles = _angles(positions, self.torsions)
        chi = np.mean((1 - np.cos(angles - self.angles_rad)) / 2)
        ca = np.asarray(positions)[list(self.ca_atoms)]
        return float(chi), float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0))**2, axis=1))))
