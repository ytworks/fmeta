"""Build the simulation system: complex, funnel, then solvent or membrane.

The funnel is placed on the dry complex first, because the periodic box has to
be sized from it: the unbound end of the funnel must sit in bulk, clear of the
periodic images, and up to the upper wall the ligand must stay nearer to its own
protein than to any periodic copy of it.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from scipy.spatial import cKDTree

from ..engine.backend import BOX_CUTOFFS
from ..engine.platform import platform_defaults
from ..funnel.autodetect import AutoFunnelSettings, auto_funnel
from ..funnel.forces import add_funnel_restraint
from ..funnel.geometry import Funnel, funnel_frame
from ..funnel.obstacles import MembraneSlab
from ..funnel.validate import (
    UNBOUND_WINDOW,
    FunnelReport,
    funnel_points,
    ligand_radius,
    required_image_distance,
    validate_funnel,
)
from .imaging import make_whole
from .inputs import complete_hydrogens, ensure_ligand_hydrogens, read_ligand, read_protein
from .ligand import register_ligand
from .orientation import fit_membrane, orient
from .protein import model_states
from .selection import PROTEIN_RESIDUES, WATER_RESIDUES, Selection, classify

log = logging.getLogger(__name__)

# lipids for which a default temperature well above the gel transition matters
GEL_TRANSITION_K = {"DPPC": 314.0, "DMPC": 297.0, "DLPE": 303.0}


@dataclass
class SystemSettings:
    forcefields: Sequence[str] = ("amber14-all.xml", "amber14/tip3p.xml")
    water_model: str = "tip3p"
    ligand_method: str = "openff"            # "openff", "gaff" or "xml"
    ligand_forcefield: Optional[str] = None  # None: ligand.DEFAULT_FORCEFIELD (the pinned one of the method)
    ligand_charge_method: Optional[str] = None   # None: the charges the force field prescribes (AM1-BCC
                                             # for both pins); or a method of the OpenFF toolkit
    fix_protein: Optional[bool] = None       # repair with PDBFixer (missing atoms, non-standard
                                             # residues); None: whenever PDBFixer is installed
    keep_hetero: Sequence[str] = ()          # non-protein residue names to keep (need force-field files)
    ligand_xml: Sequence[str] = ()           # ffxml file(s) holding the ligand template
    ligand_resname: str = "LIG"
    keep_water: bool = False                 # keep waters present in the protein file
    add_hydrogens: bool = True               # complete the protein's hydrogens with the force field
    ph: float = 7.0
    ionic_strength: float = 0.15             # mol/L
    padding: float = 1.2                     # nm of solvent around the solute (lipid in XY for membranes)
    box_shape: str = "dodecahedron"          # or "cube"
    cutoff: float = 1.0                      # nm
    hydrogen_mass: Optional[float] = 1.5     # amu; None disables mass repartitioning
    temperature: float = 300.0
    pressure: float = 1.0                    # bar


@dataclass
class MembraneSettings:
    lipid: str = "POPC"
    center_z: float = 0.0                    # nm, membrane midplane in the input frame
    half_thickness: float = 2.2              # nm, used for funnel placement before the build
    patch: Optional[str] = None              # custom pre-equilibrated patch (PDB) instead of ``lipid``
    # What to do about the protein's orientation (membrane normal must be z):
    #   "check": estimate the membrane plane from the structure and warn if the input disagrees
    #   "auto":  rotate and shift the complex onto the estimated plane
    #   "input": trust the input as it is
    orient: str = "check"


@dataclass
class Prepared:
    topology: app.Topology
    system: mm.System
    positions: np.ndarray                    # nm
    funnel: Optional[Funnel]
    selection: Selection
    report: FunnelReport
    restraint_group: Optional[int]
    membrane: bool
    settings: SystemSettings = field(repr=False, default=None)
    meta: dict = field(repr=False, default_factory=dict)

    @property
    def box_vectors(self) -> np.ndarray:
        return np.array(self.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))


# ---- geometry helpers ------------------------------------------------------

def soluble_image_distance(funnel: Funnel, positions: np.ndarray, solute: np.ndarray,
                           cutoff: float, padding: float) -> float:
    """Periodic image distance for a freely tumbling solute.

    Three requirements, each independent of the solute's orientation:
    solvent padding around its bounding sphere; an unbound ligand that stays a
    cutoff (plus 0.5 nm) away from the next image; and a ligand that is nearer to
    its own protein than to any periodic copy, up to the upper wall
    (``required_image_distance``). 3% is added for NPT volume changes.
    """
    coords = positions[solute]
    centre = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
    r_solute = float(np.linalg.norm(coords - centre, axis=1).max())
    window = np.linspace(funnel.upper - UNBOUND_WINDOW, funnel.upper + 0.2, 6)
    reach = float(np.linalg.norm(funnel_points(funnel, positions, window) - centre, axis=1).max())
    reach += ligand_radius(funnel, positions)
    distance = max(2.0 * (r_solute + padding), reach + r_solute + cutoff + 0.5,
                   required_image_distance(funnel))
    return 1.03 * distance


def box_vectors(distance: float, shape: str):
    """Lattice vectors (nm) with nearest-image distance ``distance``."""
    if shape == "cube":
        rows = [[distance, 0, 0], [0, distance, 0], [0, 0, distance]]
    elif shape == "dodecahedron":
        rows = [[distance, 0, 0], [0, distance, 0],
                [0.5 * distance, 0.5 * distance, np.sqrt(0.5) * distance]]
    else:
        raise ValueError(f"unknown box shape {shape!r}")
    return [mm.Vec3(*row) * unit.nanometer for row in rows]


# The height a freshly built bilayer system needs on top of the rule, for NPT. The solvent is
# placed less dense than it becomes, and with the bilayer holding x and y the whole change goes
# into z: the first real build (A2A in 484 POPC, 210 892 atoms) lost 3.5% of its height in 1 ns
# while x and y changed by 0.2%, and the height the funnel needs grew by 1.2% as its axis moved
# with the protein. With the 3% of a water box that system failed the box rule (FM-D15).
MEMBRANE_NPT_ALLOWANCE = 1.08


def membrane_box_z(funnel: Funnel, positions: np.ndarray, solute: np.ndarray,
                   cutoff: float, padding: float) -> float:
    """Box height for a membrane system.

    The solute does not tumble, so only z matters: the unbound ligand must stay
    a cutoff (plus 0.5 nm) from the periodic image above or below, the ligand
    must stay nearer to its own protein than to the copy above or below (the
    z component of the ligand-anchor vector under half the box), and the solute
    needs ordinary solvent padding. ``MEMBRANE_NPT_ALLOWANCE`` is added for NPT.
    """
    coords = positions[solute]
    z_min, z_max = float(coords[:, 2].min()), float(coords[:, 2].max())
    window = np.linspace(funnel.upper - UNBOUND_WINDOW, funnel.upper + 0.2, 6)
    points = funnel_points(funnel, positions, window)
    r_lig = ligand_radius(funnel, positions)
    top, bottom = float(points[:, 2].max()) + r_lig, float(points[:, 2].min()) - r_lig
    span = max(z_max, top) - min(z_min, bottom)
    images = span + cutoff + 0.5
    _, axis, _ = funnel_frame(funnel, positions)
    reach_z = abs(axis[2]) * (funnel.upper + 0.3) + funnel.max_radius
    return MEMBRANE_NPT_ALLOWANCE * max(images, 2.0 * (reach_z + 0.3), (z_max - z_min) + 2.0 * padding)


def remap_atoms(old_positions: np.ndarray, new_positions: np.ndarray,
                atoms: Sequence[int]) -> list[int]:
    """Find, in a rebuilt structure, the atoms that sit where ``atoms`` were.
    Solvation and membrane building keep the solute coordinates but may reorder atoms."""
    if len(atoms) == 0:
        return []
    tree = cKDTree(new_positions)
    distance, index = tree.query(old_positions[list(atoms)])
    if distance.max() > 1.0e-3:
        raise RuntimeError("solute atoms moved during system building; cannot map the funnel")
    return [int(i) for i in index]


def kept_atoms(topology: app.Topology, names: Sequence[str], ligand_atoms: Sequence[int]) -> list[int]:
    """Atoms of the non-protein residues of the dry complex that ``system.keep_hetero`` kept
    (a structural ion, a cofactor). The dry complex holds no solvent yet, so a residue of one
    of these names is one that came with the input structure. Amino acids stay protein and
    water stays water (mobile) even when they are named there."""
    wanted = {name.strip().upper() for name in names} - PROTEIN_RESIDUES - WATER_RESIDUES
    ligand = set(int(i) for i in ligand_atoms)
    return [atom.index for residue in topology.residues() if residue.name.strip().upper() in wanted
            for atom in residue.atoms() if atom.index not in ligand]


def remap_funnel(funnel: Funnel, old_positions: np.ndarray, new_positions: np.ndarray) -> Funnel:
    data = funnel.to_dict()
    for name in ("ligand_atoms", "p0_atoms", "p1_atoms"):
        data[name] = remap_atoms(old_positions, new_positions, data[name])
    return Funnel.from_dict(data)


def add_barostat(system: mm.System, temperature: float, pressure: float, membrane: bool,
                 frequency: int = 25, *, seed: int = 0) -> None:
    """Isotropic barostat, or a semi-isotropic tensionless one for membranes."""
    if membrane:
        barostat = mm.MonteCarloMembraneBarostat(
            pressure * unit.bar, 0.0 * unit.bar * unit.nanometer, temperature * unit.kelvin,
            mm.MonteCarloMembraneBarostat.XYIsotropic, mm.MonteCarloMembraneBarostat.ZFree,
            frequency)
    else:
        barostat = mm.MonteCarloBarostat(pressure * unit.bar, temperature * unit.kelvin, frequency)
    if seed:
        barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)


def create_system(forcefield: app.ForceField, topology: app.Topology,
                  settings: SystemSettings) -> mm.System:
    kwargs = dict(nonbondedMethod=app.PME, nonbondedCutoff=settings.cutoff * unit.nanometer,
                  constraints=app.HBonds, rigidWater=True)
    if settings.hydrogen_mass:
        kwargs["hydrogenMass"] = settings.hydrogen_mass * unit.amu
    return forcefield.createSystem(topology, **kwargs)


def ligand_net_charge(system: mm.System, ligand_atoms: Sequence[int]) -> Optional[float]:
    """Sum of the ligand's partial charges (e), or None if the system has no NonbondedForce."""
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            return float(sum(force.getParticleParameters(int(i))[0].value_in_unit(
                unit.elementary_charge) for i in ligand_atoms))
    return None


def _membrane_orientation(topology: app.Topology, positions: np.ndarray,
                          membrane: MembraneSettings):
    """Check or set the orientation of the complex relative to the membrane.

    Returns the (possibly transformed) positions and ``(status, message, info)``
    for the report, or ``None`` when the input is to be trusted as it is.
    """
    if membrane.orient == "input":
        return positions, None
    if membrane.orient not in ("check", "auto"):
        raise ValueError(f"membrane.orient must be 'check', 'auto' or 'input', not {membrane.orient!r}")
    try:
        fit = fit_membrane(topology, positions)
    except ValueError:
        fit = None
    if fit is None or not fit.confident:
        detail = "too few residues" if fit is None else (
            f"best correlation {fit.score:.2f}, {fit.contrast:.1f} sigma above shuffled sequences")
        if membrane.orient == "auto":
            raise ValueError(
                "could not find a hydrophobic belt to orient the protein by (" + detail + "); "
                "supply a structure that is already oriented (e.g. from the OPM database) "
                "and set membrane.orient to 'input'")
        # Not "ok": nothing was checked, and a wrong orientation puts the bilayer through the
        # protein without any later step noticing (FM-D15).
        return positions, ("warning", "the orientation of the input could not be checked: no "
                           "clear hydrophobic belt found (" + detail + "). The input is taken "
                           "as given; use an OPM-oriented structure, and set membrane.orient: "
                           "input once the orientation is known to be right", {"confident": False})
    info = dict(confident=True, score=fit.score, contrast=fit.contrast)
    if membrane.orient == "auto":
        new, rotation, translation = orient(positions, fit, membrane.center_z)
        info.update(rotation=rotation.tolist(), translation=translation.tolist(),
                    tilt_corrected_deg=fit.tilt(), offset_corrected_nm=fit.offset(membrane.center_z))
        return new, ("ok", f"complex re-oriented onto the fitted membrane plane (was tilted "
                     f"{fit.tilt():.0f} deg, midplane {fit.offset(membrane.center_z):+.1f} nm off); "
                     "prepared coordinates are in the new frame", info)
    tilt, offset = fit.tilt(), fit.offset(membrane.center_z)
    info.update(tilt_deg=tilt, offset_nm=offset)
    if tilt > 25.0 or abs(offset) > 1.0:
        return positions, ("warning",
                           f"the hydrophobic belt of the protein is tilted {tilt:.0f} deg from z "
                           f"and centred {offset:+.1f} nm from the membrane midplane: the input "
                           "does not look oriented. Use membrane.orient: auto or an "
                           "OPM-oriented structure", info)
    return positions, ("ok", f"input orientation agrees with the protein's hydrophobic belt "
                       f"(tilt {tilt:.0f} deg, midplane {offset:+.1f} nm)", info)


def _built_report(placement: FunnelReport, built: FunnelReport) -> FunnelReport:
    """Report for the finished system: how the funnel was placed (from the dry
    complex) followed by the geometric checks on the built system."""
    kept = [c for c in placement.checks
            if c.name in ("protein_input", "ligand_input", "pose_contact", "orientation",
                          "ligand_charge", "exit", "channel", "axis")]
    return FunnelReport(kept + built.checks, {**placement.info, **built.info})


# ---- the build -------------------------------------------------------------

def build_complex(protein, ligand, forcefield: app.ForceField, settings: SystemSettings,
                  scratch_dir=None) -> tuple[app.Modeller, list[int], list[str], dict]:
    """Dry protein-ligand complex from a protein file and a posed ligand file.

    The protein is reduced to its amino-acid residues, split and capped where
    residues are missing, repaired if PDBFixer is available, and given hydrogens
    in the protonation states the input states; a ligand SDF without hydrogens
    gets them from RDKit. Returns the modeller, the ligand atom indices, notes on
    everything that was changed along the way and the facts of the protein model
    for the report (``read_protein``, plus its histidine states and disulfides).
    """
    model = read_protein(protein, settings.fix_protein, settings.keep_water, settings.keep_hetero)
    modeller = app.Modeller(model.topology, model.positions * unit.nanometer)
    notes, info = list(model.notes), dict(model.info)
    if settings.add_hydrogens:
        notes += complete_hydrogens(modeller, forcefield, settings.ph, model.variants)
    info.update(model_states(modeller.topology))
    if info["disulfides"]:
        notes.append(f"{len(info['disulfides'])} disulfide bonds")
    if ligand is None:
        return modeller, [], notes, info
    ligand_topology, ligand_positions = read_ligand(ligand, settings.ligand_resname)
    first = modeller.topology.getNumAtoms()
    modeller.add(ligand_topology, ligand_positions * unit.nanometer)
    return modeller, list(range(first, modeller.topology.getNumAtoms())), notes, info


def pose_contact(positions: np.ndarray, selection: Selection) -> tuple[str, str]:
    """Is the ligand where a bound ligand would be? Returns (status, message)."""
    protein = positions[selection.heavy_atoms("protein")]
    ligand = positions[selection.heavy_atoms("ligand")]
    distance, _ = cKDTree(protein).query(ligand)
    closest = float(distance.min())
    contacts = int((distance < 0.45).sum())
    if closest > 0.6:
        return "error", (f"the ligand is not in contact with the protein (closest heavy atoms "
                         f"{closest:.2f} nm apart): the ligand file must hold the bound pose in "
                         "the protein's coordinate frame")
    if closest < 0.15:
        return "warning", (f"ligand and protein heavy atoms overlap (closest {closest:.2f} nm); "
                           "minimisation will try to relax the clash, but check the pose")
    return "ok", (f"ligand pose is in contact with the protein ({contacts} of {len(ligand)} heavy "
                  f"atoms within 0.45 nm, closest {closest:.2f} nm)")


def _place_funnel(forcefield, topology, positions, selection, membrane, settings, funnel,
                  funnel_settings, funnel_overrides):
    if not len(selection.ligand):
        if funnel is not None or funnel_overrides:
            raise ValueError("a ligand-free system cannot have a funnel")
        return None, FunnelReport()
    contact = pose_contact(positions, selection)
    if contact[0] == "error":
        raise ValueError(contact[1])
    slab = None if membrane is None else MembraneSlab(membrane.center_z, membrane.half_thickness)
    if funnel is None:
        charge = ligand_net_charge(forcefield.createSystem(topology), selection.ligand)
        funnel, report = auto_funnel(topology, positions, membrane=slab, settings=funnel_settings,
                                     selection=selection, ligand_charge=charge, **(funnel_overrides or {}))
    else:
        report = validate_funnel(funnel, positions, selection, slab=slab, cutoff=settings.cutoff)
    report.add("pose_contact", *contact)
    return funnel, report


def _apo_box(coords, settings, membrane):
    """No exit corridor. Pad the bounding sphere in water or the z span in a bilayer."""
    minimum = BOX_CUTOFFS * settings.cutoff
    if membrane is not None:
        span = np.ptp(coords[:, 2])
        return MEMBRANE_NPT_ALLOWANCE * max(minimum, span + 2 * settings.padding)
    centre = 0.5 * (coords.min(axis=0) + coords.max(axis=0))
    radius = np.linalg.norm(coords - centre, axis=1).max()
    if settings.box_shape == "dodecahedron":
        minimum *= np.sqrt(2.0)     # c.z is the shortest diagonal
    return 1.03 * max(minimum, 2 * (radius + settings.padding))


def prepare(protein, ligand, settings: Optional[SystemSettings] = None,
            membrane: Optional[MembraneSettings] = None,
            funnel_settings: Optional[AutoFunnelSettings] = None,
            funnel_overrides: Optional[dict] = None, funnel: Optional[Funnel] = None,
            platform: Optional[mm.Platform] = None, scratch_dir=None,
            platform_properties: Optional[dict] = None) -> Prepared:
    """Prepare a protein with a posed ligand and funnel, or without either for ligand=None.

    Pass ``membrane`` to embed the complex in a bilayer with OpenMM's
    ``Modeller.addMembrane``; the protein must already be oriented with the
    membrane normal along z. ``funnel`` skips the automatic placement (its atom
    indices must refer to the dry complex: protein atoms first, then the ligand).
    ``platform`` and ``platform_properties`` (device, precision) are those of the membrane
    build, the only step here that runs dynamics.
    """
    settings = settings or SystemSettings()
    if membrane is not None and settings.temperature < GEL_TRANSITION_K.get(membrane.lipid.upper(), 0) + 10:
        log.warning("%s is close to or below its gel transition at %.0f K; raise the temperature",
                    membrane.lipid, settings.temperature)
    forcefield = app.ForceField(*settings.forcefields, *settings.ligand_xml)
    if scratch_dir is None:
        scratch_dir = tempfile.mkdtemp(prefix="fmeta_")
    ligand_notes = []
    if ligand is not None:
        ligand, ligand_notes = ensure_ligand_hydrogens(ligand, scratch_dir)
        register_ligand(forcefield, ligand, settings.ligand_method, settings.ligand_forcefield,
                        settings.ligand_charge_method)
    modeller, ligand_atoms, protein_notes, protein_info = build_complex(protein, ligand, forcefield,
                                                                        settings)
    for note in protein_notes + ligand_notes:
        log.info(note)
    dry_topology = modeller.topology
    dry_positions = np.array(modeller.positions.value_in_unit(unit.nanometer))
    orientation = None
    if membrane is not None:
        dry_positions, orientation = _membrane_orientation(dry_topology, dry_positions, membrane)
        modeller.positions = dry_positions * unit.nanometer
    # The components kept from the input structure are part of the receptor: obstacles for the
    # funnel, inside the box, held with the protein in equilibration (FM-D15).
    kept = kept_atoms(dry_topology, settings.keep_hetero, ligand_atoms)
    dry_selection = classify(dry_topology, ligand_atoms, kept)
    funnel, report = _place_funnel(forcefield, dry_topology, dry_positions, dry_selection, membrane,
                                   settings, funnel, funnel_settings, funnel_overrides)
    if orientation is not None:
        report.add("orientation", *orientation[:2])
        report.info["orientation"] = orientation[2]
    # what was done to the two input files, and whether the pose makes sense
    for name, notes in (("protein_input", protein_notes), ("ligand_input", ligand_notes)):
        if notes:
            report.add(name, "warning" if name == "ligand_input" else "ok", "; ".join(notes))
    report.info["protein_input"] = protein_info
    report.raise_for_errors()

    ions = dict(ionicStrength=settings.ionic_strength * unit.molar, neutralize=True)
    if funnel is None:
        size = _apo_box(dry_positions[dry_selection.solute], settings, membrane)
    else:
        size_fn = soluble_image_distance if membrane is None else membrane_box_z
        size = size_fn(funnel, dry_positions, dry_selection.solute, settings.cutoff, settings.padding)
    if membrane is None:
        modeller.addSolvent(forcefield, model=settings.water_model,
                            boxVectors=box_vectors(size, settings.box_shape), **ions)
    else:
        # addMembrane sets the box height to (existing box z) + 2 * minimumPadding, so
        # give it a box whose z makes the total come out at box_z; x and y are ignored.
        preset = max(size - 2.0 * settings.padding, 0.1)
        modeller.topology.setPeriodicBoxVectors(
            [mm.Vec3(preset, 0, 0), mm.Vec3(0, preset, 0), mm.Vec3(0, 0, preset)] * unit.nanometer)
        lipid = app.PDBFile(membrane.patch) if membrane.patch else membrane.lipid
        # addMembrane takes a platform but no properties: the device and the precision reach
        # its contexts as the defaults of the platform.
        with platform_defaults(platform, platform_properties or {}):
            modeller.addMembrane(forcefield, lipidType=lipid,
                                 membraneCenterZ=membrane.center_z * unit.nanometer,
                                 minimumPadding=settings.padding * unit.nanometer,
                                 platform=platform, **ions)

    topology = modeller.topology
    positions = np.array(modeller.positions.value_in_unit(unit.nanometer))
    selection = classify(topology, remap_atoms(dry_positions, positions, ligand_atoms),
                         remap_atoms(dry_positions, positions, kept))
    system = create_system(forcefield, topology, settings)
    if funnel is None:
        return Prepared(topology, system, positions, None, selection, report, None, membrane is not None, settings)
    funnel = remap_funnel(funnel, dry_positions, positions)
    restraint = add_funnel_restraint(system, funnel)

    box = np.array(topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    report = _built_report(report, validate_funnel(funnel, positions, selection, box=box,
                                                   cutoff=settings.cutoff,
                                                   tumbling=membrane is None))
    report.raise_for_errors()
    return Prepared(topology, system, positions, funnel, selection, report,
                    restraint.getForceGroup(), membrane is not None, settings)


def prepare_from_system(topology: app.Topology, system: mm.System, positions,
                        ligand=None, settings: Optional[SystemSettings] = None,
                        funnel_settings: Optional[AutoFunnelSettings] = None,
                        funnel_overrides: Optional[dict] = None,
                        funnel: Optional[Funnel] = None, kept: Sequence[int] = ()) -> Prepared:
    """Attach a funnel to an OpenMM system that is already parameterised and
    solvated (for use from Python). Lipids in the topology make it a membrane system.
    ``kept`` names atoms of ions or other components that belong to the receptor
    (see ``classify``); without it an ion is taken for one of the solvent."""
    settings = settings or SystemSettings()
    if unit.is_quantity(positions):
        positions = positions.value_in_unit(unit.nanometer)
    positions = np.asarray(positions, dtype=float)
    selection = classify(topology, ligand, kept)
    is_membrane = selection.lipid.size > 0
    vectors = topology.getPeriodicBoxVectors()
    if vectors is None:
        raise ValueError("the input system has no periodic box")
    box = np.array(vectors.value_in_unit(unit.nanometer))
    # Simulation output is often wrapped into the box; the funnel needs whole
    # molecules and the ligand next to the protein it is bound to.
    assemble = np.concatenate([selection.protein, selection.ligand, selection.other])
    positions = make_whole(topology, positions, box, assemble=assemble)
    placement = FunnelReport()
    if funnel is None:
        funnel, placement = auto_funnel(topology, positions, settings=funnel_settings,
                                        selection=selection,
                                        ligand_charge=ligand_net_charge(system, selection.ligand),
                                        **(funnel_overrides or {}))
    report = _built_report(placement, validate_funnel(funnel, positions, selection, box=box,
                                                      cutoff=settings.cutoff,
                                                      tumbling=not is_membrane))
    report.raise_for_errors()
    for index in reversed(range(system.getNumForces())):   # the workflow adds its own barostat
        if isinstance(system.getForce(index), (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat,
                                               mm.MonteCarloAnisotropicBarostat)):
            system.removeForce(index)
    restraint = add_funnel_restraint(system, funnel)
    return Prepared(topology, system, positions, funnel, selection, report,
                    restraint.getForceGroup(), is_membrane, settings)
