"""Compare already ranked protein structures with a held-out experimental structure."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.unit as unit
from scipy.spatial.distance import pdist

from ..engine.trajectory import subset_topology
from ..system.alignment import ca_chains, check_fit_points, reference_fit, superposition
from ..system.imaging import make_whole
from ..system.inputs import read_structure

# Reporting convention only. A small absolute difference near zero would give
# a large, misleading percentage. Always retain the signed changes in nm.
MIN_BASELINE_NM = 0.01


def _order(topology):
    """Order by chain and sequence position, tolerating renaming of a single chain."""
    chains = ca_chains(topology)
    signature = [(key if len(chains) > 1 else "", chains[key][0]) for key in sorted(chains)]
    ca = np.array([i for key in sorted(chains) for i in chains[key][1]], dtype=int)
    return signature, ca


def _start(workdir, target_path):
    # Keep only CA-sized records between starts, especially for membrane systems.
    from ..workflow import _check_equilibration, load_prepared

    prepared = load_prepared(workdir)
    meta = prepared.meta
    signature, ca = _order(prepared.topology)
    lookup = {atom: i for i, atom in enumerate(ca)}
    indices, xyz = reference_fit(prepared.topology, target_path)
    target = {lookup[i]: pos for i, pos in zip(indices, xyz, strict=True)}
    source = {lookup[i]: pos for i, pos in zip(meta["fit_atoms"], meta["reference_xyz_nm"], strict=True)}
    pocket = set(np.flatnonzero(np.isin(ca, meta["pocket_atoms"])))

    equil = Path(workdir) / "equil"
    data = (equil / "state.xml").read_bytes()
    _check_equilibration(equil, meta, data)
    state = mm.XmlSerializer.deserialize(data.decode())
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    if positions.shape != prepared.positions.shape:
        raise ValueError("equilibration atom count differs from prepared system")
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    protein = prepared.selection.protein
    topology = subset_topology(prepared.topology, protein, for_pdb=True)
    whole = make_whole(topology, positions[protein], box, assemble=np.arange(len(protein)))
    return dict(signature=signature, source=source, target=target, pocket=pocket,
                prepared=prepared.positions[ca], equilibrated=whole[np.searchsorted(protein, ca)])


def evaluate(target_path, starts: list[Path], stage: Path, ranking: list[dict]) -> dict:
    """Score the frozen ranking and each baseline on the same unambiguous CA positions.

    The pocket is the union of the initial sites across starts, restricted to
    matched positions. Both RMSDs use the global fit. The pocket pair-distance
    error measures internal deformation independently of the fit.
    """
    if not starts or not ranking:
        raise ValueError("evaluation requires at least one starting model and one ranked structure")
    models = [_start(path, target_path) for path in starts]
    first = models[0]
    if any(model["signature"] != first["signature"] for model in models):
        raise ValueError("evaluation requires matching protein sequences across starting models")
    common = sorted(set.intersection(*(model["source"].keys() & model["target"].keys() for model in models)))
    site = set.union(*(model["pocket"] for model in models))
    pocket = np.array([i in site for i in common])
    if not pocket.any():
        raise ValueError("no common pocket CA atoms for evaluation")
    target = np.array([first["target"][i] for i in common])
    source = np.array([first["source"][i] for i in common])
    check_fit_points(target)
    for model in models[1:]:
        if not np.allclose(source, [model["source"][i] for i in common], rtol=0, atol=1e-6):
            raise ValueError("evaluation requires the same input reference across starting models")
    pairs = pdist(target[pocket])

    def measure(xyz):
        check_fit_points(xyz)
        rotation, translation, rmsd = superposition(xyz, target)
        deviation = xyz[pocket] @ rotation.T + translation - target[pocket]
        local = float(np.sqrt(np.mean(np.sum(deviation**2, axis=1))))
        internal = float(np.sqrt(np.mean((pdist(xyz[pocket]) - pairs)**2))) if pairs.size else None
        return dict(ca_rmsd_nm=rmsd, pocket_ca_rmsd_nm=local, pocket_distance_rmsd_nm=internal)

    baseline = measure(source)
    warnings = []
    for name in ("ca", "pocket_ca"):
        if baseline[name + "_rmsd_nm"] < MIN_BASELINE_NM:
            warnings.append(f"Input {name} RMSD below {MIN_BASELINE_NM} nm. Relative improvement omitted.")
    if not pairs.size:
        warnings.append("Only one pocket CA matches. Internal distance error is unavailable.")
    if pocket.sum() < len(site):
        warnings.append("Only the unambiguously matched part of the initial pocket union is evaluated.")

    def score(xyz):
        result = measure(xyz[common])
        for name in ("ca", "pocket_ca"):
            initial = baseline[name + "_rmsd_nm"]
            change = initial - result[name + "_rmsd_nm"]
            result[name + "_improvement_nm"] = change
            result[name + "_improvement_pct"] = 100 * change / initial if initial >= MIN_BASELINE_NM else None
        return result

    initial = [dict(start=i, prepared=score(model["prepared"]), equilibrated=score(model["equilibrated"]))
               for i, model in enumerate(models)]
    structures = []
    for rank, row in enumerate(ranking, 1):
        name = f"rank_{rank:02d}.pdb"
        if row["rank"] != rank or row["pdb"] != name or not 0 <= row["start"] < len(models):
            raise ValueError("invalid rank, file name or starting model for evaluation")
        topology, xyz = read_structure(Path(stage) / name)
        signature, ca = _order(topology)
        if signature != first["signature"]:
            raise ValueError(f"{name}: ranked protein sequence differs from starting model")
        structures.append(dict(rank=rank, pdb=name, start=int(row["start"]), **score(xyz[ca])))
    return dict(target_sha256=hashlib.sha256(Path(target_path).read_bytes()).hexdigest(),
                n_ca=len(common), n_pocket_ca=int(pocket.sum()), input=baseline, starts=initial,
                structures=structures, warnings=warnings)
