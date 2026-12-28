"""Score frozen selections, their predictions and equilibrated starts on common positions."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from ..engine.trajectory import subset_topology
from ..system.alignment import ca_chains, check_fit_points, matched_ca, superposition
from ..system.imaging import make_whole
from ..system.inputs import read_structure
from ..system.ligand_links import LigandLinks
from .poses import experimental_ligand, local_ligand, mappings, molecule, pose_rmsd, write_pose

# Retain signed absolute changes even when relative improvement is ill-conditioned.
MIN_BASELINE_NM = 0.01
POSE_LIMIT_NM = 0.2


def _order(topology):
    """Order by chain and sequence position, tolerating renaming of a single chain."""
    chains = ca_chains(topology)
    signature = [(key if len(chains) > 1 else "", chains[key][0]) for key in sorted(chains)]
    ca = np.array([i for key in sorted(chains) for i in chains[key][1]], dtype=int)
    return signature, ca


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _contacts(topology, xyz, indices, ligand):
    """Sequence positions having a heavy atom within 4.5 Å of the ligand."""
    atoms = list(topology.atoms())
    pairs = [(i, a.index) for i, index in indices.items() for a in atoms[index].residue.atoms()
             if a.element and a.element.symbol != "H"]
    residue, atom = np.asarray(pairs).T
    distances = cKDTree(ligand).query(xyz[atom])[0]
    return set(residue[distances <= 0.45])


def _snapshot(topology, xyz, ligand=None):
    signature, ca = _order(topology)
    contacts = _contacts(topology, xyz, dict(enumerate(ca)), ligand) if ligand is not None else None
    return dict(signature=signature, ca=xyz[ca], ligand=ligand, contacts=contacts)


def _prediction(path, prepared):
    """Protein and ligand immediately after the Boltz fit, before solvation or repair."""
    from rdkit import Chem

    inputs = Path(path) / "inputs"
    protein, sdf = inputs / "protein.cif", inputs / "ligand.sdf"
    for name, file in (("protein", protein), ("ligand", sdf)):
        expected = prepared.meta.get(f"boltz_{name}_sha256")
        if expected and expected != _digest(file):
            raise ValueError(f"Boltz-2 {name} changed since preparation")
    mol = Chem.MolFromMolFile(str(sdf))
    if mol is None:
        raise ValueError(f"invalid Boltz-2 ligand {sdf}")
    snapshot = _snapshot(*read_structure(protein), mol.GetConformer().GetPositions() / 10)
    if snapshot["signature"] != _order(prepared.topology)[0]:
        raise ValueError("Boltz-2 protein sequence differs from prepared system")
    return snapshot


def prediction_distances(templates, predictions, start, ligand):
    """Compare one pose with all Boltz starts in their shared input frame."""
    return [pose_rmsd(ligand, coords, mappings(templates[start], mol))
            for coords, mol in zip(predictions, templates, strict=True)]


def publish_poses(starts, systems, stage, ranking, poses):
    """Write paired heavy-atom SDFs and report deviations from all starting predictions.

    No target is available here. Agreement is a diagnostic, not an accuracy test.
    """
    templates = [molecule(p, path) for path, p in zip(starts, systems, strict=True)]
    predictions = [_prediction(path, p)["ligand"] for path, p in zip(starts, systems, strict=True)]
    # Each Boltz complex has already been fitted to the same input Apo reference.
    agreement = [prediction_distances(templates, predictions, i, pred) for i, pred in enumerate(predictions)]
    contacts = []
    for row, aligned in zip(ranking, poses, strict=True):
        start = row["start"]
        name = f"rank_{row['rank']:02d}.sdf"
        write_pose(stage / name, templates[start], aligned)
        observed = _snapshot(*read_structure(stage / row["pdb"]), aligned)["contacts"]
        contacts.append(observed)
        scores = prediction_distances(templates, predictions, start, aligned)
        row.update(ligand_sdf=name, ligand_sha256=_digest(stage / name), own_start_pose_nm=scores[start],
                   nearest_start_pose_nm=min(scores), starts_within_2A=sum(s <= POSE_LIMIT_NM for s in scores),
                   pose_outlier=min(scores) > POSE_LIMIT_NM)
    for row, observed in zip(ranking, contacts, strict=True):
        others = [site for pick, site in zip(ranking, contacts, strict=True)
                  if pick["trajectory"] != row["trajectory"]]
        row["shared_contact_fraction"] = (len(set.union(*others) & observed) / len(observed)
                                          if observed and others else None)
    return dict(boltz_pairwise_pose_nm=agreement, threshold_nm=POSE_LIMIT_NM,
                n_pose_outliers=sum(row["pose_outlier"] for row in ranking))


def _baselines(path, prepared):
    from ..workflow import _check_equilibration

    equil = Path(path) / "equil"
    data = (equil / "state.xml").read_bytes()
    _check_equilibration(equil, prepared.meta, data)
    state = mm.XmlSerializer.deserialize(data.decode())
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    if positions.shape != prepared.positions.shape:
        raise ValueError("equilibration atom count differs from prepared system")
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    protein = prepared.selection.protein
    topology = subset_topology(prepared.topology, protein, for_pdb=True)
    positions[protein] = make_whole(topology, positions[protein], box, assemble=np.arange(len(protein)))
    ligand = prepared.selection.heavy_atoms("ligand")
    initial, final = None, None
    snapshots = {}
    if len(ligand):
        initial = prepared.positions[ligand]
        final = local_ligand(positions[ligand], positions[prepared.meta["pocket_atoms"]], box)
        snapshots["boltz"] = _prediction(path, prepared)
    snapshots["prepared"] = _snapshot(prepared.topology, prepared.positions, initial)
    snapshots["equilibrated"] = _snapshot(prepared.topology, positions, final)
    return snapshots


def _references(target_path, starts, selector, systems=None, baselines=False):
    """Keep only small observations between starts, also for large membrane systems."""
    from ..workflow import load_prepared

    if not starts:
        raise ValueError("evaluation requires at least one starting model")
    topology, xyz = read_structure(target_path)
    models = []
    experimental = None
    for i, path in enumerate(starts):
        prepared = load_prepared(path) if systems is None else systems[i]
        signature, ca = _order(prepared.topology)
        mol = molecule(prepared, path) if len(prepared.selection.ligand) else None
        if i == 0:
            if mol is not None:
                links = LigandLinks(topology, xyz, target_path)
                experimental = experimental_ligand(topology, xyz, mol, selector, links=links)
            elif selector:
                raise ValueError("a ligand selector requires a forward evaluation")
            if experimental is not None:
                # No Cα belonging to the ligand or a detached hetero amino acid enters the fit.
                target = app.Modeller(topology, xyz * unit.nanometer)
                target.delete(experimental[0] + links.detached_neighbors(experimental[0]))
                topology, xyz = target.topology, target.positions.value_in_unit(unit.nanometer)
                xyz = np.asarray(xyz)
            mobile = ca_chains(prepared.topology)
            lookup = {index: j for j, index in enumerate(ca)}
            matches = matched_ca({key: value[0] for key, value in mobile.items()}, topology)
            matched = {lookup[mobile[key][1][j]]: k for key, j, k in matches}
        elif signature != models[0]["signature"]:
            raise ValueError("evaluation requires matching protein sequences across starting models")

        meta = prepared.meta
        lookup = {index: j for j, index in enumerate(ca)}
        source = {lookup[index]: pos for index, pos in zip(meta["fit_atoms"], meta["reference_xyz_nm"], strict=True)}
        model = dict(signature=signature, source=source, site=set(np.flatnonzero(np.isin(ca, meta["pocket_atoms"]))),
                     # Convert concatenated CAs in topology order into the sorted chain order.
                     order=np.argsort(np.argsort(ca)), mol=mol)
        if baselines:
            model["baselines"] = _baselines(path, prepared)
        models.append(model)

    common = sorted(set(matched).intersection(*(model["source"] for model in models)))
    source = np.array([models[0]["source"][i] for i in common])
    for model in models[1:]:
        if not np.allclose(source, [model["source"][i] for i in common], rtol=0, atol=1e-6):
            raise ValueError("evaluation requires the same input reference across starting models")
    check_fit_points(source)
    target = xyz[[matched[i] for i in common]]
    check_fit_points(target)
    site = set.union(*(m["site"] for m in models))
    if experimental is not None:
        site = _contacts(topology, xyz, matched, experimental[2])
        for model in models:
            model["permutations"] = mappings(model["mol"], experimental[1])
    pocket = np.array([i in site for i in common])
    if not pocket.any():
        raise ValueError("no common pocket CA atoms for evaluation")
    return models, common, source, target, site, pocket, experimental


def _errors(ca, target, pocket):
    rotation, shift, rmsd = superposition(ca, target)
    deviation = ca[pocket] @ rotation.T + shift - target[pocket]
    local = float(np.sqrt(np.mean(np.sum(deviation**2, axis=1))))
    return rmsd, local, rotation, shift


def _measure(ca, target, pocket):
    global_nm, local_nm, _, _ = _errors(ca, target, pocket)
    differences = pdist(ca[pocket]) - pdist(target[pocket])
    internal = float(np.sqrt(np.mean(differences**2))) if differences.size else None
    return dict(ca_rmsd_nm=global_nm, pocket_ca_rmsd_nm=local_nm, pocket_distance_rmsd_nm=internal)


def score_frames(target_path, starts, ca, *, ligand_selector=None, ligands=None, start=0, systems=None):
    """Score assembled CA coordinates in topology order after all selections are frozen.

    A frame's optional ligand must be in the same image, in its own start's heavy-atom order.
    """
    models, common, source, target, _, pocket, experiment = _references(
        target_path, starts, ligand_selector, systems=systems)
    model = models[start]
    ca = np.asarray(ca)
    if (ca.ndim != 3 or ca.shape[1:] != (len(model["order"]), 3)
            or not np.isfinite(ca).all() or not len(ca)):
        raise ValueError("expected frames of finite protein CA coordinates")
    xyz = ca[:, model["order"][common]]
    scored = [_errors(frame, target, pocket) for frame in xyz]
    initial = [_errors(frame, source, pocket) for frame in xyz]
    result = dict(baseline=_measure(source, target, pocket))
    for name, rows in (("", scored), ("input_", initial)):
        result[name + "ca_rmsd_nm"] = np.array([row[0] for row in rows])
        result[name + "pocket_ca_rmsd_nm"] = np.array([row[1] for row in rows])
    if experiment is not None and ligands is not None:
        ligands = np.asarray(ligands)
        if ligands.shape != (len(ca), *experiment[2].shape) or not np.isfinite(ligands).all():
            raise ValueError("expected one finite heavy-atom ligand pose per frame")
        result["ligand_rmsd_nm"] = np.array([
            pose_rmsd(lig @ rot.T + shift, experiment[2], model["permutations"])
            for lig, (_, _, rot, shift) in zip(ligands, scored, strict=True)])
    return result


def evaluate(target_path, starts: list[Path], stage: Path, ranking: list[dict], *, ligand_selector=None) -> dict:
    """Compare all published structures and baselines to one held-out experimental structure."""
    if not ranking:
        raise ValueError("evaluation requires at least one ranked structure")
    models, common, source, target, site, pocket, experiment = _references(
        target_path, starts, ligand_selector, baselines=True)
    baseline = _measure(source, target, pocket)
    warnings = []
    for name in ("ca", "pocket_ca"):
        if baseline[name + "_rmsd_nm"] < MIN_BASELINE_NM:
            warnings.append(f"Input {name} RMSD below {MIN_BASELINE_NM} nm. Relative improvement omitted.")
    if pocket.sum() < 2:
        warnings.append("Only one pocket CA matches. Internal distance error is unavailable.")
    if pocket.sum() < len(site):
        warnings.append("Only the unambiguously matched part of the pocket is evaluated.")
    if models[0]["mol"] is not None and experiment is None:
        warnings.append("No matching experimental ligand. Only protein accuracy is evaluated.")

    def score(snapshot, model):
        if snapshot["signature"] != model["signature"]:
            raise ValueError("ranked protein sequence differs from starting model")
        ca = snapshot["ca"][common]
        check_fit_points(ca)
        row = _measure(ca, target, pocket)
        before = _errors(ca, source, pocket)
        row.update(input_ca_rmsd_nm=before[0], input_pocket_ca_rmsd_nm=before[1])
        for name in ("ca", "pocket_ca"):
            initial = baseline[name + "_rmsd_nm"]
            change = initial - row[name + "_rmsd_nm"]
            row[name + "_improvement_nm"] = change
            row[name + "_improvement_pct"] = 100 * change / initial if initial >= MIN_BASELINE_NM else None
        row["improved"] = row["ca_improvement_nm"] > 0 and row["pocket_ca_improvement_nm"] > 0
        row["closer_to_target"] = row["ca_rmsd_nm"] < before[0] and row["pocket_ca_rmsd_nm"] < before[1]
        if experiment is not None:
            ligand = snapshot["ligand"]

            def error(selection):
                rot, shift, _ = superposition(ca[selection], target[selection])
                return pose_rmsd(ligand @ rot.T + shift, experiment[2], model["permutations"])

            pose = error(slice(None))
            local_fit = all(np.linalg.matrix_rank(p[pocket] - p[pocket].mean(0)) >= 2 for p in (ca, target))
            recall = len(site.intersection(common, snapshot["contacts"])) / int(pocket.sum())
            row.update(ligand_rmsd_nm=pose, within_2A=pose <= POSE_LIMIT_NM, contact_recall=recall,
                       pocket_fit_ligand_rmsd_nm=error(pocket) if local_fit else None)
        return row

    initial = [dict(start=i, **{key: score(value, model) for key, value in model["baselines"].items()})
               for i, model in enumerate(models)]
    structures = []
    for rank, row in enumerate(ranking, 1):
        name = f"rank_{rank:02d}.pdb"
        if row["rank"] != rank or row["pdb"] != name or not 0 <= row["start"] < len(models):
            raise ValueError("invalid rank, file name or starting model for evaluation")
        ligand = None
        if experiment is not None:
            from rdkit import Chem
            sdf = Path(stage) / f"rank_{rank:02d}.sdf"
            if sdf.name != row["ligand_sdf"] or _digest(sdf) != row["ligand_sha256"]:
                raise ValueError("ranked ligand changed since publication")
            ligand = Chem.MolFromMolFile(str(sdf)).GetConformer().GetPositions() / 10
        snapshot = _snapshot(*read_structure(Path(stage) / name), ligand)
        measured = score(snapshot, models[row["start"]])
        for category in ("boltz", "equilibrated"):
            start = initial[row["start"]].get(category)
            if start:
                for field in ("ca_rmsd_nm", "pocket_ca_rmsd_nm", "ligand_rmsd_nm"):
                    if field in measured:
                        measured[f"{category}_minus_selected_{field}"] = start[field] - measured[field]
        structures.append(dict(rank=rank, pdb=name, start=int(row["start"]), **measured))

    def aggregate(rows):
        means = {field: float(np.mean([row[field] for row in rows]))
                 for field in ("ca_rmsd_nm", "pocket_ca_rmsd_nm", "ligand_rmsd_nm", "contact_recall")
                 if field in rows[0]}
        if experiment is not None:
            means["n_within_2A"] = sum(row["within_2A"] for row in rows)
        return dict(n=len(rows), n_improved=sum(r["improved"] for r in rows),
                    n_closer_to_target=sum(r["closer_to_target"] for r in rows), **means)

    averages = {key: aggregate([start[key] for start in initial]) for key in models[0]["baselines"]}
    averages["selected"] = aggregate(structures)
    return dict(target_sha256=_digest(target_path), n_ca=len(common), n_pocket_ca=int(pocket.sum()),
                pocket_source="experimental_ligand" if experiment else "initial_union",
                input=baseline, starts=initial, structures=structures, averages=averages, warnings=warnings)
