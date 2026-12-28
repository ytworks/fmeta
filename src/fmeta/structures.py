"""Select low-potential production snapshots and write proteins in the input frame."""

from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openmm.app as app
import openmm.unit as unit

from .analysis.conformations import assemble_chains, chain_links
from .config import Config
from .engine.pocket import pocket_from_dict
from .engine.runner import load_run_metadata
from .engine.samples import read_samples
from .engine.trajectory import read_dcd, subset_topology
from .funnel.geometry import Funnel, compute_cvs
from .scheduler import directory_lock
from .system.alignment import AMINO_CODES, check_fit_points, superposition
from .system.imaging import _wrap, make_whole
from .system.selection import classify
from .system.structure import checked_meta

N_STRUCTURES = 5
CONTACT_NM = 0.45
CV_TOLERANCE_NM = 2e-3     # the periodic_images check on reported coordinates


def _indices(saved, wanted):
    """Map prepared atom numbers to the order in a DCD or an exported protein."""
    indices = np.searchsorted(saved, wanted)
    if (indices >= len(saved)).any() or not np.array_equal(saved[indices], wanted):
        raise ValueError("trajectory or protein subset is missing required atoms")
    return indices


def _bound(s, funnel, xyz, box, ligand, site):
    if not funnel.lower <= s <= funnel.inflection:
        return False
    # Only local contacts use minimum images. The funnel projection is the
    # non-periodic one measured directly by the simulation.
    distances = xyz[ligand, None, :] - xyz[site]
    offsets = _wrap(distances.reshape(-1, 3), box)
    return np.any(np.sum(offsets**2, axis=1) < CONTACT_NM**2)


def _trajectory_cvs(run, meta, atoms, funnel):
    """The prepared CVs in DCD atom order, to detect a different trajectory at the same times."""
    if funnel is not None:
        if run.get("funnel") != funnel.to_dict():
            raise ValueError("the run used a different funnel from the prepared system")
        mapped = replace(funnel, ligand_atoms=_indices(atoms, funnel.ligand_atoms),
                         p0_atoms=_indices(atoms, funnel.p0_atoms), p1_atoms=_indices(atoms, funnel.p1_atoms))
        return partial(compute_cvs, mapped)
    if run.get("pocket") != meta["pocket"]:
        raise ValueError("the run used different pocket groups from the prepared system")
    return pocket_from_dict(meta["pocket"]).remap(atoms).evaluate


def _samples(directory, run, selection, meta, protein, funnel, *, links=()):
    """Check the two records of each trajectory against a single checkpoint."""
    with zipfile.ZipFile(directory / "checkpoint.zip") as archive:
        checkpoint = json.loads(archive.read("meta.json"))
    n_frames = checkpoint["n_frames"]
    interval = run["settings"]["trajectory_hills"] * run["bias"]["pace"]
    if interval <= 0 or n_frames != checkpoint["step"] // interval:
        raise ValueError(f"{directory}: checkpoint and trajectory interval disagree")
    subset = run["settings"]["trajectory_atoms"]
    atoms = np.arange(meta["n_atoms"]) if subset is None else np.sort(subset)
    positions = _indices(atoms, protein)
    cvs = _trajectory_cvs(run, meta, atoms, funnel)
    if funnel is not None:
        ligand = _indices(atoms, selection.heavy_atoms("ligand"))
        site = _indices(atoms, meta["pocket_atoms"])
    elif links and subset is not None:
        links = tuple((*_indices(atoms, [i, j]), _indices(atoms, members)) for i, j, members in links)
    fields = pocket_from_dict(meta["pocket"]).fields if funnel is None else None
    rows = read_samples(directory, n_frames, pocket=funnel is None, fields=fields)
    frames = read_dcd(directory / "traj.dcd", len(atoms), n_frames)
    for row, (xyz, box) in zip(rows, frames, strict=True):
        if row.step != row.frame * interval or not math.isclose(row.time_ps, row.step * run["timestep_ps"]):
            raise ValueError(f"{directory}: energy step or time disagrees with DCD frame {row.frame}")
        if funnel is None:
            xyz = assemble_chains(xyz, box, links)
            measured = cvs(xyz, box)
        else:
            measured = cvs(xyz)
        if not np.allclose(measured, (row.cv1, row.cv2), atol=CV_TOLERANCE_NM, rtol=0):
            raise ValueError(f"{directory}: energy CVs disagree with DCD frame {row.frame}")
        eligible = funnel is None or _bound(row.cv1, funnel, xyz, box, ligand, site)
        yield row, xyz[positions] if eligible else None, box


def _directories(root, config):
    """Refuse to leave out any run when the configured replica or walker count changed."""
    expected = {}
    for replica in range(config.run.replicas):
        for walker in range(config.run.walkers):
            directory = root / f"rep{replica}"
            if config.run.walkers > 1:
                directory /= f"w{walker}"
            expected[directory] = (replica, walker)
    recorded = {p.parent for pattern in ("rep*/run.yaml", "rep*/w*/run.yaml") for p in root.glob(pattern)
                if re.fullmatch(r"rep[0-9]+(?:/w[0-9]+)?", p.parent.relative_to(root).as_posix())}
    if recorded != set(expected):
        raise ValueError("recorded replicas and walkers differ from the configuration, finish the runs before export")
    return expected


def _rank(directories, meta, selection, protein, funnel, links):
    """Keep only five sets of protein coordinates in memory across all runs."""
    best = []
    total = eligible = 0
    backends = set()
    for directory, (replica, walker) in directories.items():
        run = load_run_metadata(directory)
        if run.get("task") != meta["task"] or run.get("structure_id") != meta["structure_id"]:
            raise ValueError(f"{directory}: task or prepared system differs from the reference")
        backends.add(run["backend"])
        if len(backends) > 1:
            raise ValueError("structure ranking requires a single back end across all runs")
        for row, xyz, box in _samples(directory, run, selection, meta, protein, funnel, links=links):
            total += 1
            if xyz is None:
                continue
            eligible += 1
            key = (row.potential_kj_mol, replica, walker, row.step)
            if len(best) < N_STRUCTURES or key < best[-1][0]:
                best.append((key, row, xyz, box))
                best.sort(key=lambda candidate: candidate[0])
                del best[N_STRUCTURES:]
    if eligible < N_STRUCTURES:
        raise ValueError(f"only {eligible} eligible frames of {total}, need {N_STRUCTURES}. "
                         "Extend production with fmeta run and export again.")
    return best, total, eligible


def _write_one(directory, topology, fit, meta, candidate, rank):
    """Unwrap a protein before fitting it in the original input frame."""
    (_, replica, walker, _), row, xyz, box = candidate
    xyz = make_whole(topology, xyz, box, assemble=np.arange(len(xyz)))
    check_fit_points(xyz[fit])
    rotation, translation, rmsd = superposition(xyz[fit], meta["reference_xyz_nm"])
    aligned = xyz @ rotation.T + translation
    name = f"rank_{rank:02d}.pdb"
    with (directory / name).open("w") as handle:
        app.PDBFile.writeFile(topology, aligned * unit.nanometer, handle, keepIds=True)
    fields = pocket_from_dict(meta["pocket"]).fields if "pocket" in meta else None
    values = dict(zip(row.columns(pocket=meta["task"] == "holo-to-apo", fields=fields), row, strict=True))
    record = dict(rank=rank, pdb=name, replica=replica, walker=walker, **values, rmsd_nm=rmsd)
    return record, xyz, rotation, translation


def _write(directory, topology, fit, meta, best):
    ranking = [_write_one(directory, topology, fit, meta, record, i)[0] for i, record in enumerate(best, 1)]
    _write_csv(directory, ranking)
    return ranking


def _write_csv(directory, ranking):
    with (directory / "ranking.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)


def _publish(stage, dest):
    """Move the complete first export at once. On re-export retain unrelated files,
    remove the completion marker first and roll back any failed replacements."""
    if dest.is_symlink():
        raise ValueError(f"refusing to replace structures through a symlink: {dest}")
    if not dest.exists():
        stage.replace(dest)
        return
    names = sorted(p.name for p in stage.iterdir() if p.name != "summary.json") + ["summary.json"]
    backup = stage.parent / "previous"
    backup.mkdir()
    with ExitStack() as rollback:
        for name in reversed(names):
            current = dest / name
            if current.exists() or current.is_symlink():
                if not current.is_file() or current.is_symlink():
                    raise ValueError(f"expected a regular output file at {current}")
                current.replace(backup / name)
                rollback.callback((backup / name).replace, current)
        for name in names:
            (stage / name).replace(dest / name)
            rollback.callback((dest / name).replace, stage / name)
        rollback.pop_all()


def export_structures(workdir) -> dict:
    """Write the five lowest eligible whole-system potentials as aligned protein PDBs."""
    root = Path(workdir)
    prepared = root / "prepared"
    if not prepared.is_dir():
        raise FileNotFoundError(f"missing preparation at {prepared}")
    with directory_lock(root), ExitStack() as locks:
        config = Config.load(root / "config.yaml")
        if config.task not in ("apo-to-holo", "holo-to-apo"):
            raise ValueError("structure export requires an apo-to-holo or holo-to-apo preparation")
        meta = checked_meta(prepared, config)
        directories = _directories(root, config)
        for directory in directories:
            locks.enter_context(directory_lock(directory))
        funnel = Funnel.load(prepared / "funnel.yaml") if config.task == "apo-to-holo" else None
        topology = app.PDBxFile(str(prepared / "topology.cif")).topology
        selection = classify(topology, meta["ligand_atoms"], meta.get("kept_atoms", ()))
        amino = np.array([a.residue.name.upper() in AMINO_CODES for a in topology.atoms()])
        protein = selection.protein[amino[selection.protein]]
        fit = _indices(protein, meta["fit_atoms"])
        output = subset_topology(topology, protein, for_pdb=True)
        links = () if funnel else chain_links(topology, selection.protein, np.load(prepared / "positions.npy"))
        best, total, eligible = _rank(directories, meta, selection, protein, funnel, links)
        with TemporaryDirectory(dir=root) as staging:
            stage = Path(staging) / "structures"
            stage.mkdir()
            ranking = _write(stage, output, fit, meta, best)
            summary = dict(task=config.task, structure_id=meta["structure_id"], n_frames=total,
                           n_eligible=eligible, structures=ranking)
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            _publish(stage, root / "structures")
        return summary
