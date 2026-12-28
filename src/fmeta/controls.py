"""Optional matched-duration MD controls for an already sampled structure ensemble."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openmm as mm
import openmm.unit as unit

from .analysis.conformations import assemble_chains, chain_links
from .analysis.poses import local_ligand
from .analysis.structure_accuracy import score_frames
from .config import Config
from .engine.runner import load_run_metadata
from .engine.trajectory import read_dcd
from .engine.unbiased import simulate
from .ensemble_jobs import dispatch
from .scheduler import directory_lock
from .structures import CONTACT_NM
from .system.alignment import AMINO_CODES, check_fit_points, superposition
from .system.imaging import _wrap


def _rmsds(xyz, reference, pocket):
    check_fit_points(xyz)
    rotation, translation, drift = superposition(xyz, reference)
    offset = xyz[pocket] @ rotation.T + translation - reference[pocket]
    return drift, float(np.sqrt(np.mean(np.sum(offset**2, axis=1))))


class _Observables:
    """Reduce both trajectories identically before measuring displacements."""

    def __init__(self, prepared, xyz, box, target_path, *, starts=None, start=0, selector=None):
        meta = prepared.meta
        self.fit = np.array(meta["fit_atoms"])
        self.site = meta["pocket_atoms"]
        self.pocket = np.isin(self.fit, self.site)
        if not self.pocket.any():
            raise ValueError("control comparison needs an input-matched pocket CA")
        self.protein = prepared.selection.protein
        self.links = chain_links(prepared.topology, self.protein, getattr(prepared, "positions", xyz))
        self.ca = np.array([atom.index for atom in prepared.topology.atoms()
                            if atom.name == "CA" and atom.residue.name.upper() in AMINO_CODES])
        self.matched = np.searchsorted(self.ca, self.fit)
        self.target, self.starts, self.start, self.selector = target_path, starts, start, selector
        self.ligand = prepared.selection.heavy_atoms("ligand")
        if len(self.ligand):
            atoms = list(prepared.topology.atoms())
            residues = [atoms[i].residue.index for i in self.site]
            self.residues, self.group = np.unique(residues, return_inverse=True)
        self.initial = assemble_chains(xyz, box, self.links)[self.fit]
        check_fit_points(self.initial)

    def snapshot(self, xyz, box):
        xyz = assemble_chains(xyz, box, self.links)
        ca = xyz[self.ca]
        ligand = xyz[self.ligand]
        fraction = 0.0
        if len(self.ligand):
            # Without a funnel, ligand and protein can cross box faces independently.
            ligand = local_ligand(ligand, xyz[self.site], box)
            delta = xyz[self.site, None] - ligand
            nearest = _wrap(delta.reshape(-1, 3), box).reshape(delta.shape)
            touching = np.any(np.sum(nearest**2, axis=2) < CONTACT_NM**2, axis=1)
            fraction = len(np.unique(self.group[touching])) / len(self.residues)
        return ca, fraction, ligand

    def mean(self, snapshots, count):
        ca, contacts, ligand = map(np.asarray, zip(*snapshots, strict=True))
        if len(ca) != count or not np.isfinite(ca).all() or not np.isfinite(ligand).all():
            raise ValueError("incomplete or nonfinite control comparison")
        a, b = np.mean([_rmsds(frame[self.matched], self.initial, self.pocket) for frame in ca], axis=0)
        result = dict(ca_drift_nm=float(a), pocket_ca_drift_nm=float(b))
        if self.target is not None:
            scores = score_frames(self.target, self.starts, ca, start=self.start,
                                  ligand_selector=self.selector, ligands=ligand)
            for key in ("ca_rmsd_nm", "pocket_ca_rmsd_nm", "ligand_rmsd_nm"):
                if key in scores:
                    result["target_" + key] = float(scores[key].mean())
            if "ligand_rmsd_nm" in scores:
                result["target_ligand_within_2A_fraction"] = float(np.mean(scores["ligand_rmsd_nm"] <= 0.2))
        if len(self.ligand):
            e, f = float(np.mean(contacts > 0)), float(contacts.mean())
            result.update(ligand_contact_fraction=e, initial_contact_fraction=f)
        return result


def _control(path, source, obs, prepared, config, xyz, box, device):
    """Resume at replica boundaries. Save CA coordinates so a new target needs no new dynamics."""
    count = source["frames"]
    shape = (count, len(obs.ca), 3)
    pose_shape = (count, len(obs.ligand), 3)
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if json.loads(str(cache["source"])) == source:
                ca, contacts, ligands = cache["ca"], cache["contacts"], cache["ligands"]
                if (ca.shape != shape or contacts.shape != (count,) or ligands.shape != pose_shape
                        or not np.all((0 <= contacts) & (contacts <= 1))):
                    raise ValueError(f"{path}: invalid cached control")
                return obs.mean(zip(ca, contacts, ligands, strict=True), count)
    # Pin the observed production backend even when the user selected auto.
    settings = replace(config, run=replace(config.run, backend=source["backend"]), metad=replace(config.metad))
    frames = simulate(prepared, settings, xyz, box, source["duration_ps"], source["seed"], device, samples=count)
    ca, contacts, ligands = np.empty(shape), np.empty(count), np.empty(pose_shape)
    for i, (positions, cell, backend) in zip(range(count), frames, strict=True):
        if backend != source["backend"]:
            raise ValueError("control and production backends differ")
        ca[i], contacts[i], ligands[i] = obs.snapshot(positions, cell)
    result = obs.mean(zip(ca, contacts, ligands, strict=True), count)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        np.savez(staged, source=json.dumps(source), ca=ca, contacts=contacts, ligands=ligands)
        staged.replace(path)
    return result


def _replicas(out, config, start, workdir, device, *, starts, replica_index=None):
    from .workflow import _check_equilibration, load_prepared

    local = Config.load(workdir / "config.yaml")
    if local.task != config.task or local.run.walkers != 1:
        raise ValueError("control comparison requires same-task independent replicas")
    prepared = load_prepared(workdir, local)
    equil = workdir / "equil"
    data = (equil / "state.xml").read_bytes()
    record = _check_equilibration(equil, prepared.meta, data)
    state = mm.XmlSerializer.deserialize(data.decode())
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    obs = _Observables(prepared, xyz, box, config.evaluation, starts=starts, start=start,
                       selector=config.evaluation_ligand)
    duration = config.run.length_ns * 1000
    dt = local.run.timestep_fs / 1000
    steps = max(1, round(duration / dt))
    for replica in (range(local.run.replicas) if replica_index is None else [replica_index]):
        directory = workdir / f"rep{replica}"
        run = load_run_metadata(directory)
        settings = run["settings"]
        if (run["structure_id"] != prepared.meta["structure_id"] or run["task"] != local.task
                or settings["walker_dirs"] or settings["trajectory_atoms"] is not None
                or not math.isclose(dt, run["timestep_ps"])):
            raise ValueError(f"{directory}: expected a matching full-system trajectory")
        with zipfile.ZipFile(directory / "checkpoint.zip") as archive:
            checkpoint = json.loads(archive.read("meta.json"))
        count = checkpoint["n_frames"]
        pace = run["bias"]["pace"]
        interval = pace * settings["trajectory_hills"]
        if (not isinstance(count, int) or count < 1 or count > steps or interval <= 0
                or count != checkpoint["step"] // interval or checkpoint["step"] != checkpoint["n_hills"] * pace
                or checkpoint["step"] != pace * round(duration / (pace * dt))):
            raise ValueError(f"{directory}: incomplete production for the requested control length")
        frames = read_dcd(directory / "traj.dcd", len(xyz), count)
        metad = obs.mean((obs.snapshot(x, b) for x, b in frames), count)
        # A separate stream from production, pilot and candidate validation.
        base = local.run.seed
        seed = (base + 2_000_003 + start * 100_000 + 1000 * replica) % 2147483646 + 1 if base else 0
        source = dict(version=2, start=start, replica=replica, structure_id=run["structure_id"],
                      state_sha256=record["state_sha256"], duration_ps=duration, seed=seed,
                      frames=count, backend=run["backend"], platform=local.run.platform, contact_nm=CONTACT_NM)
        path = out / f"start{start}" / f"rep{replica}.npz"
        md = _control(path, source, obs, prepared, local, xyz, box, device)
        # Unbiased snapshots evenly divide the requested run, including its final step.
        # Production saves every interval and can have unsaved steps at the end.
        yield dict(start=start, replica=replica, seed=seed, frames=count, backend=run["backend"],
                   structure_id=run["structure_id"], state_sha256=record["state_sha256"],
                   max_step_offset=abs(steps - interval * count), md=md, metad=metad)


def compare(root: Path, config: Config, starts: list[Path], device=None, *, devices=None, report=None) -> dict:
    """Compare raw trajectory averages, without eligibility filters or WT reweighting."""
    out = Path(root) / "controls"
    with directory_lock(out):
        if devices and len(devices) > 1:
            with TemporaryDirectory(dir=out) as folder:
                target = json.dumps([config.evaluation, config.evaluation_ligand])
                items = [(f"{i}_{r}", [i, r, target, Path(folder) / f"{i}_{r}.json"]) for i, path in enumerate(starts)
                         for r in range(Config.load(path / "config.yaml").run.replicas)]
                dispatch(root, "control", items, devices)
                replicas = [json.loads(args[-1].read_text()) for _, args in items]
        else:
            device = devices[0] if devices else device
            replicas = [row for i, path in enumerate(starts)
                        for row in _replicas(out, config, i, Path(path), device, starts=starts)]
        if not replicas:
            raise ValueError("control comparison requires at least one replica")
        means = {arm: {key: float(np.mean([r[arm][key] for r in replicas])) for key in replicas[0][arm]}
                 for arm in ("md", "metad")}
        result = dict(task=config.task, replicas=replicas, mean=means,
                      averaging="Unweighted frame means per replica, then equal replica means. "
                                "Drifts use the equilibrated structure, a global CA fit and each start's initial site.")
        if config.task == "apo-to-holo":
            result["contacts"] = (f"Heavy-atom contacts within {CONTACT_NM} nm using minimum images. "
                                  "ligand_contact_fraction counts frames touching any initial pocket residue. "
                                  "initial_contact_fraction averages the fraction of those residues touched.")
        if config.evaluation:
            result["target_sha256"] = hashlib.sha256(Path(config.evaluation).read_bytes()).hexdigest()
            result["evaluation_ligand"] = config.evaluation_ligand
        with TemporaryDirectory(dir=out) as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            path.replace(report if report is not None else out / path.name)
        return result
