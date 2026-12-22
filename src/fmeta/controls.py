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

from .config import Config
from .engine.runner import load_run_metadata
from .engine.trajectory import read_dcd, subset_topology
from .engine.unbiased import simulate
from .scheduler import directory_lock
from .structures import CONTACT_NM
from .system.alignment import check_fit_points, reference_fit, superposition
from .system.imaging import _wrap, make_whole


def _rmsds(xyz, reference, pocket):
    check_fit_points(xyz)
    rotation, translation, drift = superposition(xyz, reference)
    offset = xyz[pocket] @ rotation.T + translation - reference[pocket]
    return drift, float(np.sqrt(np.mean(np.sum(offset**2, axis=1))))


class _Observables:
    """Reduce both trajectories identically before measuring displacements."""

    def __init__(self, prepared, xyz, box, target_path):
        meta = prepared.meta
        self.fit = np.array(meta["fit_atoms"])
        self.site = meta["pocket_atoms"]
        self.pocket = np.isin(self.fit, self.site)
        if not self.pocket.any():
            raise ValueError("control comparison needs an input-matched pocket CA")
        self.protein = prepared.selection.protein
        self.topology = subset_topology(prepared.topology, self.protein, for_pdb=True)
        self.ligand = prepared.selection.heavy_atoms("ligand")
        if len(self.ligand):
            atoms = list(prepared.topology.atoms())
            residues = [atoms[i].residue.index for i in self.site]
            self.residues, self.group = np.unique(residues, return_inverse=True)
        self.initial = self._ca(xyz, box)
        check_fit_points(self.initial)
        self.target = None
        if target_path:
            indices, reference = reference_fit(prepared.topology, target_path)
            _, self.match, target_indices = np.intersect1d(self.fit, indices, return_indices=True)
            self.target = np.asarray(reference)[target_indices]
            check_fit_points(self.target)
            if not self.pocket[self.match].any():
                raise ValueError("evaluation structure has no common pocket CA")

    def _ca(self, xyz, box):
        ca = xyz[self.fit]
        # Coordinates from the integrator are normally already whole. Only
        # rebuild the protein if consecutive sites may cross a box boundary.
        if np.any(np.abs(np.diff(ca, axis=0)) > np.diag(box) / 2):
            whole = make_whole(self.topology, xyz[self.protein], box, assemble=np.arange(len(self.protein)))
            ca = whole[np.searchsorted(self.protein, self.fit)]
        return ca

    def snapshot(self, xyz, box):
        ca = self._ca(xyz, box)
        fraction = 0.0
        if len(self.ligand):
            # Without a funnel, ligand and protein can cross box faces independently.
            delta = xyz[self.site, None] - xyz[self.ligand]
            nearest = _wrap(delta.reshape(-1, 3), box).reshape(delta.shape)
            touching = np.any(np.sum(nearest**2, axis=2) < CONTACT_NM**2, axis=1)
            fraction = len(np.unique(self.group[touching])) / len(self.residues)
        return ca, fraction

    def mean(self, snapshots, count):
        totals = np.zeros(6)
        n = 0
        for ca, fraction in snapshots:
            totals[:2] += _rmsds(ca, self.initial, self.pocket)
            if self.target is not None:
                totals[2:4] += _rmsds(ca[self.match], self.target, self.pocket[self.match])
            totals[4:] += (float(fraction > 0), fraction)
            n += 1
        if n != count or not np.isfinite(totals).all():
            raise ValueError("incomplete or nonfinite control comparison")
        a, b, c, d, e, f = (totals / n).tolist()
        result = dict(ca_drift_nm=a, pocket_ca_drift_nm=b)
        if self.target is not None:
            result.update(target_ca_rmsd_nm=c, target_pocket_ca_rmsd_nm=d)
        if len(self.ligand):
            result.update(ligand_contact_fraction=e, initial_contact_fraction=f)
        return result


def _control(path, source, obs, prepared, config, xyz, box, device):
    """Resume at replica boundaries. Save CA coordinates so a new target needs no new dynamics."""
    count = source["frames"]
    shape = (count, *obs.initial.shape)
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if json.loads(str(cache["source"])) == source:
                ca, contacts = cache["ca"], cache["contacts"]
                if (ca.shape != shape or contacts.shape != (count,) or not np.isfinite(ca).all()
                        or not np.all((0 <= contacts) & (contacts <= 1))):
                    raise ValueError(f"{path}: invalid cached control")
                return obs.mean(zip(ca, contacts, strict=True), count)
    # Pin the observed production backend even when the user selected auto.
    settings = replace(config, run=replace(config.run, backend=source["backend"]), metad=replace(config.metad))
    frames = simulate(prepared, settings, xyz, box, source["duration_ps"], source["seed"], device, samples=count)
    ca, contacts = np.empty(shape), np.empty(count)
    for i, (positions, cell, backend) in zip(range(count), frames, strict=True):
        if backend != source["backend"]:
            raise ValueError("control and production backends differ")
        ca[i], contacts[i] = obs.snapshot(positions, cell)
    result = obs.mean(zip(ca, contacts, strict=True), count)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        np.savez(staged, source=json.dumps(source), ca=ca, contacts=contacts)
        staged.replace(path)
    return result


def _replicas(out, config, start, workdir, device):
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
    obs = _Observables(prepared, xyz, box, config.evaluation)
    duration = config.run.length_ns * 1000
    dt = local.run.timestep_fs / 1000
    steps = max(1, round(duration / dt))
    for replica in range(local.run.replicas):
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
        source = dict(start=start, replica=replica, structure_id=run["structure_id"],
                      state_sha256=record["state_sha256"], duration_ps=duration, seed=seed,
                      frames=count, backend=run["backend"], platform=local.run.platform, contact_nm=CONTACT_NM)
        path = out / f"start{start}" / f"rep{replica}.npz"
        md = _control(path, source, obs, prepared, local, xyz, box, device)
        # Unbiased snapshots evenly divide the requested run, including its final step.
        # Production saves every interval and can have unsaved steps at the end.
        yield dict(start=start, replica=replica, seed=seed, frames=count, backend=run["backend"],
                   structure_id=run["structure_id"], state_sha256=record["state_sha256"],
                   max_step_offset=abs(steps - interval * count), md=md, metad=metad)


def compare(root: Path, config: Config, starts: list[Path], device=None) -> dict:
    """Compare raw trajectory averages, without eligibility filters or WT reweighting."""
    out = Path(root) / "controls"
    with directory_lock(out):
        replicas = [row for i, path in enumerate(starts) for row in _replicas(out, config, i, Path(path), device)]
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
        with TemporaryDirectory(dir=out) as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            path.replace(out / path.name)
        return result
