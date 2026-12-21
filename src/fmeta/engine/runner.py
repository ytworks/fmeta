"""Production loop for two-dimensional metadynamics, with exact restart.

Files written to the work directory:

    run.yaml         CV geometry, bias settings and grid (what the analysis needs)
    HILLS, COLVAR    PLUMED-style text logs
    SYNC             with walkers: how much of each other walker's HILLS was on the grid, after
                     each read (what the analysis needs to rebuild the bias a sample felt)
    checkpoint.zip   binary checkpoint + portable State XML + bias grid + counters,
                     replaced atomically so a crash never leaves a mixed state
    traj.dcd         optional trajectory of a subset of atoms
    energies.csv     whole-system physical potential at each saved structure frame
    run.log          progress and speed
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import yaml

from .bias import GridBias
from .hills import (
    ColvarWriter,
    HillsFollower,
    HillsWriter,
    SyncWriter,
    read_hills,
    sum_hills,
    truncate_data_file,
)
from .samples import FrameRecorder
from .trajectory import TrajectoryWriter

log = logging.getLogger(__name__)
_KJ = unit.kilojoule_per_mole


@dataclass
class RunSettings:
    colvar_stride: Optional[int] = None     # MD steps between COLVAR rows (default: the pace)
    checkpoint_hills: int = 250             # hills between checkpoints
    trajectory_hills: int = 0               # hills between trajectory frames (0: no trajectory)
    trajectory_atoms: Optional[Sequence[int]] = None   # default: all atoms
    # Multiple walkers: run directories of the other walkers that share this bias.
    # Their hills are read from their HILLS files every ``sync_hills`` of our own.
    walker_dirs: Optional[Sequence] = None
    sync_hills: int = 1


class MetadynamicsRun:
    """Drives ``simulation`` with ``bias`` and keeps the on-disk record consistent."""

    def __init__(self, simulation: app.Simulation, bias: GridBias, workdir,
                 restraint_group: Optional[int] = None, settings: Optional[RunSettings] = None,
                 restart: bool = True, conditions: Optional[dict] = None):
        """``conditions`` holds entries of ``run.yaml`` that the caller states in place of what is
        read from the simulation: the back end, and the system as it was before a back end
        replaced forces in it (FM-D18)."""
        self.simulation = simulation
        self.bias = bias
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.restraint_group = restraint_group
        self.settings = settings or RunSettings()
        self.conditions = dict(conditions or {})
        task = self.conditions.get("task", "binding")
        structures = task in ("apo-to-holo", "holo-to-apo")
        if structures and self.settings.trajectory_hills <= 0:
            raise ValueError("structure generation needs a trajectory interval of at least one hill")
        if task == "holo-to-apo" and self.settings.trajectory_atoms is not None:
            # Fail before a restart can truncate anything. A hydration CV cannot
            # be independently checked against a protein-only DCD.
            bias.pocket.remap(np.sort(self.settings.trajectory_atoms))
        self.dt = simulation.integrator.getStepSize().value_in_unit(unit.picosecond)
        bias.check_platform(simulation.context)
        bias.exclude_probe(simulation.integrator)
        self.pace = bias.settings.pace
        self.stride = self.settings.colvar_stride or self.pace
        if self.pace % self.stride:
            raise ValueError("colvar_stride must divide the hill pace")
        self.n_hills = 0
        # What a continued run was restored from: "checkpoint" (the binary one: the exact state)
        # or "state" (the State XML: positions and velocities, another random stream). None: new.
        self.restored: Optional[str] = None
        self._traj: Optional[TrajectoryWriter] = None
        self._samples: Optional[FrameRecorder] = None
        self._physical_groups = set(range(32)) - bias.force_groups - {restraint_group}
        self._others = [HillsFollower(Path(d) / "HILLS")
                        for d in (self.settings.walker_dirs or [])
                        if Path(d).resolve() != self.workdir.resolve()]

        resume = restart and (self.workdir / "checkpoint.zip").exists()
        metadata = self._metadata()
        if resume or (structures and (self.workdir / "run.yaml").exists()):
            check_same_run(self.workdir, metadata)
        if structures:
            # Also cover a new walker launched directly, outside the replica scheduler.
            for other in self._others:
                if os.path.exists(other.path):
                    check_same_run(Path(other.path).parent, metadata)
        n_frames = self._restore() if resume else None
        if structures:
            self._samples = FrameRecorder(self.workdir, resume_frames=n_frames, pocket=task == "holo-to-apo",
                                          fields=bias.fields)
        if not resume:
            # A fresh run counts steps from zero, whatever equilibration came before.
            simulation.context.setStepCount(0)
            simulation.context.setTime(0.0)
            with open(self.workdir / "run.yaml", "w") as handle:
                yaml.safe_dump(metadata, handle, sort_keys=False, default_flow_style=None)
        # With shared bias, start from everything the other walkers have deposited so far
        # (after a restart _restore() has put our own hills on the grid already).
        self._sync = SyncWriter(self.workdir / "SYNC", append=resume) if self._others else None
        if self._others and self.sync_walkers():
            self.bias.push(simulation.context)
        self._hills = HillsWriter(self.workdir / "HILLS", bias.settings.bias_factor, append=resume, fields=bias.fields)
        self._colvar = ColvarWriter(self.workdir / "COLVAR", append=resume, fields=bias.fields)
        if self.settings.trajectory_hills > 0:
            self._traj = TrajectoryWriter(
                self.workdir / "traj.dcd", simulation.topology, self.dt,
                self.settings.trajectory_hills * self.pace, self.settings.trajectory_atoms,
                resume_frames=n_frames)

    # ---- bookkeeping ----------------------------------------------------
    def _metadata(self) -> dict:
        stated = dict(self.conditions)
        system = stated.pop("system", None) or system_conditions(self.simulation.system)
        data = dict(stated, **self.bias.cv_metadata(), bias=self.bias.settings.to_dict(),
                    grid=self.bias.grid.spec(), timestep_ps=self.dt, system=system,
                    settings=asdict(self.settings))
        if data["settings"]["walker_dirs"] is not None:
            data["settings"]["walker_dirs"] = [str(d) for d in data["settings"]["walker_dirs"]]
        if data["settings"]["trajectory_atoms"] is not None:
            data["settings"]["trajectory_atoms"] = [int(i) for i in data["settings"]["trajectory_atoms"]]
        return data

    def _restraint_energy(self) -> float:
        if self.restraint_group is None:
            return 0.0
        state = self.simulation.context.getState(getEnergy=True, groups={self.restraint_group})
        return state.getPotentialEnergy().value_in_unit(_KJ)

    def checkpoint(self) -> None:
        context = self.simulation.context
        for writer in (self._hills, self._colvar, self._traj, self._samples, self._sync):
            if writer is not None:
                writer.flush()
        state = context.getState(getPositions=True, getVelocities=True, getParameters=True,
                                 getIntegratorParameters=True)
        meta = dict(n_hills=self.n_hills, step=int(context.getStepCount()),
                    time_ps=context.getStepCount() * self.dt,
                    n_frames=None if self._traj is None else self._traj.n_frames)
        grid_bytes = io.BytesIO()
        np.save(grid_bytes, self.bias.grid.values)
        path = self.workdir / "checkpoint.zip"
        tmp = self.workdir / "checkpoint.zip.tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as archive:
            archive.writestr("checkpoint.chk", context.createCheckpoint())
            archive.writestr("state.xml", mm.XmlSerializer.serialize(state))
            archive.writestr("bias.npy", grid_bytes.getvalue())
            archive.writestr("meta.json", json.dumps(meta))
        with open(tmp, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def sync_walkers(self) -> int:
        """Add the hills the other walkers wrote since the last call and record how much of each
        of their files is on the grid now. Returns how many hills were added."""
        added = 0
        for other in self._others:
            hills = other.read_new()
            if hills is not None:
                self.bias.grid.add_hills(hills.s, hills.rho, hills.height)
                added += len(hills)
        if self._others:
            self._sync.write(self.n_hills, self._others)
        return added

    def _restore(self) -> Optional[int]:
        context = self.simulation.context
        meta = rollback_to_checkpoint(self.workdir)
        with zipfile.ZipFile(self.workdir / "checkpoint.zip") as archive:
            values = np.load(io.BytesIO(archive.read("bias.npy")))
            binary = archive.read("checkpoint.chk")
            xml = archive.read("state.xml").decode()
        try:
            context.loadCheckpoint(binary)
            self.restored = "checkpoint"
        except Exception as error:  # different platform or hardware: use the portable state
            log.warning("binary checkpoint unusable (%s); restoring from State XML", error)
            context.setState(mm.XmlSerializer.deserialize(xml))
            self.restored = "state"
        self.n_hills = int(meta["n_hills"])

        replayed = sum_hills(read_hills(self.workdir / "HILLS"), self.bias.grid)
        if self._others:
            # A shared bias is whatever all the HILLS files hold right now: the
            # other walkers have moved on (or rolled back) since our checkpoint.
            self.bias.set_values(replayed.values, context)
        else:
            self.bias.set_values(values, context)
            scale = max(1.0, float(np.abs(values).max()))
            if np.abs(replayed.values - values).max() > 1e-6 * scale:
                log.warning("bias grid in the checkpoint differs from the replayed HILLS file")
        log.info("restarted from %d hills (%.3f ns)", self.n_hills, meta["time_ps"] / 1000)
        return meta.get("n_frames")

    # ---- main loop ------------------------------------------------------
    def run(self, n_hills: int) -> None:
        """Run until ``n_hills`` hills have been deposited in total."""
        context = self.simulation.context
        settings = self.bias.settings
        start_hills, start_time = self.n_hills, time.time()
        try:
            while self.n_hills < n_hills:
                for _ in range(self.pace // self.stride):
                    self.simulation.step(self.stride)
                    t = context.getStepCount() * self.dt
                    s, rho = self.bias.collective_variables(context)
                    bias, wall = self.bias.energy(context), self._restraint_energy()
                    if not np.isfinite([s, rho, bias, wall]).all():
                        # Nothing of this is written: a restart continues from the last checkpoint.
                        raise RuntimeError(
                            f"the simulation broke down before t = {t:.3f} ps: values that are not finite "
                            f"({self.bias.fields[0]} = {s} nm, {self.bias.fields[1]} = {rho} nm, "
                            f"bias = {bias} kJ/mol, walls = {wall} kJ/mol)")
                    self._colvar.write(t, s, rho, bias, wall)
                height = self.bias.hill_height(bias)
                self.bias.grid.add_hill(s, rho, height)
                self._hills.write(t, s, rho, settings.sigma_s, settings.sigma_rho, height)
                self.n_hills += 1
                if self._others:
                    self._hills.release()               # let the other walkers see this hill
                    if self.n_hills % self.settings.sync_hills == 0:
                        self.sync_walkers()
                self.bias.push(context)
                if self._traj is not None and self.n_hills % self.settings.trajectory_hills == 0:
                    if self._samples is None:
                        state = context.getState(getPositions=True)
                    else:
                        # The hill update changes only the bias. Select physical forces directly
                        # so the energy and coordinates come from one state, even for solute DCDs.
                        state = context.getState(getPositions=True, getEnergy=True, groups=self._physical_groups)
                        self._samples.record(state, context.getStepCount(), t, s, rho, wall)
                    self._traj.write(state)
                if self.n_hills % self.settings.checkpoint_hills == 0:
                    self.checkpoint()
                    self._log_progress(start_hills, start_time, n_hills)
        finally:
            for writer in (self._hills, self._colvar, self._traj, self._samples, self._sync):
                if writer is not None:
                    writer.flush()
        if self.n_hills % self.settings.checkpoint_hills:   # not already written in the loop
            self.checkpoint()
            self._log_progress(start_hills, start_time, n_hills)

    def _log_progress(self, start_hills: int, start_time: float, target: int) -> None:
        elapsed = max(time.time() - start_time, 1e-9)
        simulated_ns = (self.n_hills - start_hills) * self.pace * self.dt / 1000.0
        line = (f"hills {self.n_hills}/{target}  time {self.n_hills * self.pace * self.dt / 1000:.3f} ns"
                f"  speed {simulated_ns / elapsed * 86400:.1f} ns/day")
        log.info(line)
        with open(self.workdir / "run.log", "a") as handle:
            handle.write(line + "\n")

    def close(self) -> None:
        for writer in (self._hills, self._colvar, self._traj, self._samples, self._sync):
            if writer is not None:
                writer.close()


def system_conditions(system: mm.System) -> dict:
    """What a run holds fixed about its system: the particle count and the barostat."""
    record = dict(particles=system.getNumParticles(), barostat=None, pressure_bar=None)
    for force in system.getForces():
        if hasattr(force, "getDefaultPressure"):
            pressure = np.ravel(force.getDefaultPressure().value_in_unit(unit.bar)).tolist()
            record.update(barostat=type(force).__name__,
                          pressure_bar=pressure[0] if len(pressure) == 1 else pressure)
    return record


def _differences(stored, now, name: str) -> list:
    """The entries of ``stored`` (from a run.yaml) that ``now`` does not repeat, as text."""
    if isinstance(stored, dict) and isinstance(now, dict):
        return [line for key in stored for line in _differences(stored[key], now.get(key), f"{name}.{key}")]
    numbers = all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (stored, now))
    if math.isclose(stored, now, rel_tol=1e-9, abs_tol=1e-12) if numbers else stored == now:
        return []
    return [f"{name}: {stored} there, {now} now" if len(f"{stored}{now}") < 60 else f"{name} differs"]


def check_same_run(workdir, now: dict) -> None:
    """Refuse to continue the run in ``workdir`` under other conditions than its ``run.yaml``
    states, before any of its files is touched: its hills and samples would no longer be those
    of one bias and one system. ``now`` holds entries as ``run.yaml`` does; an entry that one
    side lacks is not judged, except that legacy runs always belong to the binding task,
    with no structure identity. The length, device, checkpoint interval and how often
    walkers read each other may change. The set of
    walkers may only grow: the workflow refuses a run that leaves a walker with hills out."""
    stored = load_run_metadata(workdir)
    stored.setdefault("task", "binding")
    stored.setdefault("structure_id", None)
    now = {"task": "binding", "structure_id": None, **now}
    if "backend" in now:
        stored.setdefault("backend", "openmm")      # a run.yaml from before the entry existed
    judged = [(key, key, stored, now) for key in
              ("task", "structure_id", "funnel", "pocket", "bias", "grid", "timestep_ps", "system", "backend")]
    judged += [(f"settings.{key}", key, stored.get("settings", {}), now.get("settings", {}))
               for key in ("trajectory_hills", "trajectory_atoms")]    # one trajectory file has one layout
    differences = [line for name, key, there, here in judged if key in there and key in here
                   for line in _differences(there[key], here[key], name)]
    if differences:
        raise RuntimeError(f"{workdir} holds a run made under other conditions and is not continued "
                           f"({'; '.join(differences)}). Use a new directory, or the conditions of its run.yaml.")


def rollback_to_checkpoint(workdir) -> dict:
    """Cut HILLS, COLVAR and a walker's SYNC back to what the last checkpoint knows about and
    return the checkpoint's counters. Safe to call more than once."""
    workdir = Path(workdir)
    with zipfile.ZipFile(workdir / "checkpoint.zip") as archive:
        meta = json.loads(archive.read("meta.json"))
    kept = truncate_data_file(workdir / "HILLS", keep_rows=int(meta["n_hills"]))
    if kept != int(meta["n_hills"]):
        raise RuntimeError(f"{workdir}/HILLS has {kept} rows but the checkpoint expects "
                           f"{meta['n_hills']}")
    truncate_data_file(workdir / "COLVAR", max_time=meta["time_ps"])
    if (workdir / "SYNC").exists():     # its first column is the hill count of the line
        truncate_data_file(workdir / "SYNC", max_time=int(meta["n_hills"]))
    return meta


def discard_run_without_checkpoint(workdir) -> None:
    """Remove the record of a run that never wrote a checkpoint. Such a run starts again from
    nothing, and with walkers no other walker may read the hills it leaves behind."""
    for name in ("HILLS", "COLVAR", "SYNC", "traj.dcd", "energies.csv"):
        (Path(workdir) / name).unlink(missing_ok=True)


def load_run_metadata(workdir) -> dict:
    with open(Path(workdir) / "run.yaml") as handle:
        return yaml.safe_load(handle)
