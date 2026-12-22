"""Physical potential energies for structure selection, one row per saved DCD frame."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import NamedTuple

import openmm.unit as unit


class Sample(NamedTuple):
    frame: int                         # one-based, in this replica or walker
    step: int
    time_ps: float
    potential_kj_mol: float            # whole system, without metadynamics or restraints
    cv1: float
    cv2: float
    wall_kj_mol: float

    @classmethod
    def columns(cls, pocket: bool, fields=None):
        if pocket:
            cvs = dict(d1="d1_nm", d2="d2_nm", contacts="contacts", water="water", chi1="chi1", rg="rg_nm")
            cvs = tuple(cvs[name] for name in (fields or ("d1", "d2")))
        else:
            cvs = ("s_nm", "rho_nm")
        return (*cls._fields[:4], *cvs, "wall_kj_mol")


def _rows(handle, n_frames, pocket, fields):
    """Read the checkpointed prefix only, leaving the file positioned just after it."""
    if handle.readline().rstrip() != ",".join(Sample.columns(pocket, fields)):
        raise ValueError(f"{handle.name}: expected the energy log header")
    for index in range(1, n_frames + 1):
        line = handle.readline()
        try:
            frame, step, *values = line.rstrip().split(",")
            row = Sample(int(frame), int(step), *map(float, values))
            if not line.endswith("\n") or row.frame != index or not all(map(math.isfinite, row)):
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(f"{handle.name}: missing or invalid energy for DCD frame {index}") from None
        yield row


def read_samples(workdir, n_frames: int, pocket: bool = False, fields=None):
    with (Path(workdir) / "energies.csv").open() as handle:
        yield from _rows(handle, n_frames, pocket, fields)
        if handle.read(1):
            raise ValueError(f"{handle.name}: energy rows beyond the checkpoint, resume the run first")


class FrameRecorder:
    """Keep energies.csv on the same checkpoint frame counter as traj.dcd."""

    def __init__(self, workdir, resume_frames: int | None = None, pocket: bool = False, fields=None):
        path = Path(workdir) / "energies.csv"
        self.n_frames = resume_frames or 0
        if self.n_frames:
            with path.open("r+") as handle:
                for _ in _rows(handle, self.n_frames, pocket, fields):
                    pass
                handle.truncate(handle.tell())     # a crash may have left a partial last row
        self._handle = path.open("a" if self.n_frames else "w", newline="")
        self._writer = csv.writer(self._handle, lineterminator="\n")
        if not self.n_frames:
            self._writer.writerow(Sample.columns(pocket, fields))

    def record(self, state, step, time_ps, s, rho, wall) -> None:
        """Use the same OpenMM State as the DCD writer, with physical force groups selected."""
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        row = Sample(self.n_frames + 1, step, time_ps, energy, s, rho, 0.0 if wall is None else wall)
        if not all(map(math.isfinite, row)):
            raise RuntimeError(f"non-finite energy or CV at step {step}")
        self._writer.writerow(row)
        self.n_frames += 1

    def flush(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def close(self) -> None:
        self._handle.close()
