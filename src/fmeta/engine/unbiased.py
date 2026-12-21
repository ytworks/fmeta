"""Independent, unrestrained NPT trajectories for calibration and candidate validation."""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np
import openmm as mm
import openmm.unit as unit

from ..system.builder import add_barostat
from . import backend
from .equilibration import _clone
from .platform import select_platform


def _box(box):
    """Validate the reduced, lower triangular OpenMM cell in nanometres."""
    cell = np.array(box, dtype=float, copy=True)
    if (cell.shape != (3, 3) or not np.isfinite(cell).all() or np.any(np.diag(cell) <= 0)
            or np.any(np.triu(cell, k=1) != 0)):
        raise ValueError("unbiased dynamics needs finite, reduced periodic box vectors")
    # The DCD conversion from cosines can put a rhombic box just past the
    # half-width bound by roundoff. Do not silently reduce a different cell.
    for i, j in ((1, 0), (2, 0), (2, 1)):
        half = cell[j, j] / 2
        if abs(cell[i, j]) > half * (1 + 1e-12):
            raise ValueError("unbiased dynamics needs reduced periodic box vectors")
        cell[i, j] = np.clip(cell[i, j], -half, half)
    return cell


def _system(prepared, temperature, pressure, seed):
    """Leave the prepared system intact, including its funnel when present."""
    system = _clone(prepared.system)
    removable = {"FunnelRestraint", "FunnelBias", "PocketBias", "FunnelCVs", "PocketCVs",
                 "PredictedContactRestraint"}
    for i in reversed(range(system.getNumForces())):
        force = system.getForce(i)
        posres = (hasattr(force, "getNumGlobalParameters") and
                  any(force.getGlobalParameterName(j) == "fm_posres_scale"
                      for j in range(force.getNumGlobalParameters())))
        if (force.getForceGroup() == prepared.restraint_group or force.getName() in removable or posres
                or hasattr(force, "getDefaultPressure")):
            system.removeForce(i)
    add_barostat(system, temperature, pressure, prepared.membrane)
    if seed:
        system.getForce(system.getNumForces() - 1).setRandomNumberSeed(seed)
    return system


def simulate(prepared, config, xyz, box, duration_ps, seed, device=None, samples=20):
    """Yield independent snapshots as (positions_nm, box_nm, backend_name).

    Each call begins a fresh trajectory from a complete solvated state. Use
    production integration parameters and the nearest whole number of steps
    (at least one). The final snapshot is always at the last step.
    """
    run = config.run
    dt = run.timestep_fs / 1000.0
    if not (math.isfinite(duration_ps) and duration_ps > 0 and math.isfinite(dt) and dt > 0):
        raise ValueError("unbiased duration and integration step must be finite and positive")
    if not isinstance(samples, Integral) or isinstance(samples, bool) or samples < 1:
        raise ValueError("unbiased sample count must be a positive integer")
    if not isinstance(seed, Integral) or not 0 <= seed <= 2**31 - 1:
        raise ValueError("unbiased seed must be a nonnegative OpenMM seed")
    seed = int(seed)
    steps = max(1, round(duration_ps / dt))
    count = min(steps, int(samples))
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (prepared.system.getNumParticles(), 3) or not np.isfinite(xyz).all():
        raise ValueError("unbiased dynamics requires finite coordinates of the entire solvated system")
    vectors = tuple(mm.Vec3(*row) * unit.nanometer for row in _box(box))
    temperature = config.system.temperature
    system = _system(prepared, temperature, config.system.pressure, seed)
    system.setDefaultPeriodicBoxVectors(*vectors)
    platform, properties = select_platform(run.platform, run.precision, device)
    chosen = backend.resolve(run.backend, platform.getName(), run.precision, system, vectors)
    integrator = backend.build(chosen, system, temperature, run.friction, dt, seed, box=vectors)
    context = mm.Context(system, integrator, platform, properties)
    context.setPositions(xyz * unit.nanometer)
    tolerance = integrator.getConstraintTolerance()
    context.applyConstraints(tolerance)
    context.computeVirtualSites()
    if seed:
        context.setVelocitiesToTemperature(temperature * unit.kelvin, seed)
    else:
        context.setVelocitiesToTemperature(temperature * unit.kelvin)
    context.applyVelocityConstraints(tolerance)
    context.setStepCount(0)
    context.setTime(0.0)
    previous = 0
    for index in range(1, count + 1):
        stop = steps * index // count
        integrator.step(stop - previous)
        previous = stop
        state = context.getState(getPositions=True, getEnergy=True)
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        energies = (state.getPotentialEnergy(), state.getKineticEnergy())
        if (not np.isfinite(positions).all() or
                not all(math.isfinite(e.value_in_unit(unit.kilojoule_per_mole)) for e in energies)):
            raise RuntimeError(f"nonfinite unbiased trajectory at step {stop}")
        yield positions, _box(cell), chosen.name
