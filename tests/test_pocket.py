"""Pocket widths, bias forces and restart on an analytically solvable rectangular pocket."""

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from fmeta.engine import BiasSettings, MetadynamicsRun, RunSettings
from fmeta.engine.backend import build, resolve, unavailable
from fmeta.engine.hills import merge_hills, read_hills, sum_hills
from fmeta.engine.platform import GPU_PLATFORMS, select_platform
from fmeta.engine.pocket import PocketBias, PocketCV
from fmeta.engine.runner import check_same_run, load_run_metadata
from fmeta.engine.samples import read_samples

# Four Cα sites with unequal masses and one spectator atom outside the saved trajectory.
XYZ = np.array([[-0.65, -0.4, 0.0], [-0.65, 0.4, 0.0], [0.65, -0.4, 0.0], [0.65, 0.4, 0.0],
                [0.0, 0.0, 2.0]])
CA = [0, 1, 2, 3]
EXACT_FORCES = np.array([[1, 1.5, 0], [1, -1.5, 0], [-1, 1.5, 0], [-1, -1.5, 0], [0, 0, 0]])


def _system():
    system = mm.System()
    for mass in (12.0, 16.0, 13.0, 22.0, 10.0):
        system.addParticle(mass)
    spectator = mm.CustomExternalForce("11.25")
    spectator.addParticle(4, [])
    spectator.setForceGroup(3)
    system.addForce(spectator)
    return system


def test_axes_are_frozen_and_manual_groups_can_resolve_a_symmetric_site():
    pocket = PocketCV.from_positions(XYZ, CA)
    assert pocket.reference_nm == pytest.approx((1.3, 0.8))
    # The axes exchange order if refitted. Membership must stay fixed even then.
    moved = XYZ.copy()
    moved[:, 1] *= 2
    moved = moved[:, [1, 2, 0]] + [0.2, 7.0, 2.1]
    assert PocketCV.from_dict(pocket.to_dict()).distances(moved) == pytest.approx((1.3, 1.6))
    square = XYZ.copy()
    square[:, 0] = 0.4 * np.sign(square[:, 0])
    with pytest.raises(ValueError, match="explicit groups"):
        PocketCV.from_positions(square, CA)
    manual = PocketCV.from_positions(square, CA, [[0, 1], [2, 3], [0, 2], [1, 3]])
    assert manual.distances(XYZ) == pytest.approx((1.3, 0.8))


def _linear_bias(form):
    system = _system()
    pocket = PocketCV.from_positions(XYZ, CA)
    bias = PocketBias(system, pocket, BiasSettings(), platform=form)
    grid = bias.grid
    # The natural bicubic spline reproduces this plane exactly.
    bias.set_values(2 * grid.s[None, :] + 3 * grid.rho[:, None])
    return system, bias


@pytest.mark.parametrize("form", ["Reference", "CUDA"])
def test_pocket_bias_energy_and_gradients_on_reference(form):
    """Exercise both force expressions on Reference, including the single-force GPU path."""
    system, bias = _linear_bias(form)
    context = mm.Context(system, mm.VerletIntegrator(0.001), *select_platform("Reference"))
    context.setPositions(XYZ)
    assert bias.collective_variables(context) == pytest.approx((1.3, 0.8), abs=1e-9)
    assert bias.energy(context) == pytest.approx(5.0, abs=1e-10)
    state = context.getState(getForces=True, groups={bias.force_group})
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    np.testing.assert_allclose(forces, EXACT_FORCES, atol=1e-8, rtol=1e-8)
    for index in np.ndindex(XYZ.shape):
        delta = np.zeros_like(XYZ)
        delta[index] = 1e-5
        context.setPositions(XYZ - delta)
        minus = bias.energy(context)
        context.setPositions(XYZ + delta)
        plus = bias.energy(context)
        assert forces[index] == pytest.approx((minus - plus) / 2e-5, abs=1e-8)


@pytest.mark.gpu
@pytest.mark.parametrize("requested", ["openmm", "cupotential"])
def test_gpu_pocket_bias(requested):
    """Check the GPU force in a PME context with the actual production back end."""
    platform, properties = select_platform("auto")
    name = platform.getName()
    if name not in GPU_PLATFORMS:
        pytest.skip("no GPU platform available")
    if requested == "cupotential" and (missing := unavailable(name, "mixed")):
        pytest.skip(missing)
    system, bias = _linear_bias(name)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(0, 0, 4))
    pme = mm.NonbondedForce()
    pme.setNonbondedMethod(mm.NonbondedForce.PME)
    pme.setEwaldErrorTolerance(5e-4)
    for charge in (0.2, -0.2, -0.2, 0.2, 0.0):
        pme.addParticle(charge, 0.3, 0.1)
    system.addForce(pme)
    system.addForce(mm.MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin))
    backend = resolve(requested, name, "mixed", system)
    integrator = build(backend, system, 300.0, 1.0, 0.002, seed=17, bias=bias)
    context = mm.Context(system, integrator, platform, properties)
    context.setPositions(XYZ)
    bias.push(context)
    assert bias.collective_variables(context) == pytest.approx((1.3, 0.8), abs=2e-5)
    assert bias.energy(context) == pytest.approx(5.0, rel=1e-4)
    state = context.getState(getForces=True, groups={bias.force_group})
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    np.testing.assert_allclose(forces, EXACT_FORCES, atol=1e-5, rtol=2e-3)
    integrator.step(4)
    coords = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    assert bias.collective_variables(context) == pytest.approx(bias.pocket.distances(coords), abs=2e-5)


def _run(workdir, target, walkers=None, structure_id="test"):
    system = _system()
    topology = app.Topology()
    chain = topology.addChain()
    for _ in XYZ:
        topology.addAtom("CA", app.element.carbon, topology.addResidue("ALA", chain))
    pocket = PocketCV.from_positions(XYZ, CA)
    bias = PocketBias(system, pocket, BiasSettings(pace=4))
    simulation = app.Simulation(topology, system, mm.VerletIntegrator(0.001), *select_platform("Reference"))
    simulation.context.setPositions(XYZ)
    simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 17)
    settings = RunSettings(trajectory_hills=2, trajectory_atoms=CA, checkpoint_hills=4, walker_dirs=walkers)
    run = MetadynamicsRun(simulation, bias, workdir, settings=settings,
                          conditions={"task": "holo-to-apo", "structure_id": structure_id})
    run.run(target)
    run.close()
    return bias.grid


def test_pocket_restart_preserves_the_trajectory_and_physical_energy(tmp_path):
    whole, split = tmp_path / "whole", tmp_path / "split"
    full = _run(whole, 12)
    _run(split, 8)
    # An interrupted write after the durable checkpoint.
    with (split / "energies.csv").open("a") as handle:
        handle.write("5,40,")
    before = {p: p.read_bytes() for p in split.iterdir()}
    with pytest.raises(RuntimeError, match="structure_id"):
        _run(split, 12, structure_id="other")
    with pytest.raises(RuntimeError, match="task"):
        check_same_run(split, {})                 # a legacy binding run
    assert before == {p: p.read_bytes() for p in split.iterdir()}
    continued = _run(split, 12)
    assert np.array_equal(full.values, continued.values)
    for name in ("HILLS", "COLVAR", "energies.csv"):
        assert (whole / name).read_bytes() == (split / name).read_bytes()
    assert (whole / "traj.dcd").read_bytes()[276:] == (split / "traj.dcd").read_bytes()[276:]
    assert "d1 d2 sigma_d1 sigma_d2" in (split / "HILLS").read_text()
    assert "funnel" not in load_run_metadata(split)
    samples = list(read_samples(split, 6, pocket=True))
    assert [s.step for s in samples] == [8, 16, 24, 32, 40, 48]
    # The spectator contributes all physical energy, despite its absence from the DCD.
    assert [s.potential_kj_mol for s in samples] == pytest.approx([11.25] * 6)


def test_shared_pocket_bias_replayed_on_resume(tmp_path):
    walkers = [tmp_path / "w0", tmp_path / "w1"]
    _run(walkers[0], 4, walkers)
    _run(walkers[1], 6, walkers)
    grid = _run(walkers[0], 8, walkers)
    hills = merge_hills([read_hills(path / "HILLS") for path in walkers])
    assert len(hills) == 14
    np.testing.assert_allclose(grid.values, sum_hills(hills, grid).values, rtol=1e-7, atol=1e-7)
