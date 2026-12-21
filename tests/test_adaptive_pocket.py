"""Independent coordinate and gradient checks for the ligand-free pocket observables."""

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from fmeta.engine import BiasSettings, MetadynamicsRun, RunSettings
from fmeta.engine.backend import build, resolve, unavailable
from fmeta.engine.platform import GPU_PLATFORMS, select_platform
from fmeta.engine.pocket import PocketBias, build_pocket_cv, pocket_from_dict
from fmeta.engine.runner import load_run_metadata
from fmeta.engine.samples import read_samples
from fmeta.engine.trajectory import read_dcd

BOX = np.array([[4., 0., 0.], [0., 4., 0.], [0.5, 0.3, 4.]])
XYZ = np.array([[.2, .2, .2], [.2, .3, .2], [.1, .3, .2], [.1, .4, .3],  # SER: N, CA, CB, OG
                [.5, .7, .2], [1., .3, .2], [.9, .3, .2],                 # GLY: CA, ALA: CA, CB
                [-.2, .3, .2], [1.3, .3, .2]])                             # two water oxygens
CA = (1, 4, 5)
KINDS = ("contacts-water", "torsion-rg")


def _setup(kind, platform="Reference"):
    topology = app.Topology()
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*BOX)
    topology.setPeriodicBoxVectors(system.getDefaultPeriodicBoxVectors())
    chain = topology.addChain()
    for name, names in (("SER", "N CA CB OG"), ("GLY", "CA"), ("ALA", "CA CB"), ("HOH", "O"), ("HOH", "O")):
        residue = topology.addResidue(name, chain)
        for atom in names.split():
            element = app.Element.getBySymbol(atom[0])
            topology.addAtom(atom, element, residue)
            system.addParticle(element.mass)
    pocket = build_pocket_cv(kind, topology, XYZ, BOX, CA)
    bias = PocketBias(system, pocket, BiasSettings(pace=2, sigma_rho=0.2), platform=platform)
    # Linear potential provides an exact chain rule check through both collective variables.
    bias.set_values(2 * bias.grid.s[None, :] + 3 * bias.grid.rho[:, None])
    return topology, system, bias


def _moved():
    xyz = XYZ.copy()
    xyz[3, 1] -= 0.2       # rotate the only chi1 by pi/2
    xyz[7] += BOX[2]       # water across a tilted periodic face
    return xyz


@pytest.mark.parametrize("kind", KINDS)
def test_pocket_numerical_gradients_and_remapping(kind):
    _, system, bias = _setup(kind)
    pocket = pocket_from_dict(bias.cv_metadata()["pocket"])
    xyz = _moved()
    if kind == "contacts-water":
        # Only the terminal residues form a non-neighbour pair. One nearby
        # oxygen is inside the switch and one is a third of the way through it.
        switch = 1 - 10 / 27 + 15 / 81 - 6 / 243
        expected = (0.5, (1 / (1 + (0.3 / 0.35)**6) + switch / (1 + (0.4 / 0.35)**6)) / 3)
        subset = [2, 4, 6, 7, 8]
        with pytest.raises(ValueError, match="solvent"):
            pocket.remap(subset[:-1])
    else:
        expected = (0.5, np.sqrt((0.25 + 0.41 + 0.64) / 9))
        subset = [0, 1, 2, 3, 4, 5]
    assert pocket.remap(subset).evaluate(xyz[subset], BOX) == pytest.approx(expected, abs=1e-10)
    context = mm.Context(system, mm.VerletIntegrator(0.001), *select_platform("Reference"))
    context.setPositions(xyz)
    assert bias.collective_variables(context) == pytest.approx(expected, abs=1e-9)
    assert bias.energy(context) == pytest.approx(np.dot(expected, [2, 3]), abs=1e-9)
    state = context.getState(getForces=True, groups={bias.force_group})
    forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    for index in np.ndindex(xyz.shape):
        delta = np.zeros_like(xyz)
        delta[index] = 1e-6
        minus = pocket.evaluate(xyz - delta, BOX)
        plus = pocket.evaluate(xyz + delta, BOX)
        expected_force = np.dot(np.subtract(minus, plus), [2, 3]) / 2e-6
        assert forces[index] == pytest.approx(expected_force, abs=2e-7)


@pytest.mark.parametrize("kind", KINDS)
def test_adaptive_pocket_resume_and_energy_columns(tmp_path, kind):
    for stop in (2, 4):
        topology, system, bias = _setup(kind)
        sim = app.Simulation(topology, system, mm.VerletIntegrator(0.001), *select_platform("Reference"))
        sim.context.setPositions(_moved())
        settings = RunSettings(trajectory_hills=1, checkpoint_hills=2)
        run = MetadynamicsRun(sim, bias, tmp_path, settings=settings, conditions={"task": "holo-to-apo"})
        run.run(stop)
        run.close()
        del sim, run
    pocket = pocket_from_dict(load_run_metadata(tmp_path)["pocket"])
    rows = read_samples(tmp_path, 4, pocket=True, fields=pocket.fields)
    for row, (xyz, box) in zip(rows, read_dcd(tmp_path / "traj.dcd", len(XYZ), 4), strict=True):
        assert (row.cv1, row.cv2) == pytest.approx(pocket.evaluate(xyz, box), abs=1e-6)
        assert row.potential_kj_mol == 0.0


@pytest.mark.gpu
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("requested", ["openmm", "cupotential"])
def test_gpu_adaptive_pocket(kind, requested):
    platform, properties = select_platform("auto")
    name = platform.getName()
    if name not in GPU_PLATFORMS:
        pytest.skip("no GPU platform available")
    if requested == "cupotential" and (missing := unavailable(name, "mixed")):
        pytest.skip(missing)
    _, system, bias = _setup(kind, name)
    pme = mm.NonbondedForce()
    pme.setNonbondedMethod(mm.NonbondedForce.PME)
    pme.setEwaldErrorTolerance(5e-4)
    for _ in XYZ:
        pme.addParticle(0.0, 0.1, 0.01)
    system.addForce(pme)
    system.addForce(mm.MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin))
    backend = resolve(requested, name, "mixed", system)
    integrator = build(backend, system, 300., 1., 0.002, seed=17, bias=bias)
    context = mm.Context(system, integrator, platform, properties)
    context.setPositions(_moved())
    bias.push(context)
    expected = bias.pocket.evaluate(_moved(), BOX)
    assert bias.collective_variables(context) == pytest.approx(expected, abs=2e-5)
    assert bias.energy(context) == pytest.approx(np.dot(expected, [2, 3]), rel=1e-4)
    integrator.step(4)
    xyz = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    assert bias.collective_variables(context) == pytest.approx(bias.pocket.evaluate(xyz, BOX), abs=2e-5)
