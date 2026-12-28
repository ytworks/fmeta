"""Tiny two-chain pocket spanning a periodic face, with an independently imaged water."""

import hashlib
import json

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from fmeta import workflow
from fmeta.analysis.conformations import image_links
from fmeta.config import Config
from fmeta.engine.backend import unavailable
from fmeta.engine.equilibration import equilibrate
from fmeta.engine.platform import GPU_PLATFORMS, select_platform
from fmeta.engine.pocket import build_pocket_cv
from fmeta.engine.runner import load_run_metadata
from fmeta.engine.trajectory import read_dcd, subset_topology
from fmeta.structures import _samples
from fmeta.system.builder import Prepared
from fmeta.system.selection import classify

BOX = np.array([[4., 0., 0.], [0., 4., 0.], [.5, .3, 4.]])
XYZ = np.array([[.1, .2, .2], [.2, .2, .2], [.2, .3, .2], [.2, .3, .3],
                [.8, .3, .2], [1., .4, .2], [.2, .3, .5]])


def _interface(kind, membrane=False, pme=False):
    config = Config.from_dict(dict(task="holo-to-apo", run=dict(
        platform="Reference", timestep_fs=2., seed=97, pace_ps=.002, trajectory_ps=.002,
        trajectory_solute_only=kind == "torsion-rg", length_ns=.000004),
        equilibration=dict(heating_ps=.004, release_ps=.008, free_ps=.056, seed=31)))
    system, topology = mm.System(), app.Topology()
    system.setDefaultPeriodicBoxVectors(*BOX)
    topology.setPeriodicBoxVectors(system.getDefaultPeriodicBoxVectors())
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME if pme else mm.NonbondedForce.CutoffPeriodic)
    bonds = mm.HarmonicBondForce()
    for group in [(("SER", "N CA CB OG"),), (("GLY", "CA"), ("GLY", "CA")), (("HOH", "O"),)]:
        chain = topology.addChain()
        last = None
        for resname, names in group:
            residue = topology.addResidue(resname, chain)
            for name in names.split():
                atom = topology.addAtom(name, app.Element.getBySymbol(name[0]), residue)
                system.addParticle(atom.element.mass)
                nb.addParticle(0., .1, .01)
                if last is not None:
                    topology.addBond(last, atom)
                    bonds.addBond(last.index, atom.index, .1, 0.)
                last = atom
    system.addForce(nb)
    system.addForce(bonds)
    pocket = build_pocket_cv(kind, topology, XYZ, BOX, [1, 4, 5])
    prepared = Prepared(topology, system, XYZ.copy(), None, classify(topology, []), None, None, membrane,
                        config.system, dict(task=config.task, structure_id="test", pocket=pocket.to_dict(),
                                            n_atoms=len(XYZ)))
    return config, prepared


@pytest.mark.parametrize("membrane", [False, True])
def test_seeded_equilibration_recovers_input_assembly(membrane):
    config, p = _interface("contacts-water", membrane)
    # Equivalent placement of the second chain, before the pocket bias is attached.
    p.positions[4:6] += BOX[2]
    platform = mm.Platform.getPlatformByName("Reference")
    states = [equilibrate(p, platform, settings=config.equilibration).state for _ in range(2)]
    a, b = [s.getPositions(asNumpy=True).value_in_unit(unit.nanometer) for s in states]
    np.testing.assert_allclose(a, b, atol=1e-12)
    assert np.linalg.norm(a[2] - a[4]) < 1.


@pytest.mark.parametrize("kind", ["contacts-water", "torsion-rg"])
@pytest.mark.parametrize("requested", [None, pytest.param("openmm", marks=pytest.mark.gpu),
                                       pytest.param("cupotential", marks=pytest.mark.gpu)])
def test_production_recovers_shifted_equilibration_and_dcd(tmp_path, monkeypatch, kind, requested):
    config, prepared = _interface(kind)
    if requested:
        config.run.platform = select_platform("auto")[0].getName()
        if config.run.platform not in GPU_PLATFORMS:
            pytest.skip("no GPU platform available")
        if requested == "cupotential" and (reason := unavailable(config.run.platform, "mixed")):
            pytest.skip(reason)
        config.run.backend = requested
    context = mm.Context(prepared.system, mm.VerletIntegrator(.002), mm.Platform.getPlatformByName("Reference"))
    shifted = XYZ.copy()
    shifted[4:6] += BOX[2]
    shifted[-1] += BOX[1]
    context.setPositions(shifted)
    state = mm.XmlSerializer.serialize(context.getState(getPositions=True, getVelocities=True)).encode()
    out = tmp_path / "equil"
    out.mkdir()
    (out / "state.xml").write_bytes(state)
    (out / "equil.json").write_text(json.dumps(dict(structure_id="test",
                                                   state_sha256=hashlib.sha256(state).hexdigest())))
    systems = []
    assemble = workflow.assemble_pocket

    def check_images(outer, prepared, state):
        # The outer Context uses the inner CV's bonds when assigning periodic
        # images. Both chains move together, water remains independent.
        assert {frozenset(group) for group in outer.getMolecules()} == {frozenset(range(6)), frozenset({6})}
        assemble(outer, prepared, state)

    def load(*args):
        p = _interface(kind, pme=bool(requested))[1]
        systems.append(p.system)
        return p

    monkeypatch.setattr(workflow, "load_prepared", load)
    monkeypatch.setattr(workflow, "assemble_pocket", check_images)
    for target in (.000002, .000004):
        directory = workflow.run_stage(config, tmp_path, length_ns=target)
    run = load_run_metadata(directory)
    assert run["backend"] == (requested or "openmm")
    assert json.loads((directory / "device.json").read_text())["restored_from"] == "checkpoint"
    atoms = run["settings"]["trajectory_atoms"] or list(range(len(XYZ)))
    dcd = directory / "traj.dcd"
    frames = list(read_dcd(dcd, len(atoms), 2))
    assert np.linalg.norm(frames[0][0][2] - frames[0][0][4]) < 1.
    assert run["seed"] == config.run.seed
    if run["backend"] == "openmm":
        for system in systems:
            barostat, = (f for f in system.getForces() if isinstance(f, mm.MonteCarloBarostat))
            assert barostat.getRandomNumberSeed() == run["seed"]
    # Replay a subset/full DCD that uses a different image of the second chain.
    with dcd.open("wb") as handle:
        writer = app.DCDFile(handle, subset_topology(prepared.topology, atoms), .002 * unit.picosecond)
        for xyz, box in frames:
            moved = xyz.copy()
            moved[4:6] -= box[2]
            writer.writeModel(moved * unit.nanometer, periodicBoxVectors=box * unit.nanometer)
    replay = _samples(directory, run, prepared.selection, prepared.meta, atoms, None, links=image_links(prepared))
    for (_, whole, _), (original, _) in zip(replay, frames, strict=True):
        np.testing.assert_allclose(whole, original, atol=1e-6)


def test_experiment_overrides_device_plan_without_changing_saved_config():
    from types import SimpleNamespace

    from selection_experiment import _devices

    config, _ = _interface("contacts-water")
    config.run.mode, config.run.gpus, config.run.per_gpu = "parallel", [1, 2], 2
    args = SimpleNamespace(mode="sequential", gpus=None, per_gpu=None)
    assert _devices(config.run, args) == [1]
    args.mode, args.per_gpu = "parallel", 3
    assert _devices(config.run, args) == [1, 2] * 3
    assert config.run.gpus == [1, 2] and config.run.per_gpu == 2


def test_binding_pipeline_rejects_backend_change_before_overwriting_configuration(tmp_path):
    replica = tmp_path / "rep0"
    replica.mkdir()
    (replica / "run.yaml").write_text("backend: openmm\n")
    config = Config.from_dict(dict(run=dict(backend="cupotential", platform="Reference")))
    with pytest.raises(ValueError, match="back end"):
        workflow.run_all(config, tmp_path)
    assert not (tmp_path / "config.yaml").exists()


@pytest.mark.parametrize("backend", [None, pytest.param("openmm", marks=pytest.mark.gpu),
                                     pytest.param("cupotential", marks=pytest.mark.gpu)])
def test_reselect_uses_completed_trajectories_and_only_missing_checks(tmp_path, backend):
    """Reuse one two-chain trajectory set under a different window, estimator and shortlist."""
    from selection_experiment import main

    from fmeta.config import EnsembleSettings
    from fmeta.engine.platform import visible_gpus
    from fmeta.funnel.validate import FunnelReport
    from fmeta.scheduler import read_schedule, verify_schedule
    from fmeta.system.structure import _spec

    config, prepared = _interface("contacts-water", pme=bool(backend))
    config.run.mode = "sequential"
    if backend:
        if len(visible_gpus() or []) < 2 or select_platform("auto")[0].getName() != "CUDA":
            pytest.skip("needs two CUDA devices")
        if backend == "cupotential" and (reason := unavailable("CUDA", "mixed")):
            pytest.skip(reason)
        config.run.platform, config.run.backend = "CUDA", backend
    config.input.complex, config.input.ligand_resname = "unused.pdb", "LIG"
    config.run.replicas, config.run.length_ns = 2, .000024
    config.ensemble = EnsembleSettings(pilot_ps=.008, validation_ps=.004, adapt_bias=False)
    config.save(tmp_path / "config.yaml")
    config = Config.load(tmp_path / "config.yaml")
    start = tmp_path / "starts/model_00"
    (start / "prepared").mkdir(parents=True)
    config.save(start / "config.yaml")
    prepared.report = FunnelReport(info=dict(source={}))
    prepared.topology.setPeriodicBoxVectors(tuple(mm.Vec3(*row) for row in BOX) * unit.nanometer)
    fit = [1, 4, 5]
    workflow.save_prepared(prepared, start / "prepared",
                           dict(task=config.task, spec=_spec(config), pocket=prepared.meta["pocket"],
                                fit_atoms=fit, reference_xyz_nm=XYZ[fit].tolist(), pocket_atoms=fit))
    workflow.equilibrate_stage(config, start)
    for replica in range(2):
        workflow.run_stage(config, start, replica)
    config.evaluation = str(tmp_path / "unavailable.pdb")
    config.save(tmp_path / "config.yaml")
    protected = [tmp_path / "config.yaml", *(start / f"rep{i}/checkpoint.zip" for i in range(2))]
    initial = [p.read_bytes() for p in protected]
    options = ["--window", "full", "--estimator", "mbar", "--shortlist", "opening", "--mixing", "ess"]
    export = [str(tmp_path), *options]
    reselect = [*export, "--reselect", "--gpus", "0,1"]
    with pytest.raises(ValueError, match="validation incomplete"):
        main(export)
    main(reselect)
    path = tmp_path / "selections/full-mbar-ess-opening-wt/summary.json"
    result = json.loads(path.read_text())
    assert result["n_frames"] == 24 and len(result["validation"]) == 10
    assert result["comparison"]["crosswt"]
    missing = tmp_path / result["validation"][0]["path"] / "repeat_1.json"
    assert "evaluation" not in result
    missing.unlink()
    intact = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.glob("validation/*/repeat_*.json")}
    assert len(intact) == 19
    updated = main([*reselect, "--mode", "parallel", "--per-gpu", "1"])
    assert updated == main(export)
    assert missing.is_file() and json.loads(missing.read_text())["source"]["seed"] == (
        result["validation"][0]["repeats"][1]["seed"])
    assert all((p.stat().st_mtime_ns, p.read_bytes()) == before for p, before in intact.items())
    first, recovery = read_schedule(tmp_path / "schedule.jsonl")
    assert not verify_schedule(first) and not verify_schedule(recovery)
    assert len(first[0]["jobs"]) == 10 and len(recovery[0]["jobs"]) == 1
    assert {e["devices"][0] for e in first if e["event"] == "start"} == {0, 1}
    assert updated["backend"] == (backend or "openmm")
    assert not (tmp_path / "structures").exists()
    assert [p.read_bytes() for p in protected] == initial
