"""An independent NPT control and raw production comparison from the same tiny box."""

import hashlib
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest
import yaml

from fmeta import controls
from fmeta.config import Config
from fmeta.funnel.validate import FunnelReport
from fmeta.system.builder import Prepared
from fmeta.system.selection import classify
from fmeta.system.structure import _spec
from fmeta.workflow import save_prepared

XYZ = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [2., 1., 1.]])


def _topology(ligand=False):
    top = app.Topology()
    chain = top.addChain("A")
    for residue in ("ALA", "GLY", "THR", "VAL"):
        top.addAtom("CA", app.element.carbon, top.addResidue(residue, chain))
    top.addAtom("O", app.element.oxygen, top.addResidue("LIG" if ligand else "HOH", top.addChain("B")))
    top.setUnitCellDimensions(mm.Vec3(4, 4, 4) * unit.nanometer)
    return top


def _production(start):
    cfg = Config.from_dict(dict(task="holo-to-apo", ensemble=dict(models=1, pocket_cv="widths"),
                                run=dict(platform="Reference", timestep_fs=2, seed=5, replicas=2,
                                         trajectory_solute_only=False, length_ns=1.2e-5,
                                         pace_ps=0.004, trajectory_ps=0.004)))
    top, system = _topology(), mm.System()
    system.setDefaultPeriodicBoxVectors(*top.getPeriodicBoxVectors())
    force = mm.NonbondedForce()
    force.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    for _ in XYZ:
        system.addParticle(12.)
        force.addParticle(0., 0.2, 0.)
    system.addForce(force)
    model = Prepared(top, system, XYZ, None, classify(top, []), FunnelReport(), None, False)
    (start / "prepared").mkdir(parents=True)
    cfg.save(start / "config.yaml")
    save_prepared(model, start / "prepared", dict(task=cfg.task, spec=_spec(cfg), fit_atoms=[0, 1, 2, 3],
                                                 pocket_atoms=[0, 1], reference_xyz_nm=XYZ[:4].tolist()))
    sid = model.meta["structure_id"]
    context = mm.Context(system, mm.VerletIntegrator(0.002), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(XYZ)
    data = mm.XmlSerializer.serialize(context.getState(getPositions=True)).encode()
    (start / "equil").mkdir()
    (start / "equil/state.xml").write_bytes(data)
    (start / "equil/equil.json").write_text(json.dumps(dict(structure_id=sid,
                                                            state_sha256=hashlib.sha256(data).hexdigest())))
    for i in range(2):
        rep = start / f"rep{i}"
        rep.mkdir()
        settings = dict(walker_dirs=None, trajectory_atoms=None, trajectory_hills=1)
        run = dict(task=cfg.task, structure_id=sid, timestep_ps=0.002, backend="openmm",
                   bias=dict(pace=2), settings=settings)
        (rep / "run.yaml").write_text(yaml.safe_dump(run))
        with zipfile.ZipFile(rep / "checkpoint.zip", "w") as archive:
            archive.writestr("meta.json", json.dumps(dict(step=6, n_frames=3, n_hills=3, time_ps=0.012)))
        with (rep / "traj.dcd").open("wb") as fh:
            writer = app.DCDFile(fh, top, 0.002, 0, 2)
            for change in (0., 0.1, 0.2):
                writer.writeModel((XYZ * [1 + change, 1, 1] + [1, 1, 1]) * unit.nanometer)
    return cfg


def test_controls_resume_completed_replicas_and_rescore_without_rerunning(tmp_path, monkeypatch):
    start = tmp_path / "start"
    cfg = _production(start)
    seen = []
    original = controls.simulate

    def simulate(prepared, config, xyz, box, duration_ps, seed, device, samples):
        seen.append(seed)
        np.testing.assert_allclose(xyz, XYZ)  # includes solvent
        for frame in original(prepared, config, xyz, box, duration_ps, seed, device, samples):
            yield frame
            if len(seen) == 2:
                raise RuntimeError("interrupted second replica")

    monkeypatch.setattr(controls, "simulate", simulate)
    with pytest.raises(RuntimeError, match="interrupted"):
        controls.compare(tmp_path, cfg, [start])
    assert not (tmp_path / "controls/summary.json").exists()
    result = controls.compare(tmp_path, cfg, [start])
    assert len(seen) == 3 and seen[0] != seen[1] == seen[2]
    assert result["mean"]["metad"]["pocket_ca_drift_nm"] == pytest.approx(0.05, abs=1e-6)
    assert result["mean"]["md"]["ca_drift_nm"] > 0
    assert all(r["frames"] == 3 and r["max_step_offset"] == 0 for r in result["replicas"])
    target = tmp_path / "target.pdb"
    with target.open("w") as fh:
        app.PDBFile.writeFile(_topology(), XYZ * unit.nanometer, fh)
    cfg.evaluation = str(target)
    revised = controls.compare(tmp_path, cfg, [start])
    assert len(seen) == 3
    assert revised == json.loads((tmp_path / "controls/summary.json").read_text())
    for arm in ("metad", "md"):
        assert revised["mean"][arm]["target_ca_rmsd_nm"] == pytest.approx(result["mean"][arm]["ca_drift_nm"])
    (start / "equil/state.xml").write_bytes(b"changed")
    with pytest.raises(ValueError, match="equilibration changed"):
        controls.compare(tmp_path, cfg, [start])


def test_contact_fraction_uses_minimum_images_and_counts_distinct_residues():
    top = _topology(ligand=True)
    prepared = SimpleNamespace(topology=top, selection=classify(top, [4]),
                               meta=dict(fit_atoms=[0, 1, 2, 3], pocket_atoms=[0, 1]))
    box = np.eye(3) * 4
    obs = controls._Observables(prepared, XYZ, box, None)
    wrapped = XYZ.copy()
    wrapped[4] = [3.8, 0, 0]
    measured = obs.mean([obs.snapshot(x, box) for x in (wrapped, XYZ)], 2)
    assert measured["ligand_contact_fraction"] == 0.5
    assert measured["initial_contact_fraction"] == 0.25


def test_metal_control_changes_only_the_metal_selection(monkeypatch):
    from fmeta.generation import _metal_variant

    cfg = Config.from_dict(dict(task="holo-to-apo", ensemble=True,
                                system=dict(keep_hetero=["NA", "CA"])))
    top = _topology()
    monkeypatch.setattr("fmeta.system.inputs.read_structure", lambda _: (top, XYZ))
    with pytest.raises(ValueError, match="no supported structural metals"):
        _metal_variant(cfg)
    chain = top.addChain("C")
    top.addAtom("CA", app.element.calcium, top.addResidue("CA", chain))
    other, kept, metals = _metal_variant(cfg)
    assert kept and metals == {"CA"} and not other.ensemble.keep_metals
    assert other.system.keep_hetero == ["NA"] and cfg.system.keep_hetero == ["NA", "CA"]
    again, kept, _ = _metal_variant(other)
    assert not kept and again.ensemble.keep_metals
    cfg.ensemble.keep_metals = False
    top.addAtom("MG", app.element.magnesium, top.addResidue("MG", chain))
    with pytest.raises(ValueError, match="all or none"):
        _metal_variant(cfg)
