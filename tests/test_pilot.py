import json
from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.app as app
import pytest

from fmeta.engine.grid import BiasSettings
from fmeta.engine.pilot import adapt, calibrated, run_pilot
from fmeta.engine.pocket import PocketCV
from fmeta.system.selection import classify


def test_unbiased_fluctuations_set_separate_bounded_hill_scales():
    original = BiasSettings(sigma_s=0.03, sigma_rho=0.2)
    y = np.array([[0.4, 1.0], [0.40001, 4.0], [0.4, 1.5]])
    calibrated = adapt(original, y)
    assert calibrated.sigma_s == pytest.approx(0.015)
    assert calibrated.sigma_rho == pytest.approx(0.4)
    assert calibrated.height == pytest.approx(0.05 * original.kT)
    assert calibrated.height < original.height
    with pytest.raises(ValueError, match="two finite"):
        adapt(original, y[:1])


def test_pilot_ignores_independent_protein_image_changes(tmp_path, monkeypatch):
    topology, system = app.Topology(), mm.System()
    for _ in range(2):
        chain = topology.addChain()
        for _ in range(2):
            topology.addAtom("CA", app.element.carbon, topology.addResidue("GLY", chain))
            system.addParticle(12.)
    xyz = np.array([[0., 0., 0.], [.4, 0., 0.], [0., .5, 0.], [.4, .5, 0.]])
    box = 4 * np.eye(3)
    system.setDefaultPeriodicBoxVectors(*box)
    context = mm.Context(system, mm.VerletIntegrator(.002), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(xyz)
    initial = mm.XmlSerializer.serialize(context.getState(getPositions=True)).encode()
    ca = list(range(4))
    cv = PocketCV.from_positions(xyz, ca, [[0, 1], [2, 3], [0, 2], [1, 3]])
    meta = dict(structure_id="toy", fit_atoms=ca, pocket_atoms=ca, pocket=cv.to_dict())
    prepared = SimpleNamespace(topology=topology, selection=classify(topology, []), positions=xyz, meta=meta,
                               funnel=None)
    config = SimpleNamespace(ensemble=SimpleNamespace(pilot_ps=1., adapt_bias=True, adapt_height=False,
                                                     model_index=0),
                             run=SimpleNamespace(seed=1, timestep_fs=2.), metad=BiasSettings())

    def moved_chain(*args, **kwargs):
        for shift in box[:2]:
            moved = xyz.copy()
            moved[:2] += shift
            yield moved, box, "openmm"

    monkeypatch.setattr("fmeta.engine.pilot.simulate", moved_chain)
    (tmp_path / "equil").mkdir()
    run_pilot(tmp_path, config, prepared, initial, None)
    report = json.loads((tmp_path / "equil/pilot.json").read_text())
    np.testing.assert_allclose(report["cvs"], [cv.reference, cv.reference], atol=1e-12)
    np.testing.assert_allclose(report["global_and_pocket_drift_nm"], 0, atol=1e-12)
    assert report["bias"]["height"] == config.metad.height
    assert report["bias"]["sigma_s"] < config.metad.sigma_s
    config.ensemble.adapt_height = True
    with pytest.raises(ValueError, match="pilot"):
        calibrated(tmp_path, config, meta, initial)
    config.ensemble.model_index = 1
    other = tmp_path / "other"
    (other / "equil").mkdir(parents=True)
    run_pilot(other, config, prepared, initial, None)
    assert json.loads((other / "equil/pilot.json").read_text())["seed"] != report["seed"]
