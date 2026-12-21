"""The independent NPT branch starts from complete snapshots, without production bias."""

from types import SimpleNamespace

import numpy as np
import openmm as mm
import pytest

from fmeta.config import Config
from fmeta.engine.unbiased import simulate

XYZ = np.array([[0.3, 0.2, 0.1], [0.401, 0.2, 0.1], [1.3, 0.6, 0.9]])
BOX = np.array([[3.5, 0., 0.], [0., 3.5, 0.], [1.75, 1.75, 2.5]])


def _setup():
    config = Config()
    config.run.platform = "Reference"
    config.run.timestep_fs = 2
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    for mass in (12., 1., 16.):
        system.addParticle(mass)
        nb.addParticle(0., 0.2, 0.)
    system.addForce(nb)
    system.addConstraint(0, 1, 0.1)
    return config, SimpleNamespace(system=system, membrane=False, restraint_group=None)


def test_unbiased_trajectory_has_no_restraints_and_hits_last_step():
    config, prepared = _setup()
    expected = list(simulate(prepared, config, XYZ, BOX, 0.014, 41))
    assert len(expected) == 7
    for name, group in (("FunnelRestraint", 31), ("FunnelBias", 30)):
        restraint = mm.CustomExternalForce("1e5*x")
        restraint.addParticle(2, [])
        restraint.setForceGroup(group)
        restraint.setName(name)
        prepared.system.addForce(restraint)
    prepared.restraint_group = 31
    before = mm.XmlSerializer.serialize(prepared.system), config.to_dict()
    actual = list(simulate(prepared, config, XYZ, BOX, 0.014, 41, samples=3))
    # Seven steps split across three snapshots at steps 2, 4 and 7.
    for (xyz, box, name), step in zip(actual, (2, 4, 7), strict=True):
        np.testing.assert_allclose(xyz, expected[step - 1][0], atol=1e-12)
        assert np.linalg.norm(xyz[1] - xyz[0]) == pytest.approx(0.1, abs=2e-6)
        np.testing.assert_allclose(box, BOX)
        assert name == "openmm"
    another = list(simulate(prepared, config, XYZ, BOX, 0.014, 42, samples=1))
    assert not np.allclose(another[0][0], actual[-1][0])
    assert before == (mm.XmlSerializer.serialize(prepared.system), config.to_dict())


def test_unbiased_requires_a_valid_solvated_frame():
    config, prepared = _setup()
    with pytest.raises(ValueError, match="solvated"):
        next(simulate(prepared, config, XYZ[:-1], BOX, 0.01, 42))
    with pytest.raises(ValueError, match="box"):
        next(simulate(prepared, config, XYZ, np.zeros_like(BOX), 0.01, 42))
