"""Per-frame potentials for structure generation on the analytic toy."""

import numpy as np
import pytest

from fmeta.engine import BiasSettings, FunnelBias, MetadynamicsRun, RunSettings
from fmeta.engine.samples import FrameRecorder, read_samples
from fmeta.engine.trajectory import read_dcd
from fmeta.testing.toy import make_simulation, make_toy


def _produce(path, hills):
    toy = make_toy(lower=1.05)       # nonzero wall at the starting position
    bias = FunnelBias(toy.system, toy.funnel, BiasSettings(pace=2))
    simulation = make_simulation(toy, timestep=0.002, seed=12)
    settings = RunSettings(trajectory_atoms=[0], trajectory_hills=2, checkpoint_hills=4)
    run = MetadynamicsRun(simulation, bias, path, toy.restraint_group, settings,
                          conditions=dict(task="apo-to-holo", structure_id="toy"))
    run.run(hills)
    run.close()
    return toy


def test_saved_potential_excludes_bias_and_walls(tmp_path):
    toy = _produce(tmp_path, 12)
    rows = list(read_samples(tmp_path, 6))
    assert rows[0].wall_kj_mol > 0
    assert [row.step for row in rows] == [4, 8, 12, 16, 20, 24]
    frames = read_dcd(tmp_path / "traj.dcd", 1, 6)
    for row, (xyz, box) in zip(rows, frames, strict=True):
        displacement = xyz[0] - toy.positions[1]
        assert np.allclose(box, 12 * np.eye(3))
        assert displacement[2] == pytest.approx(row.cv1, abs=1e-6)
        regularized = np.sqrt(np.dot(displacement[:2], displacement[:2]) + toy.funnel.eps**2)
        assert regularized == pytest.approx(row.cv2, abs=1e-6)
        physical = toy.well_energy(row.cv1, np.sqrt(row.cv2**2 - toy.funnel.eps**2))
        assert row.potential_kj_mol == pytest.approx(physical, abs=1e-9)


def test_energy_restart_recovers_only_the_checkpoint_prefix(tmp_path):
    _produce(tmp_path / "whole", 12)
    path = tmp_path / "parts"
    _produce(path, 6)
    log = path / "energies.csv"
    with log.open("a") as handle:
        handle.write("4,16,0.032,-100000,1,0,0\n5,20,0.")
    with pytest.raises(ValueError, match="beyond the checkpoint"):
        list(read_samples(path, 3))
    _produce(path, 12)
    assert log.read_bytes() == (tmp_path / "whole" / "energies.csv").read_bytes()
    with pytest.raises(ValueError, match="frame 7"):
        FrameRecorder(path, resume_frames=7)
