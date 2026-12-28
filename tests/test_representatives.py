"""Population reweighting and representative frames on known distributions."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from experimental_weights import _sliced, mbar_logs
from scipy.interpolate import CubicSpline

from fmeta.analysis.representatives import _log_weight, diagnostics, log_weights, medoids
from fmeta.engine import BiasSettings, FunnelBias, MetadynamicsRun, RunSettings
from fmeta.engine.adaptive_pocket import ContactsWaterCV
from fmeta.engine.hills import read_colvar, read_hills
from fmeta.engine.pocket import PocketBias
from fmeta.engine.samples import read_samples
from fmeta.testing.toy import make_simulation, make_toy


def _integral(values):
    return np.trapezoid(np.trapezoid(values))


def test_tempered_toy_returns_normalized_equilibrium_density():
    """At the analytic WT limit the estimated density has both the right shape and integral."""
    settings = BiasSettings(bias_factor=8)
    toy = make_toy()
    s, rho = np.meshgrid(np.linspace(0.5, 1.5, 121), np.linspace(0.001, 0.8, 101))
    energy = toy.well_energy(s, rho) + toy.funnel.restraint_energy(s, rho)
    density = rho * np.exp(-energy / settings.kT)
    bias = np.log(density) * settings.kT / settings.fes_scale
    sampled = density * np.exp(-bias / settings.kT)
    # Even a large accumulated additive constant must cancel from the weights.
    logw = _log_weight(bias + 1e5, bias + 1e5, settings)
    actual = sampled / _integral(sampled) * np.exp(logw)
    np.testing.assert_allclose(actual, density / _integral(density), rtol=1e-10)


def _run_toy(path, **limits):
    toy = make_toy(lower=1.05)  # nonzero wall, excluded from the metadynamics correction
    settings = BiasSettings(pace=4, bias_factor=7.5, sigma_s=0.08, **limits)
    bias = FunnelBias(toy.system, toy.funnel, settings)
    sim = make_simulation(toy, timestep=0.002, seed=12)
    run = MetadynamicsRun(sim, bias, path, toy.restraint_group,
                          RunSettings(colvar_stride=2, trajectory_hills=2, checkpoint_hills=4),
                          conditions=dict(task="apo-to-holo"))
    run.run(7)  # three frames, one more hill before the checkpoint
    run.close()
    return settings, bias.grid


def _frames(path):
    return [SimpleNamespace(directory=path, count=3, sample=row) for row in read_samples(path, 3)]


def test_grid_coverage_distinguishes_deposits_from_saved_frames(tmp_path):
    _run_toy(tmp_path, s_min=1.25)
    coverage = {}
    # Clamped values still contribute to the replay, never to selection.
    assert np.isneginf(log_weights(tmp_path, 3, coverage=coverage)).all()
    assert coverage == dict(outside_grid_hills=7, outside_grid_frames=3)
    assert np.isneginf(mbar_logs(_frames(tmp_path), "full")).all()


def test_replay_uses_pre_hill_values_and_keeps_walls_separate(tmp_path):
    settings, grid = _run_toy(tmp_path)
    col = read_colvar(tmp_path / "COLVAR")
    hills = read_hills(tmp_path / "HILLS")
    assert col["wall"][3] > 0
    u, v = np.meshgrid(grid.s, grid.rho)
    expected = []
    for i in (1, 3, 5):
        table = np.zeros_like(u)
        for j in range(i):
            for sign in (-1, 1):
                r2 = ((u - hills.s[j]) / hills.sigma_s[j])**2 + ((v - sign*hills.rho[j]) / hills.sigma_rho[j])**2
                table += hills.height[j] * np.exp(-0.5 * r2)
        numerator = _integral(np.exp(settings.fes_scale * table / settings.kT))
        denominator = _integral(np.exp(table / settings.delta_kT))
        expected.append(col["bias"][2*i+1] / settings.kT - np.log(numerator / denominator))
    np.testing.assert_allclose(log_weights(tmp_path, 3), expected, atol=1e-12)
    with pytest.raises(ValueError, match="checkpoint"):
        log_weights(tmp_path, 2)
    path = tmp_path / "HILLS"
    data = np.loadtxt(path)
    data[1, 5] *= 2
    np.savetxt(path, data)
    with pytest.raises(ValueError, match="WT height"):
        log_weights(tmp_path, 3)


def test_replay_custom_pocket_without_reflection_or_walls(tmp_path):
    toy = make_toy(site_s=0.77)
    toy.system.removeForce(toy.system.getNumForces() - 1)
    # The mobile toy particle plays the part of the one water oxygen.
    pocket = ContactsWaterCV((1, 2), ((1, 2),), (0,), (0.2, 0.5))
    bias = PocketBias(toy.system, pocket, BiasSettings(pace=4))
    sim = make_simulation(toy, timestep=0.002, seed=12)
    run = MetadynamicsRun(sim, bias, tmp_path, settings=RunSettings(trajectory_hills=1),
                          conditions=dict(task="holo-to-apo"))
    run.run(3)
    run.close()
    weights = log_weights(tmp_path, 3)
    assert weights[0] == 0 and 0 < weights[1] < weights[2]
    colvar = np.loadtxt(tmp_path / "COLVAR")
    colvar[-1, 4] = 1
    np.savetxt(tmp_path / "COLVAR", colvar)
    with pytest.raises(ValueError, match="wall"):
        log_weights(tmp_path, 3)


def test_medoids_follow_weighted_distance_and_exclude_masked_rows():
    x = np.array([0, 1, 2, 3, 10, 11, 12], float)[:, None]
    w = np.array([1, 0, 4, 1, 2, 1, 1])
    np.testing.assert_array_equal(medoids(x, w, 2), [2, 4])
    np.testing.assert_array_equal(medoids(x, w * 1e300, 2), [2, 4])
    with pytest.raises(ValueError, match="positive-weight"):
        medoids(x, w, 7)
    with pytest.raises(ValueError, match="finite"):
        medoids(x, np.full(len(x), np.nan), 2)


def test_repeated_frames_and_concentrated_weights_still_give_distinct_rows():
    x = np.zeros((2000, 2))
    w = np.ones(len(x))
    w[17] = 1e8  # every quantile maps to this one observation
    picked = medoids(x, w, 5)
    assert len(set(picked)) == 5 and picked[0] == 17
    np.testing.assert_array_equal(picked, medoids(x, w, 5))
    w[5:] = 0
    assert set(medoids(x, w, 5)) == set(range(5))
    # A systematic subsample of an alternating series can contain only one of its states.
    alternating = (np.arange(1024) % 2)[:, None]
    pair = medoids(alternating, np.ones(len(alternating)), 2)
    assert set(alternating[pair, 0]) == {0, 1}


def test_diagnostics_rebalance_time_windows_and_flag_missing_support():
    x = np.array([0, 0, 1, 0, 1, 1])[:, None]
    replica = [0, 0, 0, 1, 1, 1]
    late = [False, False, True, False, True, True]
    report = diagnostics(x, [1, 1, 2, 3, 0, 1], [0, 5], replica, late)
    assert report["mass"] == [5/8, 3/8]
    assert report["replica_mass"] == [[0.5, 0.5], [0.75, 0.25]]
    assert report["replica_support"] == [2, 2]
    assert report["ess"] == pytest.approx(4)
    assert report["early_late_tv"] == 1 and report["warnings"]
    assert report["max_replica_tv"] == pytest.approx(1/8)
    report = diagnostics(x, [1, 1, 2, 3, 0, 0], [0, 5], replica, late)
    assert report["late_mass"] is None and report["early_late_tv"] is None
    assert report["replica_support"] == [2, 1] and report["warnings"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("window", ["full", "second_half"])
def test_sliced_replay_does_not_require_other_windows(tmp_path, monkeypatch, window):
    from fmeta.analysis import fes

    _run_toy(tmp_path)
    solve = fes.sliced_log_weights
    size = 3 if window == "full" else 2

    def only_requested(bias, counts):
        if counts.sum() != size:
            raise ArithmeticError("failed to converge")
        return solve(bias, counts)

    monkeypatch.setattr(fes, "sliced_log_weights", only_requested)
    # The middle frame failed a contact filter. It still enters the in-grid fit.
    eligible = _frames(tmp_path)[::2]
    result = mbar_logs(eligible, window)
    assert np.isfinite(result).tolist() == [window == "full", True]
    other = "second_half" if window == "full" else "full"
    with pytest.raises(ValueError, match=rf"{other}.*MBAR failed.*failed to converge"):
        mbar_logs(eligible, other)


def test_sliced_replay_respects_the_window_but_keeps_prior_hills(tmp_path):
    settings, grid = _run_toy(tmp_path)
    hills = read_hills(tmp_path / "HILLS")
    # On this short toy there is one slice per window. Its weights are
    # proportional to exp(V/RT) at the midpoint, up to a common offset.
    for window, frames, n in (("full", [1, 3, 5], 2), ("second_half", [3, 5], 3)):
        result = mbar_logs(_frames(tmp_path), window)
        work = grid.empty_copy()
        for j in range(n):
            work.add_hill(hills.s[j], hills.rho[j], hills.height[j])
        along_s = CubicSpline(work.s, work.values, axis=1, bc_type="natural")
        expected = [CubicSpline(work.rho, along_s(hills.s[i]), bc_type="natural")(hills.rho[i]) / settings.kT
                    for i in frames]
        np.testing.assert_allclose(np.diff(result[-len(frames):]), np.diff(expected), atol=1e-10, rtol=0)


def test_estimator_padding_sensitivity_with_the_toy_wall():
    from fmeta.engine.grid import BiasGrid

    toy = make_toy()
    settings = BiasSettings()
    hills = np.zeros((4, 7))
    hills[:, 0] = [1., 2., 3., 4.]
    hills[:, 1] = [0.75, 0.85, 0.9, 1.]
    hills[:, 2] = 0.15
    hills[:, 5] = 3.
    # Same resolution and visited region with a different amount of unused grid.
    tp, mbar = [], []
    for top in (0.8, 1.6):
        grid = BiasGrid(0.5, 1.5, 101, top, round(top * 100) + 1, 0.05, 0.1)
        s, rho = np.meshgrid(grid.s, grid.rho)
        assert toy.funnel.restraint_energy(s, rho).max() > 0
        grid.add_hill(*hills[0, [1, 2, 5]])
        tp.append(_log_weight(grid.values, 1., settings))
        mbar.append(_sliced(grid, settings, hills, np.arange(4), np.ones(4, dtype=bool), 0., 4.))
    assert tp[1] > tp[0]
    np.testing.assert_allclose(mbar[0], mbar[1], atol=1e-12)
