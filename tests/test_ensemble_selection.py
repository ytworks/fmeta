"""Independent ensembles: coverage, effective support, opening and held-out evaluation."""

import itertools

import numpy as np
import pytest
from experimental_weights import cross_selection, opening_shortlist, weights
from scipy.spatial.distance import cdist

from fmeta.analysis.selection import stage_scores


def test_sparse_late_window_has_separate_normalizations():
    sizes = [26, 1, 6, 2, 34]  # numbers of eligible late frames in the RbsB forward run
    ids = np.repeat(np.arange(5), sizes)
    logs = np.zeros(len(ids))
    logs[ids == 0] += 1e4  # no common energy origin across these systems
    equal = weights(logs, ids, "equal")
    assert equal[26] == pytest.approx(0.2)
    np.testing.assert_allclose(weights(logs, ids, "ess"), np.ones(len(ids)) / len(ids))
    logs[ids == 4] = -np.inf
    logs[0] += 1e3
    ess = weights(logs, ids, "ess")
    assert ess[0] == pytest.approx(ess[26])
    assert ess[ids == 4].sum() == 0
    assert ess.sum() == pytest.approx(1)


def test_opening_preserves_rare_shapes_across_starts():
    ids = np.repeat(np.arange(5), 12)
    offset = np.tile(np.arange(12), 5)
    x = (ids + 0.01 * offset)[:, None]
    w = np.where(offset > 8, 1e-6, 1.)
    selected = opening_shortlist(x, w, ids, offset, 12 - offset, offset)
    assert len(set(selected)) == 10
    assert set(ids[selected[offset[selected] > 8]]) == set(range(5))
    assert set(ids[selected[offset[selected] <= 8]]) == set(range(5))


def test_cross_selection_excludes_own_trajectory_and_failed_candidates():
    x = np.array([1, 0, 30, 31, 7, 10, 23, 24, 25, 28, 16, 9.])[:, None] / 10
    ids = np.arange(len(x)) % 3
    candidates = np.arange(0, 10)
    passed = candidates != 2
    w = np.arange(1, len(x) + 1, dtype=float)
    w /= w.sum()
    chosen = cross_selection(x, w, ids, candidates, passed)
    d = cdist(x, x[candidates])

    def loss(indices):
        return sum(w[i] * min((d[i, j] for j in indices if ids[i] != ids[j]), default=d.max() + .1)
                   for i in range(len(x)))

    assert 2 not in chosen and len(set(chosen)) == 5
    assert loss(chosen) == pytest.approx(min(map(loss, itertools.combinations(candidates[passed], 5))))
    assert cross_selection(x, w, ids * 0, candidates, passed) is None


def test_stage_scores_keep_saved_and_rejected_rows_distinct():
    ca = np.arange(9, dtype=float)
    scores = dict(ca_rmsd_nm=ca, pocket_ca_rmsd_nm=ca * 2,
                  input_ca_rmsd_nm=8 - ca, input_pocket_ca_rmsd_nm=2 * (8 - ca),
                  baseline=dict(ca_rmsd_nm=6, pocket_ca_rmsd_nm=10))
    table = stage_scores(scores, np.arange(1, 9), np.arange(2, 9),
                         np.arange(2, 9), [False] + [True] * 6, np.arange(4, 9))
    assert table["saved"]["best_ca_nm"] == 0 and table["eligible"]["best_ca_nm"] == 1
    assert table["candidates"]["best_ca_nm"] == 2 and table["passing"]["best_ca_nm"] == 3
    assert table["selected"]["improved"] == 1 and table["selected"]["closer_to_target"] == 0
    assert table["uniform_five"] == {"mean_ca_nm": 5.5, "mean_pocket_nm": 11.}
