"""Representative choice uses validation results, including a shortfall of stable poses."""

import numpy as np

from fmeta.analysis.conformations import stable_selection


def test_stable_first_with_supplement_and_population_order():
    x = np.array([[0], [1], [2], [3], [4], [5], [5.01]])
    weights = np.array([0.05, 0.1, 0.05, 0.1, 0.1, 0.2, 0.4])
    ids = np.arange(6)
    winners = stable_selection(x, weights, ids, [True] * 5 + [False])
    assert set(winners) == set(range(5))
    winners = stable_selection(x, weights, ids, [True] * 4 + [False] * 2)
    assert set(winners[:4]) == set(range(4))
    assert winners[-1] == 5
