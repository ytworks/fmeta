"""Representative choice uses validation results, including a shortfall of stable poses."""

from types import SimpleNamespace

import numpy as np
import openmm.app as app
import pytest

from fmeta.analysis.conformations import Features, stable_selection
from fmeta.system.selection import classify


def test_independent_chain_images_in_clustering_and_drift():
    top = app.Topology()
    for _ in range(2):
        chain = top.addChain()
        for _ in range(2):
            residue = top.addResidue("ALA", chain)
            top.addAtom("CA", app.element.carbon, residue)
            top.addAtom("CB", app.element.carbon, residue)
    top.addAtom("C", app.element.carbon, top.addResidue("LIG", top.addChain()))
    fit = [0, 2, 4, 6]
    xyz = np.array([[.2, .1, .1], [.2, .2, .1], [.5, .1, .1], [.5, .2, .1],
                    [.5, .6, .1], [.5, .5, .1], [.2, .6, .1], [.2, .5, .1], [.3, .3, .1]])
    meta = dict(fit_atoms=fit, reference_xyz_nm=xyz[fit], predicted_contacts=[[1, 8, 0.15]])
    p = SimpleNamespace(topology=top, positions=xyz, selection=classify(top, [8]), meta=meta)
    f = Features.build(p, [1, 2])
    box = np.array([[4., 0., 0.], [0., 4., 0.], [2., 2., 3.]])
    moved = xyz.copy()
    moved[4:8] += box[2]
    moved[8] -= box[1]
    original = moved.copy()
    np.testing.assert_allclose(f.vector(moved, box), f.vector(xyz, box), atol=1e-12)
    earlier = xyz.copy()
    earlier[:4] += 1.1 * box[0]
    result = f.drift(moved, box, earlier, 1.1 * box)
    assert result == pytest.approx(dict(global_nm=0, pocket_nm=0, pose_nm=0, contacts=1), abs=1e-12)
    np.testing.assert_array_equal(moved, original)


def test_stable_first_with_supplement_and_population_order():
    x = np.array([[0], [1], [2], [3], [4], [5], [5.01]])
    weights = np.array([0.05, 0.1, 0.05, 0.1, 0.1, 0.2, 0.4])
    ids = np.arange(6)
    winners = stable_selection(x, weights, ids, [True] * 5 + [False])
    assert set(winners) == set(range(5))
    winners = stable_selection(x, weights, ids, [True] * 4 + [False] * 2)
    assert set(winners[:4]) == set(range(4))
    assert winners[-1] == 5
