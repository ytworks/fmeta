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


def test_terminal_resonance_and_side_chain_exchange_do_not_fake_a_lost_pose():
    chem = pytest.importorskip("rdkit.Chem")
    top = app.Topology()
    chain = top.addChain()
    for name in ("ASP", "GLY", "ALA"):
        residue = top.addResidue(name, chain)
        top.addAtom("CA", app.element.carbon, residue)
        if name == "ASP":
            for label in ("OD1", "OD2"):
                top.addAtom(label, app.element.oxygen, residue)
    ligand = top.addResidue("LIG", top.addChain())
    for name in "NCNC":
        top.addAtom(name, app.Element.getBySymbol(name), ligand)
    fit = [0, 3, 4]
    xyz = np.array([[.2, .1, .1], [.3, .2, .1], [.1, .2, .1], [.5, .1, .1], [.2, .6, .1],
                    [.73, .2, .1], [.83, .2, .1], [.95, .25, .1], [.83, .34, .1]])
    block = chem.MolToMolBlock(chem.MolFromSmiles("NC(=[NH2+])C"))
    meta = dict(fit_atoms=fit, reference_xyz_nm=xyz[fit], predicted_contacts=[[1, 5, .43]],
                ligand_molblock=block)
    p = SimpleNamespace(topology=top, positions=xyz, selection=classify(top, [5, 6, 7, 8]), meta=meta)
    f = Features.build(p, [0, 1])
    box = np.eye(3) * 4
    moved = xyz.copy()
    moved[[1, 2, 5, 7]] = xyz[[2, 1, 7, 5]]
    moved[5:] += box[1]
    drift = f.drift(moved, box, xyz, box)
    assert drift["pose_nm"] == pytest.approx(0, abs=1e-12)
    assert drift["contacts"] == 1
    moved[5:] += [.4, 0, 0]
    drift = f.drift(moved, box, xyz, box)
    assert drift["pose_nm"] == pytest.approx(.4)
    assert drift["contacts"] == 0


@pytest.mark.parametrize(("smiles", "count"), [
    ("COP(=O)([O-])[O-]", 6), ("c1ccccc1", 12), ("CC(=O)O", 1),
])
def test_permutations_respect_chemistry(smiles, count):
    from fmeta.analysis.poses import mappings

    chem = pytest.importorskip("rdkit.Chem")
    mol = chem.MolFromSmiles(smiles)
    assert len(mappings(mol, mol)) == count


def test_no_enantiomeric_mapping():
    from fmeta.analysis.poses import mappings

    chem = pytest.importorskip("rdkit.Chem")
    with pytest.raises(ValueError, match="stereochemistry"):
        mappings(chem.MolFromSmiles("C[C@H](O)Cl"), chem.MolFromSmiles("C[C@@H](O)Cl"))
