"""Sequence mapping and the fixed fit into the original Apo or Holo frame."""

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest

from fmeta.system.alignment import reference_fit, superposition


def _ca_chains(chains):
    topology = app.Topology()
    for name, sequence in chains:
        chain = topology.addChain(name)
        for number, residue in enumerate(sequence.split(), 100):
            amino = topology.addResidue(residue, chain, str(number))
            topology.addAtom("CA", app.element.carbon, amino)
    return topology


def test_fit_matches_sequences_across_chains_and_gaps(tmp_path):
    # The reference is missing a stretch after ASP. The one visible SER of a
    # repeat cannot be assigned, so its position must not influence the fit.
    reference = _ca_chains([("A", "ALA ASP SER MET"), ("B", "THR VAL")])
    target = np.array([[1., 0., 0.], [0., 1., 0.], [10., 10., 10.],
                       [0., 0., 1.], [0., 0., 0.], [1., 1., 0.]])
    path = tmp_path / "reference.pdb"
    with path.open("w") as handle:
        app.PDBFile.writeFile(reference, target * unit.nanometer, handle, keepIds=True)
    mobile = _ca_chains([("B", "THR VAL"), ("A", "ALA ASP ILE SER SER MET")])
    indices, points = reference_fit(mobile, path)
    assert indices == [0, 1, 2, 3, 7]
    expected = target[[4, 5, 0, 1, 3]]
    moved = expected @ [[0, -1, 0], [1, 0, 0], [0, 0, 1]] + [0.1, -3.1, 2.5]
    rotation, translation, rmsd = superposition(moved, points)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    assert rmsd < 1e-12
    assert moved @ rotation.T + translation == pytest.approx(expected, abs=1e-12)
    with pytest.raises(ValueError, match="chains"):
        reference_fit(_ca_chains([("A", "THR VAL"), ("C", "ALA ASP SER MET")]), path)
    with pytest.raises(ValueError, match="does not match"):
        reference_fit(_ca_chains([("A", "LEU ASP SER MET"), ("B", "THR VAL")]), path)


def test_collinear_ca_atoms_do_not_determine_a_membrane_orientation(tmp_path):
    topology = _ca_chains([("A", "ALA ASP MET")])
    path = tmp_path / "reference.pdb"
    with path.open("w") as handle:
        app.PDBFile.writeFile(topology, np.arange(9).reshape(3, 3) * unit.nanometer, handle)
    with pytest.raises(ValueError, match="non-collinear"):
        reference_fit(topology, path)
