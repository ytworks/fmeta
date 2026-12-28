"""The Holo reference supplies the site, even without a ligand SMILES."""

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest

from fmeta.config import InputConfig
from fmeta.system.inputs import read_structure, remove_ligand


def _complex(path, *, linked=False):
    topology = app.Topology()
    protein = topology.addChain("P")
    ligand = topology.addChain("L")
    carbon = app.Element.getBySymbol("C")
    for name, code in (("ALA", "A"), ("ILE", "B"), ("VAL", "C")):
        residue = topology.addResidue(name, protein, "34", code)
        topology.addAtom("CA", carbon, residue)
    for code in ("A", "B"):
        residue = topology.addResidue("LIG", ligand, "21", code)
        topology.addAtom("C1", carbon, residue)
    if linked:
        atoms = list(topology.atoms())
        topology.addBond(atoms[0], atoms[4])
    positions = np.array([[0., 0., 0.], [0.5, 0., 0.], [0., 1., 0.],
                          [0., 1.3, 0.], [0.25, 0.2, 0.]])
    with path.open("w") as handle:
        app.PDBFile.writeFile(topology, positions * unit.nanometer, handle, keepIds=True)
    return InputConfig(complex=str(path), ligand_resname="LIG", ligand_chain="L", ligand_resid="21")


def test_remove_exactly_one_ligand_without_smiles_and_preserve_pocket_labels(tmp_path):
    holo = tmp_path / "holo.pdb"
    source = _complex(holo)
    original = holo.read_bytes()
    with pytest.raises(ValueError, match="exactly one"):
        remove_ligand(source, tmp_path / "inputs")
    source.ligand_icode = "B"
    path, pocket, info = remove_ligand(source, tmp_path / "inputs")
    assert pocket == [("P", "34", "A"), ("P", "34", "B")]
    assert info["removed_ligand"]["icode"] == "B"
    residues = list(read_structure(path)[0].residues())
    assert [r.name for r in residues] == ["ALA", "ILE", "VAL", "LIG"]
    assert residues[-1].insertionCode == "A" and holo.read_bytes() == original


def test_covalent_ligand_fails_before_writing_an_apo_structure(tmp_path):
    source = _complex(tmp_path / "holo.pdb", linked=True)
    source.ligand_icode = "B"
    with pytest.raises(ValueError, match="covalent"):
        remove_ligand(source, tmp_path / "inputs")
    assert not (tmp_path / "inputs").exists()


def test_remove_free_amino_acid_excludes_its_ca_from_protein_contacts(tmp_path):
    holo = tmp_path / "holo.pdb"
    _complex(holo)
    lines = holo.read_text().splitlines()
    for i, line in enumerate(lines):
        if "LIG L  21B" in line:
            lines[i] = line.replace("LIG", "GLN").replace("C1", "CA")
    holo.write_text("\n".join(lines) + "\n")
    source = InputConfig(complex=str(holo), ligand_resname="GLN", ligand_chain="L", ligand_resid="21", ligand_icode="B")
    path, pocket, _ = remove_ligand(source, tmp_path / "inputs")
    assert pocket == [("P", "34", "A"), ("P", "34", "B")]
    assert "GLN" not in [r.name for r in read_structure(path)[0].residues()]


def test_remove_bonded_residue_group_but_refuse_disconnected_or_covalent_group(tmp_path):
    path = tmp_path / "holo.pdb"
    source = InputConfig(complex=str(path))
    source.ligand_residues = ["LIG:L:21:A", "LIG:L:21:B"]
    _complex(path)
    with pytest.raises(ValueError, match="connected"):
        remove_ligand(source, tmp_path / "inputs")
    _complex(path, linked=True)
    with pytest.raises(ValueError, match="covalent"):
        remove_ligand(source, tmp_path / "inputs")
    _complex(path)
    model = app.PDBFile(str(path))
    model.topology.addBond(*list(model.topology.atoms())[-2:])
    with path.open("w") as handle:
        app.PDBFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    protein, pocket, info = remove_ligand(source, tmp_path / "inputs")
    assert set(pocket) == {("P", "34", code) for code in "ABC"}
    assert len(info["removed_ligands"]) == 2
    assert read_structure(protein)[0].getNumResidues() == 3
