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


def test_whole_peptide_separate_from_protein_but_not_one_of_its_residues(tmp_path):
    path = tmp_path / "peptide.pdb"
    path.write_text(
        "ATOM      1  CA  SER A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  LEU A   2       5.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  CA  GLY B   8       0.000   3.000   0.000  1.00  0.00           C\n"
        "ATOM      4  C   GLY B   8       1.500   3.000   0.000  1.00  0.00           C\n"
        "ATOM      5  N   ALA B   9       2.830   3.000   0.000  1.00  0.00           N\n"
        "ATOM      6  CA  ALA B   9       4.300   3.000   0.000  1.00  0.00           C\nEND\n")
    source = InputConfig(complex=str(path), ligand_residues=["GLY:B:8", "ALA:B:9"])
    protein, pocket, _ = remove_ligand(source, tmp_path / "apo")
    assert [r.name for r in read_structure(protein)[0].residues()] == ["SER", "LEU"]
    assert pocket == [("A", "1", ""), ("A", "2", "")]
    source.ligand_residues = ["GLY:B:8"]
    with pytest.raises(ValueError, match="covalent"):
        remove_ligand(source, tmp_path / "partial")
    # Even without a recorded bond the two CAs alone do not make two free amino acids.
    source.ligand_residues = ["SER:A:1"]
    with pytest.raises(ValueError, match="amino acid|polymer"):
        remove_ligand(source, tmp_path / "ambiguous")


@pytest.mark.parametrize("suffix, split", [(".pdb", False), (".pdb", True), (".cif", False)])
def test_same_chain_hetero_amino_acids(tmp_path, suffix, split):
    path = tmp_path / ("same_chain" + suffix)
    top = app.Topology()
    chain = top.addChain("A")
    protein = top.addResidue("ALA", chain, "1")
    top.addAtom("CA", app.element.carbon, protein)
    top.addAtom("C", app.element.carbon, protein)
    for number in ("2", "3"):
        residue = top.addResidue("GLY", chain, number)
        top.addAtom("N", app.element.nitrogen, residue)
        top.addAtom("CA", app.element.carbon, residue)
        top.addAtom("C", app.element.carbon, residue)
    xyz = np.array([[0, 0, 0], [.15, 0, 0], [.15, .3, 0], [0, .3, 0], [-.15, .3, 0],
                    [.15, .6, 0], [0, .6, 0], [-.15, .6, 0]])
    writer = app.PDBxFile if suffix == ".cif" else app.PDBFile
    with path.open("w") as handle:
        writer.writeFile(top, xyz * unit.nanometer, handle, keepIds=True)
    lines = ["HETATM" + line[6:] if line.startswith("ATOM") and "GLY" in line else line
             for line in path.read_text().splitlines()]
    if split:
        lines.insert(next(i for i, line in enumerate(lines) if line.startswith("HETATM    6")), "TER")
    path.write_text("\n".join(lines) + "\n")
    source = InputConfig(complex=str(path), ligand_residues=["GLY:A:2"])
    _, pocket, info = remove_ligand(source, tmp_path / "apo")
    assert pocket == [("A", "1", "")]
    assert info["removed_ligand"]["resid"] == "2"
    assert [r["resid"] for r in info["excluded_free_amino_acids"]] == ["3"]
    with pytest.raises(ValueError, match="keep a free amino acid"):
        remove_ligand(source, tmp_path / "keep", keep_hetero=["GLY"])
    # An explicit link must survive even where OpenMM makes a spurious C-N bond.
    if suffix == ".pdb":
        path.write_text(path.read_text().replace("END\n", "CONECT    2    3\nEND\n"))
    else:
        columns = [f"ptnr{i}_label_{key}_id" for i in (1, 2) for key in ("asym", "comp", "seq", "atom")]
        with path.open("a") as handle:
            handle.write("loop_\n_struct_conn.id\n_struct_conn.conn_type_id\n")
            handle.writelines(f"_struct_conn.{column}\n" for column in columns)
            handle.write("bond1 covale A ALA 1 C A GLY 2 N\n#\n")
    with pytest.raises(ValueError, match="covalent"):
        remove_ligand(source, tmp_path / "linked")
