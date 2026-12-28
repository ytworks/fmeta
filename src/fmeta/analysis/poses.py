"""Ligand geometry in the protein frame. No fit is ever made on ligand coordinates."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from ..system.imaging import _wrap


def molecule(prepared, workdir=None):
    """Get the stereochemical ligand in simulation heavy-atom order."""
    from rdkit import Chem

    block = prepared.meta.get("ligand_molblock")
    if block:
        mol = Chem.MolFromMolBlock(block)
    elif workdir is not None:  # directories created before the stored atom map
        mol = Chem.MolFromMolFile(str(Path(workdir) / "inputs/ligand.sdf"))
    else:
        raise ValueError("missing prepared ligand chemistry")
    atoms = list(prepared.topology.atoms())
    symbols = [atoms[i].element.symbol for i in prepared.selection.heavy_atoms("ligand")]
    if mol is None or [a.GetSymbol() for a in mol.GetAtoms()] != symbols:
        raise ValueError("ligand heavy atoms disagree with the prepared topology")
    return mol


def _resonance_graph(mol):
    """Normalise terminal resonance pairs, retaining the hydrogen count and stereochemistry.

    Examples include carboxylates, phosphate oxygens and amidinium nitrogens.
    The oxygen of an OH is not interchangeable with a carbonyl oxygen.
    Only the matching copy is modified. The original molecule retains its bond orders.
    """
    from rdkit import Chem

    graph = Chem.Mol(mol)
    for centre in graph.GetAtoms():
        groups = defaultdict(list)
        for atom in centre.GetNeighbors():
            if atom.GetDegree() != 1 or atom.GetSymbol() not in ("N", "O", "S"):
                continue
            bond = graph.GetBondBetweenAtoms(centre.GetIdx(), atom.GetIdx())
            order = bond.GetBondTypeAsDouble()
            if order in (1, 2):
                key = atom.GetAtomicNum(), atom.GetTotalNumHs(), atom.GetFormalCharge() - order
                groups[key].append((atom, bond))
        for (_, hydrogens, charge), group in groups.items():
            if len({bond.GetBondType() for _, bond in group}) < 2:
                continue
            for atom, bond in group:
                bond.SetBondType(Chem.BondType.SINGLE)
                atom.SetFormalCharge(int(charge + 1))
                atom.SetNumExplicitHs(hydrogens)
                atom.SetNoImplicit(True)
    graph.UpdatePropertyCache(strict=False)
    return graph


def mappings(mobile, target):
    """Rows of mobile heavy-atom indices in target order, including all automorphisms."""
    if mobile.GetNumAtoms() != target.GetNumAtoms() or mobile.GetNumBonds() != target.GetNumBonds():
        raise ValueError("ligand heavy-atom graphs differ")
    matches = _resonance_graph(mobile).GetSubstructMatches(
        _resonance_graph(target), uniquify=False, useChirality=True, maxMatches=10001)
    if not matches:
        raise ValueError("ligand connectivity or stereochemistry differs")
    if len(matches) > 10000:
        raise ValueError("more than 10000 ligand symmetry mappings")
    return np.asarray(matches, dtype=int)


def pose_rmsd(mobile, target, permutations):
    delta = mobile[permutations] - target
    return float(np.sqrt(np.sum(delta * delta, axis=2).mean(axis=1).min()))


_NEIGHBOURS = np.array(list(product((-1, 0, 1), repeat=3)))


def local_ligand(ligand, pocket, box):
    """Move the whole ligand to the image nearest the pocket in its own unrotated cell."""
    offset = ligand.mean(axis=0) - pocket.mean(axis=0)
    # Component-wise wrapping alone need not give the shortest vector in a tilted cell.
    images = _wrap(offset[None], box) + _NEIGHBOURS @ box
    return ligand + (images[np.argmin(np.sum(images * images, axis=1))] - offset)


def experimental_ligand(topology, xyz, template, selector):
    """Identify the experimental ligand after selection. Keep its observed positions."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDetermineBonds

    from ..system.inputs import ligand_residue
    from ..system.selection import ION_RESIDUES, LIPID_RESIDUES, PROTEIN_RESIDUES, WATER_RESIDUES

    def heavy(residue):
        return [a for a in residue.atoms() if a.element and a.element.symbol != "H"]

    if selector:
        residue = ligand_residue(topology, selector)
    else:
        skip = PROTEIN_RESIDUES | ION_RESIDUES | LIPID_RESIDUES | WATER_RESIDUES
        elements = sorted(a.GetSymbol() for a in template.GetAtoms())
        candidates = [r for r in topology.residues() if r.name.upper() not in skip
                      and sorted(a.element.symbol for a in heavy(r)) == elements]
        if not candidates:
            return None
        if len(candidates) > 1:
            raise ValueError("ambiguous experimental ligand, select RESNAME:CHAIN:RESID[:ICODE]")
        residue, = candidates

    atoms = heavy(residue)
    indices = {a.index: i for i, a in enumerate(atoms)}
    positions = xyz[list(indices)]
    graph = Chem.RWMol()
    conf = Chem.Conformer(len(atoms))
    for atom, pos in zip(atoms, positions, strict=True):
        index = graph.AddAtom(Chem.Atom(atom.element.symbol))
        conf.SetAtomPosition(index, tuple(pos * 10.0))
    graph.AddConformer(conf)
    for a, b in topology.bonds():
        if a.index in indices and b.index in indices:
            graph.AddBond(indices[a.index], indices[b.index], Chem.BondType.SINGLE)
    if not graph.GetNumBonds():
        rdDetermineBonds.DetermineConnectivity(graph)
    if graph.GetNumAtoms() != template.GetNumAtoms() or graph.GetNumBonds() != template.GetNumBonds():
        raise ValueError("experimental ligand and Boltz ligand have different connectivity")
    mol = AllChem.AssignBondOrdersFromTemplate(template, graph.GetMol())
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(False)
        atom.SetNumRadicalElectrons(0)
    Chem.SanitizeMol(mol)
    Chem.RemoveStereochemistry(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    mappings(mol, template)
    return residue, mol, positions


def write_pose(path, template, positions):
    """Write heavy atoms in the same frame as the protein-only PDB."""
    from rdkit import Chem

    mol = Chem.Mol(template)
    conf = mol.GetConformer()
    conf.Set3D(True)
    for i, position in enumerate(positions):
        conf.SetAtomPosition(i, tuple(position * 10.0))
    mol.SetProp("_Name", path.stem)
    path.write_text(Chem.MolToMolBlock(mol) + "$$$$\n")
