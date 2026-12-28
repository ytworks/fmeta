"""Distinguish explicit ligand links from OpenMM's automatic inter-residue bonds."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .protein import AMINO_ACIDS, GAP_NM
from .selection import ION_RESIDUES, LIPID_RESIDUES, PROTEIN_RESIDUES, WATER_RESIDUES


def _pdb_records(path, atoms):
    hetero, bonds = set(), set()
    by_name = {(a.residue.chain.id.strip(), a.residue.id.strip(), a.residue.insertionCode.strip(), a.name): a
               for a in atoms.values()}
    first = True
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            first = False
        elif first and line.startswith("HETATM"):
            hetero.add(line[6:11].strip())
        elif line.startswith("CONECT"):
            a = atoms.get(line[6:11].strip())
            for start in range(11, min(len(line), 31), 5):
                b = atoms.get(line[start:start+5].strip())
                if a is not None and b is not None:
                    bonds.add((a, b))
        elif line.startswith("LINK  ") and len(line) >= 57:
            a, b = (by_name.get((line[k+21].strip(), line[k+22:k+26].strip(), line[k+26].strip(),
                                 line[k+12:k+16].strip())) for k in (0, 30))
            if a is not None and b is not None:
                bonds.add((a, b))
    return hetero, bonds


def _cif_records(path, atoms):
    from openmm.app.pdbxfile import PdbxReader

    blocks = []
    with path.open() as handle:
        PdbxReader(handle).read(blocks)

    def rows(name):
        data = blocks[0].getObj(name)
        if data is not None:
            for row in data.getRowList():
                yield dict(zip(data.getAttributeList(), row, strict=True))

    entities = {row["id"]: row.get("type", "").lower() for row in rows("entity")}
    hetero, bonds, labels = set(), set(), {}
    fields = ("label_asym_id", "label_seq_id", "label_atom_id")
    for row in rows("atom_site"):
        atom = atoms.get(row["id"])
        if atom is None:
            continue
        entity = entities.get(row.get("label_entity_id"))
        if entity == "non-polymer" or (not entity and row.get("group_PDB") == "HETATM"):
            hetero.add(atom.id)
        labels.setdefault(tuple(row.get(key) for key in fields), []).append(atom)
    # OpenMM can index an atom by author chain but search for a struct_conn by label chain.
    for row in rows("struct_conn"):
        if not row.get("conn_type_id", "").startswith(("covale", "disulf", "modres")):
            continue
        pair = []
        for prefix in ("ptnr1_", "ptnr2_"):
            matches = labels.get(tuple(row.get(prefix + key) for key in fields), [])
            number = row.get(prefix + "auth_seq_id")
            if len(matches) > 1 and number:
                matches = [a for a in matches if a.residue.id == number]
            if len(matches) == 1:
                pair.append(matches[0])
        if len(pair) == 2:
            bonds.add(tuple(pair))
    return hetero, bonds


class LigandLinks:
    """Read the component graph without modifying the topology used by the receptor builder."""

    def __init__(self, topology, positions=None, path=None):
        hetero, explicit = set(), set()
        if path is not None:
            path = Path(path)
            records = _pdb_records if path.suffix.lower() in (".pdb", ".ent") else _cif_records
            hetero, explicit = records(path, {a.id: a for a in topology.atoms()})
        self.hetero_amino = {r for r in topology.residues() if r.name.upper() in AMINO_ACIDS
                             and all(a.id in hetero for a in r.atoms())}
        self.bonds = set(explicit)
        for a, b in topology.bonds():
            # OpenMM makes a peptide bond even across a gap with no TER. Only discard
            # the inferred C--N edge, never an explicit link or a disulfide.
            if a.residue.index > b.residue.index:
                a, b = b, a
            if (path is not None and positions is not None and a.name == "C" and b.name == "N"
                    and a.residue.chain == b.residue.chain and b.residue.index == a.residue.index + 1
                    and a.residue.name in PROTEIN_RESIDUES and b.residue.name in PROTEIN_RESIDUES
                    and np.linalg.norm(positions[a.index] - positions[b.index]) > GAP_NM):
                continue
            self.bonds.add((a, b))
        self.free_amino = self.hetero_amino.copy()
        for a, b in self.bonds:
            if a.residue != b.residue:
                self.free_amino.difference_update((a.residue, b.residue))

    def detached_neighbors(self, residues):
        """Other free hetero amino acids sharing a chain with an amino-acid ligand."""
        # TER can split a single author chain ID into several OpenMM Chain objects.
        chains = {r.chain.id.strip() for r in residues if r.name.upper() in AMINO_ACIDS}
        return [r for r in sorted(self.free_amino, key=lambda r: r.index)
                if r.chain.id.strip() in chains and r not in residues]

    def validate(self, residues, *, require_connected):
        """Forward evaluation can also establish connectivity from a complete chemical template."""
        links = {r: set() for r in residues}
        if len(links) != len(residues):
            raise ValueError("duplicate ligand residue")
        for a, b in self.bonds:
            first, second = a.residue, b.residue
            if (first in links) != (second in links):
                raise ValueError("cannot select a covalently linked ligand")
            if first in links and first != second:
                links[first].add(second)
                links[second].add(first)
        if require_connected:
            pending, seen = [residues[0]], set()
            while pending:
                residue = pending.pop()
                seen.add(residue)
                pending.extend(links[residue] - seen)
            if len(seen) != len(residues):
                raise ValueError("ligand residues must be connected by recorded bonds")
        for residue in residues:
            name = residue.name.upper()
            if name in WATER_RESIDUES | ION_RESIDUES | LIPID_RESIDUES | {"DUM", "ACE", "NME", "NMA", "NHE", "NH2"}:
                raise ValueError("select a noncovalent ligand residue")
            if (name in PROTEIN_RESIDUES and residue not in self.hetero_amino
                    and any(r not in links and r not in self.free_amino and r.name.upper() in PROTEIN_RESIDUES
                            for r in residue.chain.residues())):
                raise ValueError("cannot remove a polymer fragment, select a free amino acid or a complete peptide")
