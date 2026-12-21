"""Fixed protein correspondences and rigid alignment in the input reference frame."""

from __future__ import annotations

import numpy as np

from .inputs import read_structure
from .protein import VARIANT_NAMES

AMINO_CODES = dict(zip(
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split(),
    "ACDEFGHIKLMNPQRSTVWY", strict=True))
AMINO_CODES.update({name: AMINO_CODES[base] for name, (base, _) in VARIANT_NAMES.items()})
AMINO_CODES.update(MSE="M", SEP="S", TPO="T", PTR="Y", HSE="H")


def superposition(mobile, target) -> tuple:
    """Kabsch transform and RMSD. Apply to all coordinates as xyz @ rotation.T + translation."""
    mobile, target = np.asarray(mobile, dtype=float), np.asarray(target, dtype=float)
    centre_mobile, centre_target = mobile.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - centre_mobile).T @ (target - centre_target))
    proper = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0             # a rotation, never a mirror image
    rotation = vt.T @ np.diag([1.0, 1.0, proper]) @ u.T
    translation = centre_target - rotation @ centre_mobile
    deviation = mobile @ rotation.T + translation - target
    return rotation, translation, float(np.sqrt((deviation ** 2).sum(axis=1).mean()))


def ca_chains(topology) -> dict[str, tuple[str, list[int]]]:
    """Sequence and CA indices per chain, including fragments split and capped at gaps."""
    chains = {}
    for atom in topology.atoms():
        code = AMINO_CODES.get(atom.residue.name.upper())
        if atom.name == "CA" and code:
            chains.setdefault(atom.residue.chain.id.strip(), []).append((code, atom.index))
    return {chain: ("".join(code for code, _ in pairs), [index for _, index in pairs])
            for chain, pairs in chains.items()}


def _match(full: str, observed: str, chain: str) -> list[int]:
    """Place the observed (possibly incomplete) chain on its full sequence."""
    indices = []
    start = 0
    for residue in observed:
        index = full.find(residue, start)
        if index == -1:
            raise ValueError(f"chain {chain!r} of the reference does not match the supplied protein sequence")
        indices.append(index)
        start = index + 1
    return indices


def matched_ca(sequences: dict[str, str], reference) -> list[tuple[str, int, int]]:
    """Match by chain ID and sequence, independent of author residue numbering.

    Return (chain, sequence position, reference atom index) triples. The input FASTA
    describes the same protein, so missing stretches in the reference are allowed.
    At repeats bordering a gap, retain only positions with the same mapping in the
    earliest and latest admissible alignments. No arbitrary register is chosen.
    """
    observed = ca_chains(reference)
    if len(sequences) == len(observed) == 1:
        observed = {next(iter(sequences)): next(iter(observed.values()))}
    if not sequences or set(sequences) != set(observed):
        raise ValueError(f"protein chains {sorted(sequences)} must match reference chains {sorted(observed)}")
    matches = []
    for chain, full in sequences.items():
        seq, indices = observed[chain]
        first = _match(full, seq, chain)
        last = _match(full[::-1], seq[::-1], chain)
        pairs = [(chain, i, k) for i, j, k in zip(first, reversed(last), indices, strict=True)
                 if i == len(full) - j - 1]
        if not pairs:
            raise ValueError(f"no unambiguous CA matches for chain {chain!r}")
        matches.extend(pairs)
    if len(matches) < 3:
        raise ValueError("alignment requires at least three unambiguous CA matches")
    return matches


def check_fit_points(points) -> None:
    xyz = np.asarray(points)
    if not np.isfinite(xyz).all() or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
        raise ValueError("alignment requires three non-collinear CA atoms with finite coordinates")


def reference_fit(topology, reference_path) -> tuple[list[int], list[list[float]]]:
    """Prepared CA indices and corresponding reference coordinates (nm) for every saved frame."""
    reference, positions = read_structure(reference_path)
    mobile = ca_chains(topology)
    matches = matched_ca({chain: seq for chain, (seq, _) in mobile.items()}, reference)
    target = positions[[atom for _, _, atom in matches]]
    check_fit_points(target)
    return [mobile[chain][1][i] for chain, i, _ in matches], target.tolist()
