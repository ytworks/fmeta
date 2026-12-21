"""Target-independent metrics for clustering and unbiased stability checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

from ..system.alignment import ca_chains, superposition
from ..system.imaging import _wrap


def image_links(prepared):
    """Choose a tree of short inter-chain contacts once, in the prepared assembly."""
    protein = set(prepared.selection.protein)
    chains = []
    for chain in prepared.topology.chains():
        indices = [a.index for a in chain.atoms() if a.index in protein]
        if indices:
            chains.append(np.asarray(indices))
    if len(chains) < 2:
        return ()
    chains.sort(key=len)
    placed = chains.pop()
    links = []
    while chains:
        tree = cKDTree(prepared.positions[placed])
        choices = []
        for i, group in enumerate(chains):
            distances, nearest = tree.query(prepared.positions[group])
            j = np.argmin(distances)
            choices.append((distances[j], i, placed[nearest[j]], group[j]))
        _, i, parent, child = min(choices)
        members = chains.pop(i)
        links.append((parent, child, members))
        placed = np.concatenate((placed, members))
    return tuple(links)


def assemble_chains(xyz, box, links):
    """OpenMM preserves each chain, but disconnected chains can cross box faces separately."""
    if not links:
        return xyz
    whole = xyz.copy()
    for parent, child, members in links:
        delta = (whole[child] - whole[parent])[None, :]
        whole[members] += (_wrap(delta, box) - delta)[0]
    return whole


@dataclass
class Features:
    fit: np.ndarray
    reference: np.ndarray
    pocket: np.ndarray
    side: np.ndarray
    group: np.ndarray
    counts: np.ndarray
    ligand: np.ndarray
    contacts: np.ndarray
    links: tuple

    @classmethod
    def build(cls, prepared, site):
        meta = prepared.meta
        atoms = list(prepared.topology.atoms())
        ca = [i for _, indices in ca_chains(prepared.topology).values() for i in indices]
        side, group = [], []
        for j, i in enumerate(site):
            residue = atoms[ca[i]].residue
            indices = [a.index for a in residue.atoms() if a.element and a.element.symbol != "H"
                       and a.name not in ("CA", "N", "C", "O", "OXT")] or [ca[i]]
            side.extend(indices)
            group.extend([j] * len(indices))
        return cls(np.array(meta["fit_atoms"]), np.array(meta["reference_xyz_nm"]), np.array(ca)[site],
                   np.array(side), np.array(group), np.bincount(group)[:, None],
                   np.array(prepared.selection.heavy_atoms("ligand"), dtype=int),
                   np.array([p[:2] for p in meta.get("predicted_contacts", [])], dtype=int).reshape(-1, 2),
                   image_links(prepared))

    def contacts_kept(self, xyz, box):
        """Fraction of originally contacting residues retaining their closest pair within 0.5 nm."""
        if not len(self.contacts):
            return None
        i, j = self.contacts.T
        delta = _wrap(xyz[i] - xyz[j], box)
        return float(np.mean(np.sum(delta**2, axis=1) <= 0.5**2))

    def vector(self, xyz, box):
        # A common fitted frame makes the descriptor comparable across Boltz starts.
        xyz = assemble_chains(xyz, box, self.links)
        rot, trans, _ = superposition(xyz[self.fit], self.reference)
        ca = xyz[self.fit] @ rot.T + trans - self.reference
        pocket = xyz[self.pocket]
        side = np.zeros_like(pocket)
        np.add.at(side, self.group, xyz[self.side])
        side = (side / self.counts - pocket) @ rot.T
        # Equal contributions of global shape, internal distances and side chain displacements.
        pairs = pdist(pocket)
        parts = [ca.ravel() / np.sqrt(len(ca)), side.ravel() / np.sqrt(len(pocket))]
        if len(pairs):
            parts.append(pairs / np.sqrt(len(pairs)))
        return np.concatenate(parts) / np.sqrt(len(parts))

    def drift(self, xyz, box, initial, initial_box):
        xyz = assemble_chains(xyz, box, self.links)
        initial = assemble_chains(initial, initial_box, self.links)
        rotation, shift, global_nm = superposition(xyz[self.fit], initial[self.fit])

        def displacement(indices):
            return xyz[indices] @ rotation.T + shift - initial[indices]

        def rms(delta):
            return float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))

        result = dict(global_nm=global_nm, pocket_nm=rms(displacement(self.pocket)))
        if self.ligand.size:
            # Image each ligand in its own unrotated NPT cell before the protein fit.
            def local_ligand(coords, lattice):
                ligand = coords[self.ligand]
                offset = (ligand.mean(axis=0) - coords[self.pocket].mean(axis=0))[None, :]
                return ligand + _wrap(offset, lattice) - offset

            delta = local_ligand(xyz, box) @ rotation.T + shift - local_ligand(initial, initial_box)
            result.update(pose_nm=rms(delta), contacts=self.contacts_kept(xyz, box))
        return result


def common_site(systems):
    """The union of initial sites, in sequence order, never assuming shared atom numbers."""
    selected = set()
    signature = None
    for p in systems:
        chains = ca_chains(p.topology)
        positions = [i for _, indices in chains.values() for i in indices]
        site = np.flatnonzero(np.isin(positions, p.meta["pocket_atoms"]))
        if not site.size:
            raise ValueError("no pocket Cα atoms")
        selected.update(site.tolist())
        new = ([(key, seq) for key, (seq, _) in chains.items()],
               [positions.index(i) for i in p.meta["fit_atoms"]], p.meta["reference_xyz_nm"])
        if signature is not None and new != signature:
            raise ValueError("starting models have incompatible Cα correspondences")
        signature = new
    return sorted(selected)


def stable_selection(x, weights, candidates, passed, k=5):
    """Cover all populated regions using stable candidates first, then flagged supplements."""
    ids = np.asarray(candidates)
    if not k <= len(ids) or len(ids) != len(passed):
        raise ValueError("insufficient validation candidates")
    distances = cdist(x, x[ids])
    passed = np.asarray(passed, dtype=bool)
    chosen = []
    nearest = np.full(len(x), np.inf)
    for _ in range(k):
        available = np.ones(len(ids), dtype=bool)
        available[chosen] = False
        if (available & passed).any():
            available &= passed
        losses = np.einsum("i,ij->j", weights, np.minimum(nearest[:, None], distances))
        j = int(np.argmin(np.where(available, losses, np.inf)))
        chosen.append(j)
        nearest = np.minimum(nearest, distances[:, j])
    # Swap medoids while respecting the maximum number of validated representatives.
    for _ in range(10):
        before = chosen.copy()
        for index, old in enumerate(chosen):
            others = [j for j in chosen if j != old]
            cost = np.einsum("i,ij->j", weights,
                             np.minimum(distances[:, others].min(axis=1)[:, None], distances))
            cost[others] = np.inf
            cost[passed != passed[old]] = np.inf
            if cost.min() < cost[old]:
                chosen[index] = int(cost.argmin())
        if before == chosen:
            break
    labels = distances[:, chosen].argmin(axis=1)
    labels[ids[chosen]] = np.arange(k)
    mass = np.bincount(labels, weights, minlength=k)
    return ids[chosen][np.lexsort((-mass, ~passed[chosen]))]
