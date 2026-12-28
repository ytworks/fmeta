"""Input identity and fixed atom maps for generation in either direction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from scipy.spatial import cKDTree

from ..engine.pocket import PocketCV, build_pocket_cv
from . import boltz, inputs
from .alignment import AMINO_CODES, reference_fit
from .builder import prepare


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _spec(config):
    data = config.to_dict()
    fixed = ("task", "input", "system", "membrane", "funnel", "funnel_overrides", "equilibration", "metad")
    if data.get("ensemble") is not None:
        fixed += ("ensemble",)
    run_keys = ("timestep_fs", "trajectory_ps", "trajectory_solute_only", "seed", "friction", "precision")
    return {**{k: data[k] for k in fixed}, "run": {k: data["run"][k] for k in run_keys}}


def _sources(config):
    source = config.input
    msa = source.msa.values() if isinstance(source.msa, dict) else [source.msa]
    paths = [source.protein, source.complex, source.sequence, *msa, *config.system.ligand_xml]
    if config.membrane:
        paths.append(config.membrane.patch)
    return {str(p): _digest(p) for p in paths if p}


def structure_id(out, meta):
    """Cover the final system, force parameters, atom order, original reference and CVs."""
    files = ["system.xml", "topology.cif", "positions.npy"]
    if meta["task"] == "apo-to-holo":
        files.append("funnel.yaml")
    data = {k: v for k, v in meta.items() if k != "structure_id"}
    data["files"] = {name: _digest(out / name) for name in files}
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checked_meta(out, config, *, check_inputs=False):
    meta = json.loads((out / "meta.json").read_text())
    if meta.get("task", "binding") != config.task:
        raise ValueError("task differs from the prepared system, use a new work directory")
    if config.task != "binding":
        expected = _spec(config)
        # Older identities predate the new settings. Keep their original hash
        # valid only when the caller requests the equivalent defaults.
        for name, default in (("max_prediction_batches", 4), ("adapt_height", True)):
            if (expected.get("ensemble", {}).get(name) == default
                    and name not in meta["spec"].get("ensemble", {})):
                del expected["ensemble"][name]
        if (meta["spec"] != expected or meta["structure_id"] != structure_id(out, meta)
                or (check_inputs and meta["sources"] != _sources(config))):
            raise ValueError("inputs or prepared system changed, use a new work directory")
    return meta


def _site(prepared, residues, groups, ensemble=None):
    """Map the initial contacts into the *final* atom order, after membrane building."""
    selection = prepared.selection
    atoms = list(prepared.topology.atoms())
    protein = [atoms[i] for i in selection.heavy_atoms("protein") if atoms[i].residue.name.upper() in AMINO_CODES]
    xyz = prepared.positions
    info = {}
    if residues is None:
        ligand = selection.heavy_atoms("ligand")
        distance, nearest = cKDTree(xyz[ligand]).query(xyz[[a.index for a in protein]])
        # One closest heavy-atom pair per residue. Large side chains should not
        # receive many more restraints simply because they have more atoms.
        contacts = {}
        for atom, d, j in zip(protein, distance, nearest, strict=True):
            if d <= 0.45 and (atom.residue not in contacts or d < contacts[atom.residue][2]):
                contacts[atom.residue] = [atom.index, int(ligand[j]), float(d)]
        site = set(contacts)
        if ensemble:
            info["predicted_contacts"] = list(contacts.values())
    else:
        wanted = set(residues)
        site = {r for r in (a.residue for a in protein)
                if (r.chain.id.strip(), r.id.strip(), r.insertionCode.strip()) in wanted}
        if len(site) != len(wanted):
            raise ValueError("could not uniquely map Holo pocket residues to the prepared protein")
    if not site:
        raise ValueError("the initial ligand must contact the protein within 0.45 nm")
    info["pocket_atoms"] = [a.index for a in protein if a.residue in site]
    if residues is not None:
        ca = [a for a in protein if a.name == "CA"]
        if groups is None:
            allowed = [a.index for a in ca if a.residue in site]
        else:
            allowed = [a.index for a in ca]
            labels = {}
            for atom in ca:
                r = atom.residue
                label = f"{r.chain.id.strip()}:{r.id.strip()}{r.insertionCode.strip()}"
                if label in labels:
                    raise ValueError(f"ambiguous pocket residue {label}")
                labels[label] = atom.index
            if not isinstance(groups, list) or not all(isinstance(g, list) for g in groups):
                raise ValueError("input.pocket_groups requires four lists of chain:residue names")
            try:
                groups = [[labels[str(name)] for name in group] for group in groups]
            except KeyError as error:
                raise ValueError(f"unknown pocket Cα residue {error}") from error
        kind = ensemble.pocket_cv if ensemble else "widths"
        waters = [int(i) for i in selection.heavy_atoms("water")
                  if atoms[i].element.symbol == "O"] if kind == "contacts-water" else []
        cv = build_pocket_cv(kind, prepared.topology, xyz, prepared.box_vectors, allowed,
                             water_oxygens=waters, groups=groups)
        info["pocket"] = cv.to_dict()
    return info


def prepare_structure(config, workdir, platform, properties, device):
    source = config.input
    if config.task == "apo-to-holo":
        if source.complex or source.ligand or source.pocket_groups:
            raise ValueError("apo-to-holo takes an Apo reference, sequence, local MSA and ligand SMILES")
        protein, ligand, provenance = boltz.predict_complex(config, workdir, device)
        reference, residues = source.protein, None
    else:
        if source.protein or source.ligand or source.sequence or source.msa:
            raise ValueError("holo-to-apo takes a Holo complex and ligand selection")
        protein, residues, provenance = inputs.remove_ligand(source, workdir / "inputs",
                                                             keep_hetero=config.system.keep_hetero)
        # A free amino acid can contribute an extra Cα to the chain being aligned.
        amino_ligand = any(r["resname"].upper() in AMINO_CODES for r in provenance["removed_ligands"])
        reference = protein if amino_ligand or provenance.get("excluded_free_amino_acids") else source.complex
        ligand = None
        if config.ensemble and config.ensemble.keep_metals:
            topology, _ = inputs.read_structure(protein)
            provenance["structural_metals"] = inputs.structural_metals(topology)
    settings = config.system
    metals = provenance.get("structural_metals")
    if metals:
        # Preserve the user's explicit cofactor list and its saved config identity.
        keep = list(dict.fromkeys([*settings.keep_hetero, *metals]))
        settings = replace(settings, keep_hetero=keep)
    prepared = prepare(protein, ligand, settings, config.membrane, config.funnel,
                       config.funnel_overrides, platform=platform, scratch_dir=workdir / "inputs",
                       platform_properties=properties)
    indices, target = reference_fit(prepared.topology, reference)
    site = _site(prepared, residues, source.pocket_groups, config.ensemble)
    if "pocket" in site:
        kind = config.ensemble.pocket_cv if config.ensemble else "widths"
        if kind == "widths":
            PocketCV.from_dict(site["pocket"]).grid(config.metad)
        label = "two centroid distances" if kind == "widths" else kind
        prepared.report.add("pocket", "ok", f"{label} over {len(residues)} site residues")
    prepared.report.info.update(task=config.task, source=provenance, matched_ca=len(indices))
    info = dict(task=config.task, spec=_spec(config), sources=_sources(config),
                fit_atoms=indices, reference_xyz_nm=target, **site)
    if config.ensemble and ligand:
        from rdkit import Chem
        pose = Chem.MolFromMolFile(str(ligand))
        atoms = list(prepared.topology.atoms())
        elements = [atoms[i].element.symbol for i in prepared.selection.heavy_atoms("ligand")]
        if pose is None or [atom.GetSymbol() for atom in pose.GetAtoms()] != elements:
            raise ValueError("Boltz-2 pose and prepared ligand have different heavy atoms")
        info.update(ligand_molblock=Chem.MolToMolBlock(pose), boltz_protein_sha256=_digest(protein),
                    boltz_ligand_sha256=_digest(ligand))
    prepared.meta = info
    return prepared, info
