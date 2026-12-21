"""Input identity and fixed atom maps for generation in either direction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scipy.spatial import cKDTree

from ..engine.pocket import PocketCV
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
        if (meta["spec"] != _spec(config) or meta["structure_id"] != structure_id(out, meta)
                or (check_inputs and meta["sources"] != _sources(config))):
            raise ValueError("inputs or prepared system changed, use a new work directory")
    return meta


def _site(prepared, residues, groups):
    """Map the initial contacts into the *final* atom order, after membrane building."""
    selection = prepared.selection
    atoms = list(prepared.topology.atoms())
    protein = [atoms[i] for i in selection.heavy_atoms("protein") if atoms[i].residue.name.upper() in AMINO_CODES]
    xyz = prepared.positions
    if residues is None:
        tree = cKDTree(xyz[selection.heavy_atoms("ligand")])
        distance = tree.query(xyz[[a.index for a in protein]])[0]
        site = {a.residue for a, d in zip(protein, distance, strict=True) if d <= 0.45}
    else:
        wanted = set(residues)
        site = {r for r in (a.residue for a in protein)
                if (r.chain.id.strip(), r.id.strip(), r.insertionCode.strip()) in wanted}
        if len(site) != len(wanted):
            raise ValueError("could not uniquely map Holo pocket residues to the prepared protein")
    if not site:
        raise ValueError("the initial ligand must contact the protein within 0.45 nm")
    info = dict(pocket_atoms=[a.index for a in protein if a.residue in site])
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
        info["pocket"] = PocketCV.from_positions(xyz, allowed, groups).to_dict()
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
        protein, residues, provenance = inputs.remove_ligand(source, workdir / "inputs")
        reference, ligand = source.complex, None
    prepared = prepare(protein, ligand, config.system, config.membrane, config.funnel,
                       config.funnel_overrides, platform=platform, scratch_dir=workdir / "inputs",
                       platform_properties=properties)
    indices, target = reference_fit(prepared.topology, reference)
    site = _site(prepared, residues, source.pocket_groups)
    if "pocket" in site:
        PocketCV.from_dict(site["pocket"]).grid(config.metad)
        prepared.report.add("pocket", "ok", f"two centroid distances over {len(residues)} site residues")
    prepared.report.info.update(task=config.task, source=provenance, matched_ca=len(indices))
    return prepared, dict(task=config.task, spec=_spec(config), sources=_sources(config),
                          fit_atoms=indices, reference_xyz_nm=target, **site)
