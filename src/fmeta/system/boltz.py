"""Offline Boltz-2 prediction and rigid placement of the entire complex in the Apo frame."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import string
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
import yaml

from .alignment import AMINO_CODES, ca_chains, check_fit_points, matched_ca, superposition
from .inputs import _write_ligand_from_smiles, read_structure, structural_metals
from .selection import LIPID_RESIDUES, PROTEIN_RESIDUES, WATER_RESIDUES

BOLTZ = "/opt/boltz/bin/boltz"
VERSION = "2.2.1"
SAMPLES = 5


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=12)
def _asset_digest(path, device, inode, size, mtime_ns, ctime_ns):
    """Hash each large, read-only model asset once across starts in this process."""
    return _sha256(path)


def _records(path):
    """FASTA/A3M records, retaining case and gaps in alignments."""
    name, seq = None, []
    with Path(path).open() as lines:
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                if not line[1:].strip():
                    raise ValueError(f"empty FASTA header in {path}")
                name, seq = line[1:].split()[0], []
            elif name is None:
                raise ValueError(f"expected a FASTA header in {path}")
            else:
                seq.append(line)
    if name is not None:
        yield name, "".join(seq)


def _sequences(fasta, reference):
    sequences = {}
    for name, seq in _records(fasta):
        if name in sequences or not seq or set(seq.upper()) - set(AMINO_CODES.values()):
            raise ValueError(f"expected unique FASTA chain IDs and standard amino acids, check {name!r}")
        sequences[name] = seq.upper()
    # A lone FASTA header often contains a database accession instead of the chain ID.
    chains = ca_chains(reference)
    if len(chains) == len(sequences) == 1:
        sequences = {next(iter(chains)) or "A": next(iter(sequences.values()))}
    return sequences


def _rows(path):
    if path.suffix == ".a3m":
        for _, seq in _records(path):
            yield seq
    else:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if not row.get("key") or not row.get("sequence"):
                    raise ValueError(f"{path} needs sequence and key columns for a paired MSA")
                yield row["sequence"]


def _local_msas(msa, sequences):
    if not isinstance(msa, dict) and len(sequences) == 1:
        msa = {next(iter(sequences)): msa}
    if not isinstance(msa, dict) or set(msa) != set(sequences):
        raise ValueError(f"provide one local MSA per protein chain {sorted(sequences)}")
    paths, digests, by_sequence = {}, {}, {}
    for chain, seq in sequences.items():
        path = Path(msa[chain] or "").resolve()
        extensions = (".csv",) if len(sequences) > 1 else (".a3m", ".csv")
        if not path.is_file() or path.suffix not in extensions:
            raise ValueError(f"chain {chain!r} needs a local MSA file ({' or '.join(extensions)}): {path}")
        rows = _rows(path)
        if next(rows, None) != seq:
            raise ValueError(f"the first MSA row of {path} must match the FASTA sequence for chain {chain!r}")
        aligned = False
        for i, row in enumerate(rows, 2):
            columns = re.sub("[a-z]", "", row)
            if not re.fullmatch("[A-Z-]+", columns) or len(columns) != len(seq):
                raise ValueError(f"invalid MSA sequence {i} in {path}")
            if columns.strip("-"):
                aligned = True
        if not aligned:
            raise ValueError(f"{path} needs at least one aligned sequence beyond the query")
        digests[chain] = _sha256(path)
        first = by_sequence.setdefault(seq, chain)
        if digests[first] != digests[chain]:
            raise ValueError(f"identical sequences ({first}, {chain}) must use the same MSA")
        paths[chain] = paths[first] if first != chain else str(path)
    return paths, digests


def _model_cache():
    # Even without affinity output, 2.2.1 otherwise downloads both checkpoints and mols.tar.
    cache = Path(os.environ.get("BOLTZ_CACHE", "/opt/boltz-cache")).resolve()
    files = ("mols.tar", "boltz2_conf.ckpt", "boltz2_aff.ckpt")
    missing = [name for name in files if not (cache / name).is_file() or not (cache / name).stat().st_size]
    if not (cache / "mols").is_dir() or not any((cache / "mols").iterdir()):
        missing.append("mols/")
    if missing:
        raise ValueError(f"offline Boltz-2 cache {cache} is missing {', '.join(missing)}. "
                         "Run scripts/in_docker.sh --prepare-boltz DIR, then use --boltz DIR.")
    digests = {}
    for name in files:
        path = cache / name
        stat = path.stat()
        digests[name] = _asset_digest(path, stat.st_dev, stat.st_ino, stat.st_size,
                                      stat.st_mtime_ns, stat.st_ctime_ns)
    return cache, digests


def _run_boltz(directory, request, cache, seed, device):
    query = directory / "complex.yaml"
    query.write_text(yaml.safe_dump(request, sort_keys=False))
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    if device is not None:
        # Respect an enclosing device mask, including UUID-based assignments.
        mask = env.get("CUDA_VISIBLE_DEVICES")
        if mask is not None and device >= len(mask.split(",")):
            raise ValueError(f"Boltz device {device} is outside CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = str(device) if mask is None else mask.split(",")[device]
    # Keep this single target in-process. Its feature tensors can exceed Docker's
    # shared memory limit when a separate PyTorch DataLoader worker transfers them.
    command = [BOLTZ, "predict", str(query), "--model", "boltz2", "--cache", str(cache),
               "--out_dir", str(directory), "--output_format", "mmcif", "--diffusion_samples", str(SAMPLES),
               "--seed", str(seed), "--devices", "1", "--accelerator", "gpu", "--num_workers", "0"]
    try:
        subprocess.run(command, check=True, env=env)
    except FileNotFoundError as error:
        raise RuntimeError(f"missing {BOLTZ}. Use scripts/in_docker.sh --boltz DIR with the model cache.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Boltz-2 prediction failed with exit status {error.returncode}") from error


def _models(directory):
    root = directory / "boltz_results_complex" / "predictions" / "complex"
    models = []
    for index in range(SAMPLES):
        name = f"complex_model_{index}"
        path = root / f"{name}.cif"
        report = root / f"confidence_{name}.json"
        if not path.is_file() or not report.is_file():
            raise ValueError(f"incomplete Boltz-2 prediction for {name}")
        score = json.loads(report.read_text()).get("confidence_score")
        if not isinstance(score, (int, float)) or not np.isfinite(score):
            raise ValueError(f"invalid Boltz-2 confidence_score for {name}")
        models.append(dict(model=index, confidence_score=score, path=str(path.relative_to(directory)),
                           sha256=_sha256(path)))
    return models


def _cached_predictions(workdir, request, settings, cache, device):
    """Publish only complete predictions. Never let Boltz reuse intermediate files from another run."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    root = Path(workdir).resolve() / "boltz"
    root.mkdir(parents=True, exist_ok=True)
    directory = root / digest
    if directory.exists():
        models = _models(directory)
        if json.loads((directory / "manifest.json").read_text()) != dict(settings=settings, models=models):
            raise ValueError(f"Boltz-2 cache does not match its manifest in {directory}")
    else:
        with tempfile.TemporaryDirectory(dir=root) as temp:
            stage = Path(temp)
            _run_boltz(stage, request, cache, settings["seed"], device)
            models = _models(stage)
            (stage / "manifest.json").write_text(json.dumps(dict(settings=settings, models=models), indent=2))
            stage.rename(directory)
    # Keep the manifest in Boltz file order for compatibility. Ties retain that order.
    ranked = sorted(models, key=lambda item: -item["confidence_score"])
    return directory, [dict(**model, cache_key=digest, settings=settings) for model in ranked]


def _predict(workdir, request, settings, cache, device, index):
    if not 0 <= index < SAMPLES:
        raise ValueError(f"model_index must be between 0 and {SAMPLES - 1}")
    directory, models = _cached_predictions(workdir, request, settings, cache, device)
    return directory / models[index]["path"], models[index]


def _add_hetero(model, reference, xyz, keep_hetero):
    """Add only named structural components, already in the Apo frame, after the fit."""
    wanted = {name.strip().upper() for name in keep_hetero}
    wanted -= PROTEIN_RESIDUES | WATER_RESIDUES | LIPID_RESIDUES | {"DUM"}
    kept = [r for r in reference.residues() if r.name.upper() in wanted]
    if not kept:
        return []
    extra = app.Modeller(reference, xyz * unit.nanometer)
    extra.delete([r for r in reference.residues() if r not in kept])
    # Blank chain IDs cannot be written as unquoted mmCIF fields. A coincident
    # chain/residue ID can merge an ion with the end of the predicted protein.
    used = {chain.id for chain in model.topology.chains()}
    for i, chain in enumerate(extra.topology.chains()):
        if not chain.id.strip() or chain.id in used:
            chain.id = f"HET{i}"
            while chain.id in used:
                chain.id += "_"
        used.add(chain.id)
    model.add(extra.topology, extra.positions)
    return [dict(chain=r.chain.id.strip(), resname=r.name, resid=r.id, icode=r.insertionCode.strip()) for r in kept]


def _validated_inputs(config):
    source = config.input
    if not (source.protein and source.sequence and source.msa and source.ligand_smiles):
        raise ValueError("Apo input requires protein, sequence, local msa and ligand_smiles")
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(source.ligand_smiles)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        raise ValueError("ligand_smiles must specify a single molecule")
    reference, xyz = read_structure(source.protein)
    sequences = _sequences(source.sequence, reference)
    matches = matched_ca(sequences, reference)
    check_fit_points(xyz[[atom for _, _, atom in matches]])
    return molecule, reference, xyz, sequences, matches


def _request(config, sequences):
    source = config.input
    paths, msas = _local_msas(source.msa, sequences)
    cache, assets = _model_cache()
    ligand_id = next((c for c in "L" + string.ascii_uppercase if c not in sequences), "LIG")
    entities = [dict(protein=dict(id=chain, sequence=seq, msa=paths[chain])) for chain, seq in sequences.items()]
    entities.append(dict(ligand=dict(id=ligand_id, smiles=source.ligand_smiles)))
    settings = dict(version=VERSION, seed=config.run.seed, diffusion_samples=SAMPLES, msa_sha256=msas,
                    model_sha256=assets, sequences=sequences, chain_order=list(sequences),
                    ligand_chain=ligand_id, smiles=source.ligand_smiles)
    return dict(version=1, sequences=entities), settings, cache


def ranked_models(config, workdir, device=None) -> list[dict]:
    """Populate the root cache once before preparing individual starts in confidence order."""
    _, _, _, sequences, _ = _validated_inputs(config)
    _, models = _cached_predictions(workdir, *_request(config, sequences), device)
    return models


def predict_complex(config, workdir, device=None) -> tuple[str, str, dict]:
    """Place one ranked complex in the reference frame, writing only this start's inputs."""
    source = config.input
    molecule, reference, xyz, sequences, matches = _validated_inputs(config)
    from rdkit import Chem

    target = xyz[[atom for _, _, atom in matches]]
    request, settings, cache = _request(config, sequences)
    ligand_id = settings["ligand_chain"]
    index = config.ensemble.model_index if config.ensemble else 0
    root = Path(workdir)
    if config.ensemble and root.parent.name == "starts" and root.name == f"model_{index:02d}":
        root = root.parent.parent
    path, info = _predict(root, request, settings, cache, device, index)
    topology, positions = read_structure(path)
    mobile = ca_chains(topology)
    if {key: seq for key, (seq, _) in mobile.items()} != sequences:
        raise ValueError("Boltz-2 output chains or sequences do not match the FASTA")
    ligands = [r for r in topology.residues() if r.chain.id == ligand_id]
    if len(ligands) != 1 or not np.isfinite(positions).all():
        raise ValueError("expected a finite Boltz-2 complex with a single ligand")
    indices = [mobile[chain][1][i] for chain, i, _ in matches]
    check_fit_points(positions[indices])
    rotation, translation, rmsd = superposition(positions[indices], target)
    aligned = positions @ rotation.T + translation
    out = Path(workdir) / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    protein, ligand = out / "protein.cif", out / "ligand.sdf"
    atoms = list(ligands[0].atoms())
    with tempfile.TemporaryDirectory(dir=out) as stage:
        posed = Path(stage) / "ligand.sdf"
        _write_ligand_from_smiles(posed, config.system.ligand_resname, [a.element.symbol for a in atoms],
                                  aligned[[a.index for a in atoms]], source.ligand_smiles)
        # The template assigns bond orders. Verify any stereochemistry specified
        # by the user against the actual 3D geometry sent to the force field.
        pose = Chem.MolFromMolFile(str(posed), removeHs=False)
        if pose is None:
            raise ValueError("could not read the Boltz-2 ligand pose")
        # SDF's unspecified double-bond marker would otherwise block 3D assignment.
        Chem.RemoveStereochemistry(pose)
        Chem.AssignStereochemistryFrom3D(pose, replaceExistingTags=True)
        if not pose.HasSubstructMatch(molecule, useChirality=True):
            raise ValueError("Boltz-2 ligand stereochemistry does not match ligand_smiles")
        posed.write_text(Chem.MolToMolBlock(pose) + "$$$$\n")
        posed.replace(ligand)
    model = app.Modeller(topology, aligned * unit.nanometer)
    model.delete(ligands)
    metals = structural_metals(reference) if config.ensemble and config.ensemble.keep_metals else []
    kept = _add_hetero(model, reference, xyz, [*config.system.keep_hetero, *metals])
    with protein.open("w") as handle:
        app.PDBxFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    metadata = dict(boltz=info, reference_sha256=_sha256(Path(source.protein)), matched_ca=len(indices),
                    rotation=rotation.tolist(), translation_nm=translation.tolist(), rmsd_nm=rmsd, kept_hetero=kept)
    if metals:
        metadata["structural_metals"] = metals
    return str(protein), str(ligand), metadata
