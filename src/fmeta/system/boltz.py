"""Offline Boltz-2 prediction and rigid placement of the entire complex in the Apo frame."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import string
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
import yaml
from scipy.spatial import cKDTree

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


def _cached_predictions(workdir, request, settings, cache, device, *, cached_only=False):
    """Publish only complete predictions. Never let Boltz reuse intermediate files from another run."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    root = Path(workdir).resolve() / "boltz"
    root.mkdir(parents=True, exist_ok=True)
    directory = root / digest
    if directory.exists():
        models = _models(directory)
        if json.loads((directory / "manifest.json").read_text()) != dict(settings=settings, models=models):
            raise ValueError(f"Boltz-2 cache does not match its manifest in {directory}")
    elif cached_only:
        raise ValueError(f"missing selected Boltz-2 batch in {directory}")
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


def _components(topology, residues):
    """Each covalently connected cofactor moves as one rigid body."""
    links = {r: set() for r in residues}
    for a, b in topology.bonds():
        if a.residue in links and b.residue in links:
            links[a.residue].add(b.residue)
            links[b.residue].add(a.residue)
    for root in residues:
        if root in links:
            pending, group = [root], []
            while pending:
                residue = pending.pop()
                if residue in links:
                    group.append(residue)
                    pending.extend(links.pop(residue))
            yield group


def _donors(residue, matched, xyz, centre):
    """Identify the same direct donors, allowing carboxylate oxygen names to swap."""
    equivalent = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}.get(residue.name.upper(), ())
    distances = {}
    for atom in residue.atoms():
        if not atom.element or atom.element.symbol not in {"O", "N", "S"}:
            continue
        before = float(np.linalg.norm(xyz[atom.index] - centre))
        if before <= 0.32:
            names = equivalent if atom.name in equivalent else (atom.name,)
            key = (names, atom.element)
            distances[key] = min(before, distances.get(key, before))
    for (names, element), distance in distances.items():
        yield distance, [matched[n].index for n in names if n in matched and matched[n].element == element]


def _transfer_component(group, xyz, residues, target, obstacles):
    """Use the local backbone fit and check the original first coordination shell."""
    atoms = [a for r in group for a in r.atoms()]
    heavy = [a.index for a in atoms if a.element and a.element.symbol != "H"]
    label = ", ".join(f"{r.name}:{r.chain.id}:{r.id}" for r in group)
    if not heavy:
        raise ValueError(f"{label} has no heavy atoms for local placement")
    ion = len(atoms) == 1 and atoms[0].element.symbol in {"Ca", "Mg", "Mn", "Zn", "Na", "K"}
    nearby = cKDTree(xyz[heavy])
    anchors, partners = [], {}
    for original, predicted in residues.items():
        matched = {a.name: a for a in predicted.atoms()} if predicted is not None else {}
        backbone = [a for a in original.atoms() if a.name in ("N", "CA", "C", "O") and a.name in matched]
        if backbone:
            distances = nearby.query(xyz[[a.index for a in backbone]])[0]
            anchors.extend((a.index, matched[a.name].index) for a, d in zip(backbone, distances) if d <= 0.6)
        if ion:
            donors = list(_donors(original, matched, xyz, xyz[heavy[0]]))
            if donors:
                partners[original] = donors
    if len(anchors) < 3:
        raise ValueError(f"{label} has insufficient local support for placement")
    before_fit, after_fit = np.asarray(anchors).T
    check_fit_points(xyz[before_fit])
    check_fit_points(target[after_fit])
    rot, shift, rmsd = superposition(xyz[before_fit], target[after_fit])
    indices = [a.index for a in atoms]
    moved = xyz[indices] @ rot.T + shift
    points = xyz[heavy] @ rot.T + shift
    closest = float(cKDTree(obstacles).query(points)[0].min())
    if closest < (0.17 if ion else 0.20):
        raise ValueError(f"{label} clash after transfer ({closest:.3f} nm)")
    changes = []
    for residue, contacts in partners.items():
        for before, donors in contacts:
            if not donors:
                raise ValueError(f"{label} lost coordinating atoms in {residue}")
            after = float(np.linalg.norm(target[donors] - points[0], axis=1).min())
            changes.append(abs(after - before))
    if changes and max(changes) > 0.06:
        raise ValueError(f"{label} coordination changed by {max(changes):.3f} nm after transfer")
    report = dict(local_fit_atoms=len(anchors), local_rmsd_nm=rmsd, closest_nm=closest,
                  coordinating_residues=len(partners), max_coordination_change_nm=float(max(changes, default=0)))
    if ion and not partners:
        report["coordination_warning"] = "No direct protein donors within 0.32 nm. Coordination not verified."
    return indices, moved, points, report


def _add_hetero(model, reference, xyz, keep_hetero):
    """Place each retained component before removing the predicted ligand from the model."""
    wanted = {name.strip().upper() for name in keep_hetero}
    wanted -= PROTEIN_RESIDUES | WATER_RESIDUES | LIPID_RESIDUES | {"DUM"}
    kept = [r for r in reference.residues() if r.name.upper() in wanted]
    if not kept:
        return []
    mobile = ca_chains(model.topology)
    matches = matched_ca({chain: seq for chain, (seq, _) in mobile.items()}, reference)
    source_atoms, atoms = list(reference.atoms()), list(model.topology.atoms())
    # A direct donor in a gap or ambiguous alignment cannot be treated as an outer-sphere ion.
    residues = {r: None for r in reference.residues() if r.name.upper() in AMINO_CODES}
    residues.update({source_atoms[j].residue: atoms[mobile[chain][1][i]].residue for chain, i, j in matches})
    target = np.asarray(model.positions.value_in_unit(unit.nanometer))
    obstacles = target[[a.index for a in atoms if a.element and a.element.symbol != "H"]]
    positions, reports = xyz.copy(), {}
    for group in _components(reference, kept):
        indices, moved, points, report = _transfer_component(group, xyz, residues, target, obstacles)
        positions[indices] = moved
        obstacles = np.vstack([obstacles, points])
        reports.update(dict.fromkeys(group, report))
    extra = app.Modeller(reference, positions * unit.nanometer)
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
    return [dict(chain=r.chain.id.strip(), resname=r.name, resid=r.id, icode=r.insertionCode.strip(), **reports[r])
            for r in kept]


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


def _ligand_chain(sequences):
    return next((c for c in "L" + string.ascii_uppercase if c not in sequences), "LIG")


def _request(config, sequences):
    source = config.input
    paths, msas = _local_msas(source.msa, sequences)
    cache, assets = _model_cache()
    ligand_id = _ligand_chain(sequences)
    entities = [dict(protein=dict(id=chain, sequence=seq, msa=paths[chain])) for chain, seq in sequences.items()]
    entities.append(dict(ligand=dict(id=ligand_id, smiles=source.ligand_smiles)))
    settings = dict(version=VERSION, seed=config.run.seed, diffusion_samples=SAMPLES, msa_sha256=msas,
                    model_sha256=assets, sequences=sequences, chain_order=list(sequences),
                    ligand_chain=ligand_id, smiles=source.ligand_smiles)
    return dict(version=1, sequences=entities), settings, cache


def _composition(config):
    return dict(keep_metals=config.ensemble.keep_metals,
                keep_hetero=sorted({name.strip().upper() for name in config.system.keep_hetero}))


def _identity(config, initial, needed, paired=None):
    identity = dict(version=3, request=initial, reference_sha256=_sha256(Path(config.input.protein)),
                    needed=needed, **_composition(config))
    if paired is not None:
        identity["paired"] = _composition(paired)
    return identity


def _primary(identity):
    return {k: v for k, v in identity.items() if k != "paired"}


def _publish(path, plan):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _screen(config, paired, inputs, path, model, out):
    if paired is None:
        return _place(config, inputs, path, model, out)
    for arm, name in ((config, "primary"), (paired, "metal control")):
        try:
            placed = _place(arm, inputs, path, model, out)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
    return placed


def _frozen_selection(root, prior, identity, request, initial, cache, limit):
    """Verify all slots before adding a control or resuming a partially prepared run."""
    if not any(root.glob("starts/model_*/prepared/meta.json")):
        return None
    # v2 did not record the composition. Recheck placement before upgrading its selection.
    legacy = dict(version=2, request=initial, reference_sha256=identity["reference_sha256"], needed=identity["needed"])
    old = prior.get("identity", {})
    if (not prior.get("complete") or len(prior["attempts"]) > SAMPLES * limit
            or (old != legacy and _primary(old) != _primary(identity))):
        raise ValueError("missing or incompatible frozen Boltz-2 selection, use a new work directory")
    selected = _selected(root, request, initial, cache, prior)
    for i, (_, model) in enumerate(selected):
        prepared = root / "starts" / f"model_{i:02d}" / "prepared"
        if (prepared / "meta.json").exists():
            report = json.loads((prepared / "report.json").read_text())
            if report["info"]["source"]["boltz"] != model:
                raise ValueError("Boltz-2 predictions changed since preparation, use a new work directory")
    return selected


def ranked_models(config, workdir, device=None, paired=None) -> list[dict]:
    """Validate batches once in the parent, before launching independent starting models."""
    inputs = _validated_inputs(config)
    request, initial, cache = _request(config, inputs[3])
    needed = min(config.ensemble.models, config.run.replicas)
    limit = config.ensemble.max_prediction_batches
    accepted, attempts, seen, geometries = [], [], set(), set()
    isomer = None
    root = Path(workdir)
    path = root / "boltz/selection.json"
    identity = _identity(config, initial, needed, paired)
    prior = json.loads(path.read_text()) if path.is_file() else {}
    frozen = _frozen_selection(root, prior, identity, request, initial, cache, limit)
    if frozen is not None:
        # Never replace a slot after even one model has been prepared. Check the
        # same predictions for both arms before writing any change to their plan.
        old = prior["identity"]
        if old["version"] != identity["version"] or (paired is not None and old != identity):
            try:
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    for source, model in frozen:
                        _screen(config, paired, inputs, source, model, Path(tmp))
            except ValueError as error:
                raise ValueError(f"Frozen Boltz-2 model rejected: {error}. Use a new work directory") from error
            _publish(path, dict(prior, identity=identity))
        return [model for _, model in frozen]
    if (prior.get("complete") and prior.get("identity") == identity
            and len(prior["attempts"]) <= SAMPLES * limit):
        return [model for _, model in _selected(root, request, initial, cache, prior)]
    for batch in range(limit):
        settings = dict(initial, seed=(initial["seed"] + batch) % 2**32)
        directory, models = _cached_predictions(workdir, request, settings, cache, device)
        # Cache/inference failures propagate. Only unsuitable predictions are retried.
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            for rank, model in enumerate(models):
                row = dict(seed=settings["seed"], rank=rank, model=model["model"],
                           cache_key=model["cache_key"], sha256=model["sha256"], confidence=model["confidence_score"],
                           slot=None, reason="")
                attempts.append(row)
                if model["sha256"] in seen:
                    row["reason"] = "duplicate"
                    continue
                try:
                    placed = _screen(config, paired, inputs, directory / model["path"], model, Path(tmp))
                except ValueError as error:
                    row["reason"] = str(error)
                    continue
                row["coordinates_sha256"] = placed["coordinates_sha256"]
                if row["coordinates_sha256"] in geometries:
                    row["reason"] = "duplicate"
                    continue
                # A SMILES with unspecified stereocentres can allow several
                # compounds. All replicas must simulate the same one.
                row["isomer"] = placed["ligand_isomeric_smiles"]
                if isomer is None:
                    isomer = row["isomer"]
                elif isomer != row["isomer"]:
                    row["reason"] = "ligand stereochemistry differs from first valid model"
                    continue
                seen.add(model["sha256"])
                geometries.add(row["coordinates_sha256"])
                if len(accepted) == needed:
                    row["reason"] = "quota filled"
                    continue
                row["slot"] = len(accepted)
                accepted.append(model)
        # Each successful batch is durable even if the next inference is interrupted.
        progress = dict(identity=identity, complete=len(accepted) == needed, attempts=attempts)
        _publish(path, progress)
        if progress["complete"]:
            return accepted
    reasons = "; ".join(dict.fromkeys(row["reason"] for row in attempts if row["reason"]))
    raise ValueError(f"Boltz-2 after {limit} batches: short by {needed - len(accepted)} valid models. "
                     f"{reasons}. See {path}")


def _selected(root, request, initial, cache, plan):
    """Read the frozen slot → (seed, confidence rank) mapping without running inference."""
    starts = []
    seen, geometries = set(), set()
    for i, row in enumerate(plan["attempts"]):
        batch, rank = divmod(i, SAMPLES)
        if rank == 0:
            settings = dict(initial, seed=(initial["seed"] + batch) % 2**32)
            directory, models = _cached_predictions(root, request, settings, cache, None, cached_only=True)
        info = models[rank]
        if (row["rank"] != rank or row["seed"] != settings["seed"]
                or any(row[k] != info[k] for k in ("model", "cache_key", "sha256"))):
            raise ValueError("selected Boltz-2 model differs from cached prediction")
        if row["slot"] is not None:
            if (row["slot"] != len(starts) or row["reason"] or row["sha256"] in seen
                    or not row.get("coordinates_sha256") or row["coordinates_sha256"] in geometries):
                raise ValueError("invalid Boltz-2 model selection")
            starts.append((directory / info["path"], info))
            seen.add(info["sha256"])
            geometries.add(row["coordinates_sha256"])
    if not plan["complete"] or len(starts) != plan["identity"]["needed"] or len(plan["attempts"]) % SAMPLES:
        raise ValueError("incomplete Boltz-2 model selection")
    return starts


def stage_metal_control(root, other, config):
    """Reuse only verified batches and the exact slots screened for both compositions."""
    plan = json.loads((root / "boltz/selection.json").read_text())
    request, initial, cache = _request(config, _validated_inputs(config)[3])
    identity = _identity(config, initial, min(config.ensemble.models, config.run.replicas))
    parent = plan["identity"]
    if (parent.get("paired") != _composition(config)
            or any(parent.get(k) != identity[k] for k in ("version", "request", "reference_sha256", "needed"))):
        raise ValueError("Boltz-2 selection was not screened for this metal control")
    selected = _selected(root, request, initial, cache, plan)
    dest = other / "boltz"
    path = dest / "selection.json"
    prior = json.loads(path.read_text()) if path.is_file() else {}
    frozen = _frozen_selection(other, prior, identity, request, initial, cache, config.ensemble.max_prediction_batches)
    if frozen is not None and [m for _, m in frozen] != [m for _, m in selected]:
        raise ValueError("frozen metal control uses different Boltz-2 slots, use a new work directory")
    dest.mkdir(parents=True, exist_ok=True)
    for row in plan["attempts"][::SAMPLES]:
        key = row["cache_key"]
        if not (dest / key).exists():
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                batch = shutil.copytree(root / "boltz" / key, Path(tmp) / key)
                batch.rename(dest / key)
    _selected(other, request, initial, cache, plan)
    _publish(path, dict(plan, identity=identity))


def predict_complex(config, workdir, device=None) -> tuple[str, str, dict]:
    """Place one ranked complex in the reference frame, writing only this start's inputs."""
    inputs = _validated_inputs(config)
    request, settings, cache = _request(config, inputs[3])
    index = config.ensemble.model_index if config.ensemble else 0
    root = Path(workdir)
    if config.ensemble and root.parent.name == "starts" and root.name == f"model_{index:02d}":
        parent = root.parent.parent
        plan = json.loads((parent / "boltz/selection.json").read_text())
        identity = plan["identity"]
        needed = identity["needed"]
        # model_index is a root slot, while config.run.replicas only counts this child's replicas.
        if not index < needed <= config.ensemble.models or _primary(identity) != _identity(config, settings, needed):
            raise ValueError("selected Boltz-2 models do not match this start")
        path, info = _selected(parent, request, settings, cache, plan)[index]
    else:
        path, info = _predict(root, request, settings, cache, device, index)
    out = root / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        metadata = _place(config, inputs, path, info, Path(tmp))
        for name in ("protein.cif", "ligand.sdf"):
            (Path(tmp) / name).replace(out / name)
    return str(out / "protein.cif"), str(out / "ligand.sdf"), metadata


def _place(config, inputs, path, info, out):
    """Share exact chemistry and placement checks between screening and preparation."""
    from rdkit import Chem

    source = config.input
    molecule, reference, xyz, sequences, matches = inputs
    target = xyz[[atom for _, _, atom in matches]]
    ligand_id = _ligand_chain(sequences)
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
    protein, ligand = out / "protein.cif", out / "ligand.sdf"
    atoms = list(ligands[0].atoms())
    _write_ligand_from_smiles(ligand, config.system.ligand_resname, [a.element.symbol for a in atoms],
                              aligned[[a.index for a in atoms]], source.ligand_smiles)
    # The template assigns bond orders. Verify any stereochemistry specified
    # by the user against the actual 3D geometry sent to the force field.
    pose = Chem.MolFromMolFile(str(ligand), removeHs=False)
    if pose is None:
        raise ValueError("could not read the Boltz-2 ligand pose")
    # SDF's unspecified double-bond marker would otherwise block 3D assignment.
    Chem.RemoveStereochemistry(pose)
    Chem.AssignStereochemistryFrom3D(pose, replaceExistingTags=True)
    if not pose.HasSubstructMatch(molecule, useChirality=True):
        raise ValueError("Boltz-2 ligand stereochemistry does not match ligand_smiles")
    ligand.write_text(Chem.MolToMolBlock(pose) + "$$$$\n")
    model = app.Modeller(topology, aligned * unit.nanometer)
    metals = structural_metals(reference) if config.ensemble and config.ensemble.keep_metals else []
    kept = _add_hetero(model, reference, xyz, [*config.system.keep_hetero, *metals])
    model.delete([r for r in model.topology.residues() if r.chain.id == ligand_id])
    with protein.open("w") as handle:
        app.PDBxFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    # Compare predicted coordinates in the common Apo frame at 0.0001 Å resolution.
    # File hashes protect the original bytes, including changing headers and confidence metadata.
    geometry = np.rint(aligned * 1e5).astype("<i8")
    metadata = dict(boltz=info, reference_sha256=_sha256(Path(source.protein)), matched_ca=len(indices),
                    coordinates_sha256=hashlib.sha256(geometry.tobytes()).hexdigest(),
                    ligand_isomeric_smiles=Chem.MolToSmiles(Chem.RemoveHs(pose)),
                    rotation=rotation.tolist(), translation_nm=translation.tolist(), rmsd_nm=rmsd, kept_hetero=kept)
    if metals:
        metadata["structural_metals"] = metals
    return metadata
