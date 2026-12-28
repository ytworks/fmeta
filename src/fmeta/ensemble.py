"""Select, challenge and publish representative structures from independent WT replicas."""

from __future__ import annotations

import hashlib
import json
import logging
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .analysis.conformations import Features, assemble_chains, common_site, stable_selection
from .analysis.poses import local_ligand
from .analysis.representatives import diagnostics, log_weights, medoids
from .analysis.selection import Selection, cross_selection, opening_shortlist, stage_scores, weights
from .analysis.structure_accuracy import evaluate
from .config import Config
from .engine.pilot import calibrated
from .engine.runner import load_run_metadata
from .engine.samples import Sample
from .engine.trajectory import read_dcd, subset_topology
from .engine.unbiased import simulate
from .ensemble_jobs import dispatch
from .scheduler import directory_lock
from .structures import N_STRUCTURES, _directories, _indices, _publish, _samples, _write_csv, _write_one
from .system.alignment import AMINO_CODES

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    start: int
    replica: int
    trajectory: int
    directory: Path
    count: int
    sample: Sample
    contacts: float | None
    opening: float = 0.


def _pool(starts, systems, features, options, selection, saved_ca):
    frames, vectors, logs, counts = [], [], [], []
    backends = set()
    for start, (work, p, feature) in enumerate(zip(starts, systems, features, strict=True)):
        config = Config.load(work / "config.yaml")
        ca = [atom.index for atom in p.topology.atoms()
              if atom.name == "CA" and atom.residue.name.upper() in AMINO_CODES]
        if selection.shortlist == "opening":
            # Fixed lobes use the whole input-matched protein. Contacts and hydration describe the local site.
            initial = p.positions[feature.fit]
            centred = initial - initial.mean(0)
            axis = np.linalg.svd(centred, full_matrices=False)[2][0]
            left = (centred @ axis) < 0
            if not left.any() or left.all():
                raise ValueError("an opening measurement needs two distinct opposing groups")
        bias = calibrated(work, config, p.meta, (work / "equil/state.xml").read_bytes())
        for directory, (replica, _) in _directories(work, config).items():
            run = load_run_metadata(directory)
            if (run.get("structure_id") != p.meta["structure_id"] or run["task"] != config.task
                    or run["settings"]["trajectory_atoms"] is not None or run["bias"] != bias.to_dict()):
                raise ValueError(f"{directory}: expected full trajectories with the original system and pilot bias")
            backends.add(run["backend"])
            if len(backends) != 1:
                raise ValueError("use one production back end across starting models")
            with zipfile.ZipFile(directory / "checkpoint.zip") as z:
                checkpoint = json.loads(z.read("meta.json"))
            count = checkpoint["n_frames"]
            interval = bias.pace * run["timestep_ps"]
            if checkpoint["n_hills"] != round(config.run.length_ns * 1000 / interval):
                raise ValueError(f"{directory}: production length differs from the ensemble plan")
            coverage = {}
            logw = log_weights(directory, count, coverage=coverage, estimator=selection.estimator, split=True)
            before = len(frames)
            for sample, xyz, box in _samples(directory, run, p.selection, p.meta,
                                              np.arange(p.meta["n_atoms"]), p.funnel, links=feature.links):
                if saved_ca is not None:
                    saved_ca.append(xyz[ca])
                if xyz is None or sample.wall_kj_mol != 0 or not np.isfinite(logw[sample.frame - 1, 0]):
                    continue
                contacts = feature.contacts_kept(xyz, box)
                if contacts is not None and contacts < options.min_contact_fraction:
                    continue
                logs.append(logw[sample.frame - 1])
                vectors.append(feature.vector(xyz, box))
                opening = 0.
                if selection.shortlist == "opening":
                    protein = xyz[feature.fit]
                    opening = float(np.linalg.norm(protein[left].mean(0) - protein[~left].mean(0)))
                frames.append(Frame(start, replica, len(counts), directory, count, sample, contacts, opening))
            counts.append(dict(start=start, replica=replica, total=count, eligible=len(frames) - before, **coverage))
    if len(frames) < N_STRUCTURES:
        raise ValueError(f"only {len(frames)} eligible frames after grid/wall/contact checks, need {N_STRUCTURES}")
    return frames, np.asarray(vectors), np.asarray(logs), counts, backends.pop()


def _candidate_positions(frames, indices, systems):
    """A second sequential read avoids keeping a solvated trajectory in memory."""
    by_file = defaultdict(dict)
    for i in indices:
        frame = frames[i]
        by_file[frame.directory][frame.sample.frame] = int(i)
    for directory, wanted in by_file.items():
        frame = frames[next(iter(wanted.values()))]
        n_atoms = systems[frame.start].meta["n_atoms"]
        for j, (xyz, box) in enumerate(read_dcd(directory / "traj.dcd", n_atoms, frame.count), 1):
            if j in wanted:
                yield wanted[j], xyz, box
                if j == max(wanted):
                    break


def _validation_folder(root, p, config, feature, frame, xyz, box):
    digest = hashlib.sha256(p.meta["structure_id"].encode())
    digest.update(f":{frame.trajectory}:{frame.sample.frame}:".encode())
    for data in xyz, box:
        digest.update(data.tobytes())
    if p.funnel is not None:
        # Old traces contain only scalar distances. They cannot be rescored for symmetry.
        digest.update(b"residue-contacts-symmetric-pose-v2")
        digest.update(json.dumps([config.run.backend, config.run.seed, config.ensemble.validation_ps,
                                  feature.pocket.tolist()]).encode())
    return root / "validation" / digest.hexdigest()


def _challenge(root, p, config, feature, frame, xyz, box, device, *, replay=False):
    """Check each candidate with fresh velocities, retaining completed repeats across restarts."""
    opts = config.ensemble
    folder = _validation_folder(root, p, config, feature, frame, xyz, box)
    if not replay:
        folder.mkdir(parents=True, exist_ok=True)
    repeats = []
    for r in range(opts.validation_repeats):
        path = folder / f"repeat_{r}.json"
        seed = 0
        if config.run.seed:
            seed = (config.run.seed + 1000003 * (frame.trajectory + 1)
                    + 101 * frame.sample.frame + r) % 2147483646 + 1
        key = dict(seed=seed, duration_ps=opts.validation_ps, system_id=p.meta["structure_id"],
                   frame=frame.sample.frame, trajectory=frame.trajectory, pocket=feature.pocket.tolist())
        if p.funnel is not None:
            key["metrics"] = "residue-contacts-symmetric-pose-v2"
        if path.is_file():
            record = json.loads(path.read_text())
            if record.get("source") != key:
                raise ValueError(f"validation identity changed at {path}")
        else:
            if replay:
                raise ValueError(f"{path}: validation incomplete, rerun the directional command with these options")
            observations = []
            for pos, lattice, backend in simulate(p, config, xyz, box, opts.validation_ps, seed, device):
                observations.append(feature.drift(pos, lattice, xyz, box))
                name = backend
            record = dict(source=key, backend=name, samples=observations)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(record, allow_nan=False) + "\n")
            temp.replace(path)
        if record["backend"] != config.run.backend:
            raise ValueError(f"validation and production backends differ at {path}")
        observations = record["samples"]
        if not observations or not all(np.isfinite(list(obs.values())).all() for obs in observations):
            raise ValueError(f"invalid validation data in {path}")
        mean = {k: float(np.mean([obs[k] for obs in observations])) for k in observations[0]}
        passed = mean["pocket_nm"] <= opts.max_pocket_drift_nm
        if p.funnel is not None:
            retention = float(np.mean([obs["contacts"] >= opts.min_contact_fraction
                                       and obs["pose_nm"] <= opts.max_pose_drift_nm for obs in observations]))
            mean["retention"] = retention
            passed &= retention >= opts.min_retention
        repeats.append(dict(mean=mean, passed=passed, seed=seed, backend=record["backend"]))
    return dict(passed=all(r["passed"] for r in repeats), repeats=repeats,
                trajectory=frame.trajectory, time_ps=frame.sample.time_ps,
                path=str(folder.relative_to(root)), start=frame.start, replica=frame.replica, frame=frame.sample.frame)


def validate_one(root, starts, index, path, device):
    """Validate a parent-supplied full frame in its assigned process."""
    from .workflow import load_prepared

    work = starts[index]
    config = Config.load(work / "config.yaml")
    prepared = load_prepared(work, config)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta["system"] != prepared.meta["structure_id"]:
            raise ValueError("candidate belongs to another prepared system")
        config.run.backend = meta["backend"]
        feature = Features.build(prepared, meta["site"], workdir=work)
        frame = Frame(index, meta["replica"], meta["trajectory"], work / f"rep{meta['replica']}",
                      meta["count"], Sample(*meta["sample"]), None)
        _challenge(root, prepared, config, feature, frame, data["xyz"], data["box"], device)


def _validate(root, config, systems, features, site, frames, candidates, devices, replay):
    """Only stage uncached candidates on parallel devices. Replay never launches simulations."""
    pending, checks, proteins, poses, subsets = [], {}, {}, {}, []
    for p in systems:
        amino = np.array([a.residue.name.upper() in AMINO_CODES for a in p.topology.atoms()])
        atoms = p.selection.protein
        subsets.append(atoms[amino[atoms]])
    with TemporaryDirectory(dir=root) as tmp:
        for i, xyz, box in _candidate_positions(frames, candidates, systems):
            f = frames[i]
            s = f.start
            p, feature = systems[s], features[s]
            folder = _validation_folder(root, p, config, feature, f, xyz, box)
            missing = sum(not (folder / f"repeat_{j}.json").is_file()
                          for j in range(config.ensemble.validation_repeats))
            log.info("Trajectory %d frame %d: %d of %d validation repeats missing (%s)",
                     f.trajectory, f.sample.frame, missing, config.ensemble.validation_repeats, folder)
            if not replay and len(devices) > 1 and missing:
                path = Path(tmp) / f"{i}.npz"
                meta = dict(system=p.meta["structure_id"], trajectory=f.trajectory, replica=f.replica,
                            sample=f.sample, count=f.count, site=site, backend=config.run.backend)
                np.savez(path, meta=json.dumps(meta), xyz=xyz, box=box)
                pending.append((str(i), [s, path]))
            else:
                checks[i] = _challenge(root, p, config, feature, f, xyz, box, devices[0], replay=replay)
            xyz = assemble_chains(xyz, box, feature.links)
            proteins[i] = (xyz[subsets[s]], box)
            if p.funnel is not None:
                poses[i] = xyz[feature.ligand]
        if pending:
            dispatch(root, "validate", pending, devices)
            for key, (s, path) in pending:
                i = int(key)
                with np.load(path, allow_pickle=False) as data:
                    checks[i] = _challenge(root, systems[s], config, features[s], frames[i],
                                           data["xyz"], data["box"], None, replay=True)
    return subsets, checks, proteins, poses


def _rankings(x, w, ids, candidates, passed, frames, selection):
    wt = stable_selection(x, w, candidates, passed)
    cross = cross_selection(x, w, ids, candidates, passed) if len(candidates) <= 10 else None
    if selection.selector == "crosswt" and cross is None:
        raise ValueError("crossWT requires five passing candidates spanning at least two trajectories")

    def picks(indices):
        return [dict(trajectory=frames[i].trajectory, frame=frames[i].sample.frame,
                     time_ps=frames[i].sample.time_ps) for i in indices]

    comparison = dict(wt=picks(wt), crosswt=None if cross is None else picks(cross),
                      overlap=None if cross is None else len(set(wt).intersection(cross)))
    return (wt if selection.selector == "wt" else cross), comparison


def _evaluate(config, starts, systems, destination, ranking, saved_ca, frames, counts, w, candidates, passed, chosen):
    result = evaluate(config.evaluation, starts, destination, ranking, ligand_selector=config.evaluation_ligand)
    result["evaluation_ligand"] = config.evaluation_ligand
    if saved_ca is not None:
        from .analysis.structure_accuracy import score_frames
        scores = score_frames(config.evaluation, starts, np.asarray(saved_ca), systems=systems)
        offsets = np.cumsum([0] + [item["total"] for item in counts])
        indices = np.array([offsets[f.trajectory] + f.sample.frame - 1 for f in frames])
        result["stages"] = stage_scores(scores, indices, indices[w > 0], indices[candidates], passed, indices[chosen])
    return result


def select(root, config, starts, devices, *, replay=False, selection=None):
    """Export five protein PDBs. The optional target is first opened after the ranking is frozen."""
    from .workflow import load_prepared

    selection = selection or Selection()
    selection.validate(config)
    with ExitStack() as stack:
        for start in starts:
            stack.enter_context(directory_lock(start))
            for directory in _directories(start, Config.load(start / "config.yaml")):
                stack.enter_context(directory_lock(directory))
        systems = [load_prepared(path) for path in starts]
        site = common_site(systems)
        features = [Features.build(p, site, workdir=path) for p, path in zip(systems, starts, strict=True)]
        saved_ca = [] if config.task == "holo-to-apo" and config.evaluation else None
        frames, x, logs, counts, backend = _pool(starts, systems, features, config.ensemble, selection, saved_ca)
        ids = np.array([f.trajectory for f in frames])
        late = np.array([f.sample.frame > f.count // 2 for f in frames])
        full, early_w, late_w = (weights(column, ids, selection.mixing) for column in logs.T)
        warnings = []
        if any(c["outside_grid_hills"] or c["outside_grid_frames"] for c in counts):
            warnings.append("CVs left the bias grid. Outside frames were excluded. Inspect the per-replica counts.")
        if len(np.unique(ids[late])) < len(counts):
            warnings.append("At least one replica supplied no eligible late frames.")
        window = selection.window
        if window == "auto":
            window = "second_half" if late.sum() >= N_STRUCTURES else "full"
            if window == "full":
                warnings.append("Insufficient late frames, used the full trajectory including early transients.")
        w = late_w if window == "second_half" else full
        if w is None or np.count_nonzero(w) < N_STRUCTURES:
            raise ValueError(f"fewer than five nonzero weights in {window}, extend sampling")
        for j, item in enumerate(counts):
            local = w[ids == j]
            item.update(contribution=float(local.sum()), weighted_frames=int(np.count_nonzero(local)),
                        ess=float(local.sum()**2 / (local @ local)) if local.any() else 0.)
        if selection.shortlist == "opening":
            candidates = opening_shortlist(x, w, ids, np.array([f.opening for f in frames]),
                                           np.array([f.sample.cv1 for f in frames]),
                                           np.array([f.sample.cv2 for f in frames]))
        else:
            candidates = medoids(x, w, min(config.ensemble.candidates, np.count_nonzero(w)))
        validation = replace(config, run=replace(config.run, backend=backend))
        subsets, checks, proteins, poses = _validate(root, validation, systems, features, site, frames, candidates,
                                                      devices or [None], replay)
        if selection.shortlist == "opening":
            for i in candidates:
                f = frames[i]
                checks[i].update(opening_nm=f.opening, contacts=f.sample.cv1, water=f.sample.cv2)
        passed = [checks[i]["passed"] for i in candidates]
        chosen, comparison = _rankings(x, w, ids, candidates, passed, frames, selection)
        if sum(passed) < N_STRUCTURES:
            warnings.append("Fewer than five stable representatives. Flagged supplements are exploratory only.")
        if config.ensemble.validation_repeats < 2:
            warnings.append("Only one unbiased check was requested per candidate.")
        status = diagnostics(x, full, chosen, ids, late, window_weights=(early_w, late_w))
        selected = diagnostics(x, w, chosen, ids, late)
        first10 = np.array([f.sample.time_ps <= 10000 for f in frames])
        status["first_10ns_mass"] = float(full[first10].sum())
        selected["first_10ns_mass"] = float(w[first10].sum())
        for field in ("early_mass", "late_mass", "early_late_tv", "warnings"):
            selected.pop(field)
        warnings.extend(status["warnings"])
        if selected["max_replica_tv"] > 0.25 or min(selected["replica_support"]) < 2:
            warnings.append("Selected window has limited agreement between independent trajectories.")
        if selected["ess"] < N_STRUCTURES:
            warnings.append("Strong weight concentration in the selection window.")
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "structures"
            stage.mkdir()
            ranking, aligned = [], []
            for rank, i in enumerate(chosen, 1):
                f = frames[i]
                p, atoms = systems[f.start], subsets[f.start]
                key = (f.sample.potential_kj_mol, f.replica, 0, f.sample.step)
                row, whole, rot, shift = _write_one(
                    stage, subset_topology(p.topology, atoms, for_pdb=True),
                    _indices(atoms, p.meta["fit_atoms"]), p.meta, (key, f.sample, *proteins[i]), rank)
                if poses:
                    # Apply the exact protein transform, including final chain reassembly, to its paired ligand.
                    site_xyz = whole[_indices(atoms, p.meta["pocket_atoms"])]
                    aligned.append(local_ligand(poses[i], site_xyz, proteins[i][1]) @ rot.T + shift)
                row.update(start=f.start, trajectory=f.trajectory, contact_fraction=f.contacts,
                           stability_passed=checks[i]["passed"], mass=selected["mass"][rank-1],
                           replica_support=selected["replica_support"][rank-1])
                ranking.append(row)
            origins = []
            for path, system in zip(starts, systems, strict=True):
                pilot = json.loads((path / "equil/pilot.json").read_text())
                origins.append(dict(path=str(path.relative_to(root)), structure_id=system.meta["structure_id"],
                                    state_sha256=pilot["source"]["state_sha256"], source=system.report.info["source"],
                                    pilot=pilot["bias"]))
            summary = dict(task=config.task, selection=f"validated_{selection.selector}_medoids", window=window,
                           options=asdict(selection), output=str(selection.output), comparison=comparison,
                           reliability="exploratory" if warnings else "checks_passed",
                           warnings=warnings, backend=backend, n_frames=sum(c["total"] for c in counts),
                           n_eligible=len(x), replicas=counts, structures=ranking, diagnostics=status,
                           selection_diagnostics=selected, validation=[checks[i] for i in candidates],
                           starts=origins)
            if poses:
                from .analysis.structure_accuracy import publish_poses
                summary["pose_diagnostics"] = publish_poses(starts, systems, stage, ranking, aligned)
            _write_csv(stage, ranking)
            destination = root / selection.output
            destination.parent.mkdir(parents=True, exist_ok=True)
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            _publish(stage, destination)
            if config.evaluation:
                # Keep all five predictions available even if the optional target is invalid.
                summary["evaluation"] = _evaluate(config, starts, systems, destination, ranking, saved_ca, frames,
                                                  counts, w, candidates, passed, chosen)
                temp = Path(tmp) / "evaluated.json"
                temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
                temp.replace(destination / "summary.json")
    return summary
