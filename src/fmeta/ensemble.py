"""Select, challenge and publish representative structures from independent WT replicas."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax

from .analysis.conformations import Features, common_site, stable_selection
from .analysis.representatives import diagnostics, log_weights, medoids
from .analysis.structure_accuracy import evaluate
from .config import Config
from .engine.pilot import calibrated
from .engine.runner import load_run_metadata
from .engine.samples import Sample
from .engine.trajectory import read_dcd, subset_topology
from .engine.unbiased import simulate
from .scheduler import directory_lock
from .structures import N_STRUCTURES, _directories, _indices, _publish, _samples, _write_csv, _write_one
from .system.alignment import AMINO_CODES


@dataclass(frozen=True)
class Frame:
    start: int
    replica: int
    trajectory: int
    directory: Path
    count: int
    sample: Sample
    contacts: float | None


def _pool(starts, systems, features, options):
    frames, vectors, logs, counts = [], [], [], []
    backends = set()
    for start, (work, p, feature) in enumerate(zip(starts, systems, features, strict=True)):
        config = Config.load(work / "config.yaml")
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
            logw = log_weights(directory, count, coverage=coverage)
            before = len(frames)
            for sample, xyz, box in _samples(directory, run, p.selection, p.meta,
                                              np.arange(p.meta["n_atoms"]), p.funnel):
                if xyz is None or sample.wall_kj_mol != 0:
                    continue
                contacts = feature.contacts_kept(xyz, box)
                if contacts is not None and contacts < options.min_contact_fraction:
                    continue
                logs.append(logw[sample.frame - 1])
                vectors.append(feature.vector(xyz, box))
                frames.append(Frame(start, replica, len(counts), directory, count, sample, contacts))
            counts.append(dict(start=start, replica=replica, total=count, eligible=len(frames) - before, **coverage))
    if len(frames) < N_STRUCTURES:
        raise ValueError(f"only {len(frames)} eligible frames after wall/contact checks, need {N_STRUCTURES}")
    return frames, np.asarray(vectors), np.asarray(logs), counts, backends.pop()


def _weights(logs, ids, mask):
    """Conditional distributions within replicas, mixed equally across represented replicas."""
    weights = np.zeros(len(logs))
    for replica in np.unique(ids[mask]):
        keep = mask & (ids == replica)
        weights[keep] = softmax(logs[keep])
    return weights / weights.sum()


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


def _challenge(root, p, config, feature, frame, xyz, box, device, *, replay=False):
    """Check each candidate with fresh velocities, retaining completed repeats across restarts."""
    opts = config.ensemble
    digest = hashlib.sha256(p.meta["structure_id"].encode())
    digest.update(f":{frame.trajectory}:{frame.sample.frame}:".encode())
    for data in xyz, box:
        digest.update(data.tobytes())
    folder = root / "validation" / digest.hexdigest()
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
        if path.is_file():
            record = json.loads(path.read_text())
            if record.get("source") != key:
                raise ValueError(f"validation identity changed at {path}")
        else:
            if replay:
                raise ValueError("validation incomplete, rerun the same directional command first")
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
                path=str(folder.relative_to(root)), start=frame.start, replica=frame.replica, frame=frame.sample.frame)


def select(root, config, starts, device, *, replay=False):
    """Export five protein PDBs. The optional target is first opened after the ranking is frozen."""
    from .workflow import load_prepared

    with ExitStack() as stack:
        for start in starts:
            stack.enter_context(directory_lock(start))
            for directory in _directories(start, Config.load(start / "config.yaml")):
                stack.enter_context(directory_lock(directory))
        systems = [load_prepared(path) for path in starts]
        site = common_site(systems)
        features = [Features.build(p, site) for p in systems]
        frames, x, logs, counts, backend = _pool(starts, systems, features, config.ensemble)
        ids = np.array([f.trajectory for f in frames])
        late = np.array([f.sample.frame > f.count // 2 for f in frames])
        full = _weights(logs, ids, np.ones(len(x), dtype=bool))
        warnings = []
        if any(c["outside_grid_hills"] or c["outside_grid_frames"] for c in counts):
            warnings.append("CVs left the bias grid. Inspect the per-replica counts before interpreting weights.")
        if len(np.unique(ids[late])) < len(counts):
            warnings.append("At least one replica supplied no eligible late frames.")
        if late.sum() >= N_STRUCTURES:
            w = _weights(logs, ids, late)
            window = "second_half"
        else:
            warnings.append("Insufficient late frames, used the full trajectory including early transients.")
            w, window = full, "full"
        if np.count_nonzero(w) < N_STRUCTURES:
            raise ValueError("fewer than five nonzero weights, extend sampling")
        candidates = medoids(x, w, min(config.ensemble.candidates, np.count_nonzero(w)))
        validation = replace(config, run=replace(config.run, backend=backend))
        checks, proteins = {}, {}
        subsets = []
        for p in systems:
            amino = np.array([a.residue.name.upper() in AMINO_CODES for a in p.topology.atoms()])
            atoms = p.selection.protein
            subsets.append(atoms[amino[atoms]])
        for i, xyz, box in _candidate_positions(frames, candidates, systems):
            f = frames[i]
            s = f.start
            checks[i] = _challenge(root, systems[s], validation, features[s], f, xyz, box, device, replay=replay)
            proteins[i] = (xyz[subsets[s]], box)
        passed = [checks[i]["passed"] for i in candidates]
        chosen = stable_selection(x, w, candidates, passed)
        if sum(passed) < N_STRUCTURES:
            warnings.append("Fewer than five stable representatives. Flagged supplements are exploratory only.")
        if config.ensemble.validation_repeats < 2:
            warnings.append("Only one unbiased check was requested per candidate.")
        status = diagnostics(x, full, chosen, ids, late)
        selected = diagnostics(x, w, chosen, ids, late)
        # The time split is meaningful only before restricting the window.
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
            ranking = []
            for rank, i in enumerate(chosen, 1):
                f = frames[i]
                p, atoms = systems[f.start], subsets[f.start]
                key = (f.sample.potential_kj_mol, f.replica, 0, f.sample.step)
                row = _write_one(stage, subset_topology(p.topology, atoms, for_pdb=True),
                                 _indices(atoms, p.meta["fit_atoms"]), p.meta, (key, f.sample, *proteins[i]), rank)
                row.update(start=f.start, trajectory=f.trajectory, contact_fraction=f.contacts,
                           stability_passed=checks[i]["passed"], mass=selected["mass"][rank-1],
                           replica_support=selected["replica_support"][rank-1])
                ranking.append(row)
            _write_csv(stage, ranking)
            summary = dict(task=config.task, selection="validated_wt_medoids", window=window,
                           reliability="exploratory" if warnings else "checks_passed",
                           warnings=warnings, backend=backend, n_frames=sum(c["total"] for c in counts),
                           n_eligible=len(x), replicas=counts, structures=ranking, diagnostics=status,
                           selection_diagnostics=selected, validation=[checks[i] for i in candidates],
                           starts=[dict(path=str(path.relative_to(root)), structure_id=p.meta["structure_id"],
                                        source=p.report.info["source"],
                                        pilot=json.loads((path / "equil/pilot.json").read_text())["bias"])
                                   for path, p in zip(starts, systems, strict=True)])
            destination = root / "structures"
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            _publish(stage, destination)
            if config.evaluation:
                # Keep all five predictions available even if the optional target is invalid.
                summary["evaluation"] = evaluate(config.evaluation, starts, destination, ranking)
                temp = Path(tmp) / "evaluated.json"
                temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
                temp.replace(destination / "summary.json")
    return summary
