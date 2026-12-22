"""Directional workflows share preparation, production scheduling and selection."""

from __future__ import annotations

import json
import logging
import shutil
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from .config import Config
from .engine.platform import resolve_devices
from .ensemble import select
from .scheduler import directory_lock, run_jobs
from .workflow import equilibrate_stage, prepare_stage, replica_jobs, unfinished_jobs

log = logging.getLogger(__name__)


def _starts(root, config):
    n = min(config.ensemble.models, config.run.replicas) if config.task == "apo-to-holo" else 1
    return [root / "starts" / f"model_{i:02d}" for i in range(n)]


def _local_config(config, i, count):
    local = deepcopy(config)
    local.evaluation = None
    local.ensemble.model_index = i
    local.run.replicas = len(range(i, config.run.replicas, count))
    return local


def _check_starts(root, config, *, complete):
    if not config.ensemble or config.ensemble.model_index:
        raise ValueError("expected the root ensemble configuration")
    starts = _starts(root, config)
    actual = {path for path in (root / "starts").glob("model_*")}
    if actual.difference(starts) or (complete and actual != set(starts)):
        raise ValueError("starting models differ from the ensemble configuration")
    for i, work in enumerate(starts):
        saved = work / "config.yaml"
        if not saved.exists():
            if complete or (work / "prepared/meta.json").exists():
                raise ValueError(f"missing start configuration at {work}")
            continue
        if Config.load(saved).to_dict() != _local_config(config, i, len(starts)).to_dict():
            raise ValueError(f"start configuration differs from the ensemble at {work}")
    return starts


def _plan(root, config):
    """Freeze the run plan. The held-out comparison can be added later without new dynamics."""
    saved = root / "config.yaml"
    if (root / "prepared").exists():
        raise ValueError("a single prepared system exists here, choose a new output directory for the ensemble")
    if saved.exists():
        prior = Config.load(saved)
        prior.evaluation = config.evaluation
        if prior.to_dict() != config.to_dict():
            raise ValueError("ensemble configuration changed, use a new output directory")
    elif (root / "starts").exists():
        raise ValueError("missing root configuration for existing ensemble")
    starts = _check_starts(root, config, complete=False)
    temp = root / "config.yaml.tmp"
    config.save(temp)
    temp.replace(saved)
    return starts


def _prepare(root, config, starts, device):
    """Round-robin assignment keeps run.replicas the total across all starting models."""
    if config.task == "apo-to-holo" and any(not (s / "prepared/meta.json").exists() for s in starts):
        from .system.boltz import ranked_models
        models = ranked_models(config, root, device)
        if len(models) < len(starts):
            raise ValueError("insufficient Boltz-2 models for the requested starting structures")
        for work, model in zip(starts, models):
            if (work / "prepared/meta.json").exists():
                report = json.loads((work / "prepared/report.json").read_text())
                if report["info"]["source"]["boltz"] != model:
                    raise ValueError(f"Boltz-2 predictions changed since {work} was prepared")
    for i, work in enumerate(starts):
        local = _local_config(config, i, len(starts))
        log.info("Preparing start %d (%d production replicas)", i, local.run.replicas)
        with directory_lock(work):
            prepare_stage(local, work, device)
            equilibrate_stage(local, work, device)


def _production(root, starts, devices):
    jobs, events = [], []
    with ExitStack() as locks:
        for i, work in enumerate(starts):
            locks.enter_context(directory_lock(work))
            for job in replica_jobs(Config.load(work / "config.yaml"), work):
                name = f"model_{i:02d}_{job.key}"
                task, = job.tasks
                jobs.append(replace(job, key=name, tasks=[replace(task, name=name, log=root / f"{name}.log")]))
        status = run_jobs(jobs, devices, log=root / "schedule.jsonl", events=events.append)
    problem = unfinished_jobs(status, events, root)
    if problem:
        raise RuntimeError(problem)


def generate(config, workdir, *, controls=False):
    root = Path(workdir)
    if config.run.replicas < 1 or config.run.length_ns <= 0:
        raise ValueError("structure runs need a positive length and at least one replica")
    steps = config.run.timestep_fs * config.metad.pace / 1000.0
    frames = round(config.run.length_ns * 1000 / steps) // round(config.run.trajectory_ps / steps)
    if frames < 1 or config.run.replicas * frames < 5:
        raise ValueError("need at least five saved frames, decrease run.trajectory_ps or extend production")
    if config.ensemble.adapt_bias and config.ensemble.pilot_ps * 1000 < 2 * config.run.timestep_fs:
        raise ValueError("choose ensemble.pilot_ps of at least two integration steps")
    alternate = _metal_variant(config) if controls == "metals" else None
    devices = resolve_devices(config.run.mode, config.run.gpus, config.run.platform, per_gpu=config.run.per_gpu)
    with directory_lock(root):
        starts = _plan(root, config)
        _prepare(root, config, starts, devices[0])
        _production(root, starts, devices)
        result = select(root, config, starts, devices[0])
        if controls:
            _compare(root, config, starts, devices[0], alternate)
    return result


def replay(workdir):
    root = Path(workdir)
    with directory_lock(root):
        config = Config.load(root / "config.yaml")
        return select(root, config, _check_starts(root, config, complete=True), None, replay=True)


def _metal_variant(config):
    from .system.inputs import read_structure, structural_metals

    reference = config.input.protein or config.input.complex
    metals = set(structural_metals(read_structure(reference)[0]))
    if not metals:
        raise ValueError("no supported structural metals for the optional metal comparison")
    second = deepcopy(config)
    kept = metals.intersection(m.upper() for m in config.system.keep_hetero)
    if not config.ensemble.keep_metals and kept and kept != metals:
        raise ValueError("metal controls require all or none of the supported structural metals")
    enabled = config.ensemble.keep_metals or kept == metals
    second.ensemble.keep_metals = not enabled
    second.system.keep_hetero = [m for m in second.system.keep_hetero if m.upper() not in metals]
    return second, enabled, metals


def _compare(root, config, starts, device, alternate):
    """An opt-in experiment, kept separate from the five published predictions."""
    from .controls import compare

    original = compare(root, config, starts, device)
    if alternate is None:
        return
    second, enabled, metals = alternate
    other = root / "controls" / ("without_metals" if enabled else "with_metals")
    if config.task == "apo-to-holo":
        # Copy only the validated prediction cache. Solvation and equilibration
        # must run afresh for the new composition.
        shutil.copytree(root / "boltz", other / "boltz", dirs_exist_ok=True)
    generate(second, other, controls="md")
    counterpart = json.loads((other / "controls/summary.json").read_text())
    table = dict(metals=sorted(metals), original_keeps_metals=enabled, original=original["mean"],
                 comparison=counterpart["mean"], comparison_path=str(other.relative_to(root)))
    (root / "controls/metals.json").write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
