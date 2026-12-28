"""Compare selection methods on completed trajectories, without changing published structures."""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from fmeta import ensemble
from fmeta.analysis.conformations import assemble_chains, stable_selection
from fmeta.analysis.representatives import medoids
from fmeta.cli import _evaluation_options, _gpus, _show_structures
from fmeta.config import Config
from fmeta.engine.platform import MODES, resolve_devices
from fmeta.generation import _check_starts
from fmeta.scheduler import directory_lock
from fmeta.structures import N_STRUCTURES

if __package__:
    from . import experimental_weights as experiment
else:
    import experimental_weights as experiment


def _opening(pool):
    """Measure lobe separation only for the experimental reverse shortlist."""
    # Reverse runs share one start. Split its initial Cα positions along the first principal axis.
    feature, = pool.features
    initial = pool.systems[0].positions[feature.fit]
    centred = initial - initial.mean(0)
    left = centred @ np.linalg.svd(centred, full_matrices=False)[2][0] < 0
    if not left.any() or left.all():
        raise ValueError("an opening measurement needs two distinct opposing groups")
    opening = np.empty(len(pool.frames))
    for i, xyz, box in ensemble._candidate_positions(pool.frames, range(len(pool.frames)), pool.systems):
        protein = assemble_chains(xyz, box, feature.links)[feature.fit]
        opening[i] = np.linalg.norm(protein[left].mean(0) - protein[~left].mean(0))
    return opening


def _rankings(x, w, ids, candidates, passed, frames, selection):
    wt = stable_selection(x, w, candidates, passed)
    cross = experiment.cross_selection(x, w, ids, candidates, passed) if len(candidates) <= 10 else None
    if selection.selector == "crosswt" and cross is None:
        raise ValueError("crossWT requires five passing candidates spanning at least two trajectories")

    def picks(indices):
        return [dict(trajectory=frames[i].trajectory, frame=frames[i].sample.frame,
                     time_ps=frames[i].sample.time_ps) for i in indices]

    comparison = dict(wt=picks(wt), crosswt=None if cross is None else picks(cross),
                      overlap=None if cross is None else len(set(wt).intersection(cross)))
    return (wt if selection.selector == "wt" else cross), comparison



def _select(root, config, starts, selection, devices):
    with ensemble.trajectories(config, starts) as pool:
        x, ids, frames = pool.vectors, pool.ids, pool.frames
        window = pool.window if selection.window == "auto" else selection.window
        if selection.estimator == "mbar":
            logs = experiment.mbar_logs(frames, window)
        else:
            logs = np.where(pool.late, pool.logs, -np.inf) if window == "second_half" else pool.logs
        w = experiment.weights(logs, ids, selection.mixing)
        if w is None or np.count_nonzero(w) < N_STRUCTURES:
            raise ValueError(f"fewer than five nonzero weights in {window}, extend sampling")
        if selection.shortlist == "opening":
            opening = _opening(pool)
            candidates = experiment.opening_shortlist(x, w, ids, opening, np.array([f.sample.cv1 for f in frames]),
                                                      np.array([f.sample.cv2 for f in frames]))
        else:
            candidates = medoids(x, w, min(config.ensemble.candidates, np.count_nonzero(w)))
        validated = pool.validate(root, config, candidates, devices, replay=devices is None)
        checks = validated[1]
        if selection.shortlist == "opening":
            for i in candidates:
                f = frames[i]
                checks[i].update(opening_nm=opening[i], contacts=f.sample.cv1, water=f.sample.cv2)
        passed = [checks[i]["passed"] for i in candidates]
        chosen, comparison = _rankings(x, w, ids, candidates, passed, frames, selection)
        metadata = dict(options=asdict(selection), comparison=comparison,
                        diagnostics_reference=dict(estimator="tp", mixing="equal"))
        return ensemble.publish(root, config, pool, window, w, candidates, validated, chosen,
                                output=selection.output, selection=f"validated_{selection.selector}_medoids",
                                metadata=metadata)


def _devices(run, args):
    gpus, per_gpu = run.gpus, run.per_gpu
    if args.mode == "sequential":
        gpus = gpus[:1] if isinstance(gpus, list) else None
        per_gpu = 1
    if args.gpus is not None:
        gpus = args.gpus
    if args.per_gpu is not None:
        per_gpu = args.per_gpu
    mode = args.mode or run.mode
    if args.mode is None and mode == "sequential" and (gpus == "all" or len(gpus or []) > 1 or per_gpu > 1):
        mode = "parallel"
    return resolve_devices(mode, gpus, run.platform, per_gpu=per_gpu)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("--window", choices=("auto", "full", "second_half"), default="auto")
    parser.add_argument("--estimator", choices=("tp", "mbar"), default="tp")
    parser.add_argument("--mixing", choices=("equal", "ess"), default="equal")
    parser.add_argument("--shortlist", choices=("wt", "opening"), default="wt")
    parser.add_argument("--selector", choices=("wt", "crosswt"), default="wt")
    parser.add_argument("--reselect", action="store_true", help="run only missing stability checks")
    parser.add_argument("--gpus", type=_gpus)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--per-gpu", type=int)
    parser.add_argument("--controls", choices=("md",), help="compute or rescore matched controls")
    parser.add_argument("-v", "--verbose", action="store_true")
    _evaluation_options(parser)
    args = parser.parse_args(argv)
    if not args.reselect and any(arg is not None for arg in (args.gpus, args.mode, args.per_gpu, args.controls)):
        parser.error("device overrides and --controls require --reselect")
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    root = args.workdir.resolve()
    if not (root / "config.yaml").is_file():
        parser.error("expected a completed ensemble work directory")
    selection = experiment.Selection(args.window, args.estimator, args.mixing, args.shortlist, args.selector)
    with directory_lock(root):
        saved = Config.load(root / "config.yaml")
        selection.validate(saved)
        starts = _check_starts(root, saved, complete=True)
        # Scheduling is local to this call. Workers load the original start configuration.
        devices = _devices(saved.run, args) if args.reselect else None
        target = str(Path(args.evaluate).resolve()) if args.evaluate else None
        config = replace(saved, evaluation=target, evaluation_ligand=args.evaluate_ligand)
        result = _select(root, config, starts, selection, devices)
        if args.controls:
            from fmeta.controls import compare
            compare(root, config, starts, devices=devices, report=root / selection.output / "controls.json")
    _show_structures(result, root)
    return result


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
