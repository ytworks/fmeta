"""Child process entry points for ensemble stages with independent GPU assignments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .scheduler import Job, Task, run_jobs


def dispatch(root, stage, items, devices):
    """One child per work item. Only the parent publishes aggregate results."""
    from .workflow import unfinished_jobs

    jobs = []
    for suffix, args in items:
        name = f"{stage}_{suffix}"
        command = [sys.executable, "-m", "fmeta.ensemble_jobs", stage, str(root), *map(str, args)]
        jobs.append(Job(name, [Task(name, command, root / f"{name}.log")]))
    if jobs:
        events = []
        status = run_jobs(jobs, devices, log=root / "schedule.jsonl", events=events.append)
        problem = unfinished_jobs(status, events, root)
        if problem:
            raise RuntimeError(problem)


def main():
    from .generation import _prepare_one, _starts

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "validate", "control"])
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("params", nargs="*")
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    config = Config.load(args.root / "config.yaml")
    starts = _starts(args.root, config)
    if args.stage == "prepare":
        _prepare_one(config, starts, args.index, args.device)
    elif args.stage == "validate":
        from .ensemble import validate_one
        validate_one(args.root, starts, args.index, Path(args.params[0]), args.device)
    else:
        from .controls import _replicas
        replica, target, output = args.params
        config.evaluation, config.evaluation_ligand = json.loads(target)
        row, = _replicas(args.root / "controls", config, args.index, starts[args.index],
                         args.device, replica_index=int(replica), starts=starts)
        Path(output).write_text(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
