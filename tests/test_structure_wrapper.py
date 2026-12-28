"""Inspect wrapper arguments with a stand-in CLI, without a Docker daemon or model download."""

import hashlib
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def wrapper(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text(r"""#!/usr/bin/env bash
set -eu
case "$1" in
  image)
    case "$*" in
      *fmeta.boltz.sha256*) echo "$BOLTZ_LOCK" ;;
      *fmeta.lock.sha256*) echo "$MD_LOCK" ;;
      *) echo "image" ;;
    esac ;;
  run) printf '%s\0' "$@" "" >> "$DOCKER_LOG" ;;
  *) echo "unexpected Docker command: $*" >&2; exit 1 ;;
esac
""")
    docker.chmod(0o755)
    # The source can be a read-only mount or a checkout without git.
    git = tmp_path / "git"
    git.write_text("#!/bin/sh\nexit 1\n")
    git.chmod(0o755)
    log = tmp_path / "calls"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", FMETA_IMAGE="fmeta:dev",
               HOME=str(tmp_path), DOCKER_LOG=str(log),
               MD_LOCK=hashlib.sha256((ROOT / "conda-linux-64.lock").read_bytes()).hexdigest(),
               BOLTZ_LOCK=hashlib.sha256((ROOT / "docker/boltz.lock").read_bytes()).hexdigest())
    env.pop("FMETA_BOLTZ_CACHE", None)

    def invoke(*args, **overrides):
        subprocess.run(["bash", str(ROOT / "scripts/in_docker.sh"), *args], cwd=tmp_path,
                       env={**env, **overrides}, check=True, stdin=subprocess.DEVNULL)
        return [line.split("\0") for line in log.read_text().split("\0\0") if line]

    return invoke


def _mounts(args):
    args = args[:args.index("--entrypoint")]
    return [args[i + 1] for i, option in enumerate(args) if option == "-v"]


@pytest.mark.parametrize("prefix", [
    ["fmeta"], ["fmeta", "-v"], ["fmeta", "--verbose"], ["fmeta", "-v", "-v"],
    ["fmeta", "-vv"], ["fmeta", "--verb"], ["fmeta", "--v", "-vv", "--verbose"],
    ["/opt/conda/bin/fmeta", "-v"], ["python", "-m", "fmeta.cli", "-v"],
])
def test_forward_fetch_is_isolated_from_the_offline_run(wrapper, tmp_path, prefix):
    cache = tmp_path / ".cache/fmeta/boltz2"
    extra = f"{tmp_path}/private:/private:ro"
    command = [*prefix, "apo-to-holo", "/private/task.yaml", "-o", "runs/forward"]
    fetch, predict = wrapper("--gpus", "all", "--mount", extra, *command)
    assert set(_mounts(fetch)) == {f"{cache}:/cache", f"{ROOT}/docker/prepare_boltz.py:/prepare_boltz.py:ro"}
    assert "--gpus" not in fetch and "/private/task.yaml" not in fetch and "runs/forward" not in fetch
    assert fetch[-2:] == ["/prepare_boltz.py", "/cache"]
    assert predict[predict.index("--network") + 1] == "none"
    assert predict[predict.index("--gpus") + 1] == "all"
    assert extra in _mounts(predict) and f"{cache}:/opt/boltz-cache:ro" in _mounts(predict)
    assert predict[-len(command):] == command


@pytest.mark.parametrize("explicit", [True, False], ids=["boltz", "offline"])
def test_existing_model_cache_runs_offline_without_fetch(wrapper, tmp_path, explicit):
    cache = tmp_path / "cached models"
    cache.mkdir()
    options = ["--boltz", str(cache)] if explicit else ["--offline"]
    default = tmp_path / "unused" if explicit else cache
    (predict,) = wrapper(*options, "fmeta", "apo-to-holo", "task.yaml", FMETA_BOLTZ_CACHE=str(default))
    assert predict[predict.index("--network") + 1] == "none"
    assert f"{cache}:/opt/boltz-cache:ro" in _mounts(predict)


@pytest.mark.parametrize("command", [
    ("holo-to-apo", "task.yaml"), ("-vv", "--ver", "holo-to-apo", "task.yaml"),
    ("apo-to-holo", "--help"), ("apo-to-holo", "--hel"),
])
def test_reverse_and_help_run_without_the_boltz_environment(wrapper, command):
    (run,) = wrapper("fmeta", "--verbose", *command)
    assert run[run.index("--network") + 1] == "none"
    assert "fmeta:dev" in run
    assert not any(":/opt/boltz-cache" in mount for mount in _mounts(run))


@pytest.mark.parametrize("flag", ["--reselect", "--estimator=mbar"])
def test_retired_experiment_does_not_download_predictions(wrapper, tmp_path, flag):
    with pytest.raises(subprocess.CalledProcessError):
        wrapper("fmeta", "apo-to-holo", flag, "-o", "runs/existing")
    assert not (tmp_path / "calls").exists()


def test_help_like_text_in_a_filename_does_not_disable_inference(wrapper):
    _, run = wrapper("fmeta", "apo-to-holo", "path containing -h here.yaml")
    assert "fmeta:structures" in run and run[run.index("--network") + 1] == "none"


def test_direction_name_as_a_value_does_not_start_inference(wrapper):
    (init,) = wrapper("fmeta", "init", "--task", "apo-to-holo")
    assert "fmeta:dev" in init


def test_downloader_cannot_mount_worktree_through_symlink(wrapper, tmp_path):
    cache = tmp_path / "cache"
    cache.symlink_to(ROOT)
    with pytest.raises(subprocess.CalledProcessError):
        wrapper("fmeta", "apo-to-holo", "task.yaml", FMETA_BOLTZ_CACHE=str(cache))
    assert not (tmp_path / "calls").exists()
