"""Stage the pinned Boltz-2 assets in an empty or partially populated cache."""

import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/boltz-community/boltz-2/resolve/main/"
ASSETS = {
    "boltz2_conf.ckpt": "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
    "boltz2_aff.ckpt": "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e",
    "mols.tar": "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7",
}


def prepare(cache: Path) -> None:
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        for name, digest in ASSETS.items():
            dest = cache / name
            source = dest if dest.exists() else Path(tmp) / name
            if source != dest:
                print(f"Fetching {name}", flush=True)
                with urllib.request.urlopen(URL + name, timeout=120) as response, source.open("wb") as output:
                    shutil.copyfileobj(response, output)
            with source.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                    raise ValueError(f"Invalid checksum for {name}, use a clean model cache")
            if source != dest:
                source.rename(dest)
        if not (cache / "mols").exists():
            with tarfile.open(cache / "mols.tar") as archive:
                archive.extractall(tmp, filter="data")
            (Path(tmp) / "mols").rename(cache / "mols")
        print(f"Verified {len(ASSETS)} Boltz-2 assets")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
