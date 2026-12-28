"""Replay the 9e1e31f trypsin windows and score the frozen sets against crystal structures."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openmm import app, unit
from scipy.spatial.distance import cdist

from fmeta.analysis.conformations import stable_selection
from fmeta.analysis.representatives import medoids
from fmeta.system.alignment import ca_chains, superposition

if __package__:
    from .experimental_weights import cross_selection, weights
else:
    from experimental_weights import cross_selection, weights

SHA256 = "ab4369486209fb9734f1430ccf6e1c1aa6e429d53cf19e16cb6ee7d495c2a4ab"
BASE = "runs/structures/9e1e31f"
WINDOWS = f"{BASE}/study/windows"


def trials(archive, case, summary, expected):
    """Use both raw 100 ps checks per frame, including the single shared reverse candidate."""
    prefixes = (f"{BASE}/production/{case}/validation/", f"{WINDOWS}/stable/raw/{case}/validation/")
    checks = {}
    for name in archive.namelist():
        if not name.startswith(prefixes) or not name.endswith(("repeat_0.json", "repeat_1.json")):
            continue
        record = json.loads(archive.read(name))
        source, samples = record["source"], record["samples"]
        replica, frame = source["trajectory"], source["frame"]
        index = expected[replica, frame]
        start = summary["starts"][summary["replicas"][replica]["start"]]
        key = index, int(name.endswith("repeat_1.json"))
        if (source["system_id"] != start["structure_id"] or source["duration_ps"] != 100
                or record["backend"] != "cupotential" or len(samples) != 20 or key in checks):
            raise ValueError(f"inconsistent validation record {name}")
        ok = np.mean([s["pocket_nm"] for s in samples]) <= .25
        if case == "trypsin":
            ok &= sum(s["contacts"] >= .3 and s["pose_nm"] <= .3 for s in samples) >= 14
        checks[key] = bool(ok)
    if set(checks) != {(i, r) for i in expected.values() for r in range(2)}:
        raise ValueError(f"incomplete validation for {case}")
    return {i: checks[i, 0] and checks[i, 1] for i in expected.values()}


def replay(archive, case):
    summary = archive.read(f"{BASE}/production/{case}/structures/summary.json")
    with np.load(io.BytesIO(archive.read(f"{BASE}/study/{case}_pool.npz")), allow_pickle=False) as pool:
        x, g, t, logw, original = (pool[k] for k in ("x", "g", "t", "logw", "orig"))
        if str(pool["source_hash"]) != hashlib.sha256(summary).hexdigest():
            raise ValueError(f"wrong summary for {case}")
    table = csv.DictReader(io.StringIO(archive.read(f"{WINDOWS}/candidates.csv").decode()))
    rows = [r for r in table if r["case"] == case and int(r["cut_ns"]) in (0, 50)]
    expected = {(int(r["trajectory"]), int(r["frame"])): int(r["pool_id"]) for r in rows}
    if any((g[i], t[i]) != key for key, i in expected.items()):
        raise ValueError(f"inconsistent candidate provenance for {case}")
    checks = trials(archive, case, json.loads(summary), expected)
    result = {"raw_traces": len(checks) * 2}
    for cut, label in ((50, "second_half"), (0, "full")):
        logs = np.where(t > cut * 10, logw, -np.inf)
        w = weights(logs, g, "equal")
        idx = medoids(x, w, 10)
        np.testing.assert_array_equal(idx, [int(r["pool_id"]) for r in rows if int(r["cut_ns"]) == cut])
        passed = [checks[i] for i in idx]
        wt = stable_selection(x, w, idx, passed)
        if cut == 50:
            np.testing.assert_array_equal(wt, original)
        cross = cross_selection(x, w, g, idx, passed)
        result[label] = dict(eligible=int(np.isfinite(logs).sum()), passed=sum(passed),
                             ess=1 / (w @ w), first_10_ns_mass=w[t <= 100].sum(),
                             replica_frames=np.bincount(g[np.isfinite(logs)], minlength=5).tolist(),
                             equal_mass=np.bincount(g, weights=w, minlength=5).tolist(),
                             ess_mass=np.bincount(g, weights=weights(logs, g, "ess"), minlength=5).tolist(),
                             WT={"ids": wt.tolist()}, crossWT={"ids": cross.tolist()})
    return result


def score(archive, results):
    """Load reference coordinates only after both directions have been selected."""
    def read(name):
        pdb = app.PDBFile(io.StringIO(archive.read(name).decode()))
        xyz = np.asarray(pdb.positions.value_in_unit(unit.angstrom))
        (seq, ca), = ca_chains(pdb.topology).values()
        return xyz, list(pdb.topology.atoms()), seq, ca

    xyz, atoms, protein, ca = read("runs/structures/trypsin/3ptb.pdb")
    ben = xyz[[a.index for a in atoms if a.residue.name == "BEN" and a.element.symbol != "H"]]
    near = cdist(xyz, ben).min(axis=1) <= 4.5
    site = [i for i, k in enumerate(ca)
            if any(a.element.symbol != "H" and near[a.index] for a in atoms[k].residue.atoms())]
    if len(ca) != 223 or len(site) != 13:
        raise ValueError("unexpected trypsin reference or BEN site")

    def coords(name):
        data, _, seq, indices = read(name)
        if seq != protein:
            raise ValueError(f"sequence mismatch in {name}")
        return data[indices]

    for case, ref in (("trypsin", "3ptb"), ("reverse", "2ptn")):
        target = coords(f"runs/structures/trypsin/{ref}.pdb")
        for window in ("second_half", "full"):
            for method in ("WT", "crossWT"):
                selection = results[case][window][method]
                errors = []
                for index in selection["ids"]:
                    ca = coords(f"{WINDOWS}/PDB/{case}/pool_{index:04d}.pdb")
                    rot, shift, rmsd = superposition(ca, target)
                    delta = ca[site] @ rot.T + shift - target[site]
                    errors.append((rmsd, np.sqrt((delta ** 2).sum(axis=1).mean())))
                selection["global_A"], selection["site_A"] = np.mean(errors, axis=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    path = parser.parse_args().archive
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("expected the original 9e1e31f validated-cpu-replay.zip")
    with ZipFile(path) as archive:
        results = {case: replay(archive, case) for case in ("trypsin", "reverse")}
        score(archive, results)
    print(json.dumps(results, indent=2, allow_nan=False))
