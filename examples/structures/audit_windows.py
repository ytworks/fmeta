"""Replay the December 2026 bidir3 archive. Optionally score frozen reverse shortlists."""

import argparse
import csv
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np

from fmeta.analysis.conformations import stable_selection
from fmeta.analysis.representatives import diagnostics, medoids
from fmeta.analysis.selection import stage_scores

if __package__:
    from .experimental_weights import cross_selection, weights
else:
    from experimental_weights import cross_selection, weights


def _read(archive, name, digest):
    data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"wrong SHA-256 for {name}")
    return data


def _passes(archive, root, manifest, table, candidates, ids, frames):
    """Recompute both decisions from the original (pre-symmetry) per-snapshot measurements."""
    checks = {}
    for row in csv.DictReader(io.StringIO(table.decode())):
        index, repeat = int(row["pool_id"]), int(row["repeat"])
        record = json.loads(_read(archive, root + row["path"], row["sha256"]))
        source, samples = record["source"], record["samples"]
        start = manifest["starts"][int(row["start"])]
        if (source["system_id"] != start["structure_id"] or source["trajectory"] != ids[index]
                or source["frame"] != frames[index] or source["duration_ps"] != 100
                or record["backend"] != manifest["backend"] or len(samples) != 20 or (index, repeat) in checks):
            raise ValueError(f"inconsistent validation for {row['path']}")
        passed = np.mean([s["pocket_nm"] for s in samples]) <= .25
        if manifest["task"] == "apo-to-holo":
            passed &= sum(s["contacts"] >= .3 and s["pose_nm"] <= .3 for s in samples) >= 14
        if passed != (row["passed"] == "True"):
            raise ValueError(f"validation decision disagrees for {row['path']}")
        checks[index, repeat] = passed
    if set(checks) != {(i, r) for i in candidates for r in range(2)}:
        raise ValueError(f"incomplete validation for {root}")
    return [checks[i, 0] and checks[i, 1] for i in candidates]


def audit(archive, case, sums):
    root = f"bidir3/work/{case}/"
    base = root + "full100/"
    summary = json.loads(_read(archive, base + "summary.json", sums[base + "summary.json"]))
    if (summary["status"] != "complete" or len(summary["replicas"]) != 5
            or any(r["total"] != 1000 or r["outside_grid_frames"] for r in summary["replicas"])):
        raise ValueError(f"{case} requires five complete, in-grid 100 ns trajectories")

    def saved(name):
        return _read(archive, base + name, summary["sha256"][name])

    with np.load(io.BytesIO(saved("pool.npz")), allow_pickle=False) as pool:
        x, ids, t, logs, original, candidates = (pool[k] for k in ("x", "g", "t", "logw", "w", "cand"))
    if len(set(zip(ids, t))) != summary["n_eligible"] or len(candidates) != 10:
        raise ValueError(f"unexpected feature pool for {case}")
    full = weights(logs, ids, "equal")
    np.testing.assert_allclose(full, original, rtol=1e-10, atol=1e-12)
    passed = _passes(archive, root, summary, saved("repeats.csv"), candidates, ids, t)
    if sum(passed) != summary["n_pass"]:
        raise ValueError(f"unexpected number of passing candidates in {case}")
    chosen = dict(WT=stable_selection(x, full, candidates, passed),
                  crossWT=cross_selection(x, full, ids, candidates, passed))

    def labels(indices):
        return [[int(ids[i]), int(t[i])] for i in indices]

    for method, picks in chosen.items():
        prior = summary["methods"][method]["structures"]
        np.testing.assert_array_equal(labels(picks), [[r["trajectory"], r["frame"]] for r in prior])
        mass = diagnostics(x, full, picks, ids, t > 500)["mass"]
        np.testing.assert_allclose(mass, [r["mass"] for r in prior], rtol=1e-10, atol=1e-12)

    result = dict(passing=int(sum(passed)), overlap=len(set(chosen["WT"]).intersection(chosen["crossWT"])),
                  **{key: labels(picks) for key, picks in chosen.items()})
    all_candidates = set()
    for name, threshold in (("full", 0), ("late", 500)):
        for mixing in ("equal", "ess"):
            w = weights(np.where(t > threshold, logs, -np.inf), ids, mixing)
            selected = medoids(x, w, 10)
            if name == "full" and mixing == "equal":
                np.testing.assert_array_equal(selected, candidates)
            all_candidates.update(selected)
            result[f"{name}_{mixing}"] = dict(
                eligible=np.bincount(ids[t > threshold], minlength=5).tolist(),
                replica_mass=np.bincount(ids, weights=w, minlength=5).tolist(),
                first_10_ns=float(w[t <= 100].sum()), ess=float(1 / (w @ w)), max_weight=float(w.max()),
                candidates=labels(selected), new=labels(np.setdiff1d(selected, candidates)))
    result["unique_new"] = labels(sorted(all_candidates.difference(candidates)))
    return result


def reverse_stages(archive, case, sums, frozen):
    """Use original chain coordinates only after fixing every candidate ID, in both windows."""
    import openmm.app as app
    import openmm.unit as unit

    from fmeta.analysis.structure_accuracy import _errors, _measure
    from fmeta.system.alignment import ca_chains

    def get(path):
        key = "bidir3/" + path
        return _read(archive, key, sums[key])

    def crystal(state):
        pdb = app.PDBFile(io.StringIO(get(f"inputs/{case}/{state}.pdb").decode()))
        (seq, indices), = ca_chains(pdb.topology).values()
        return seq, np.asarray(pdb.positions.value_in_unit(unit.nanometer))[indices]

    def indices(pairs):
        return np.array([rep * 1000 + frame - 1 for rep, frame in pairs])

    seq, apo = crystal("apo")
    other, holo = crystal("holo")
    root = f"work/{case}-reverse/"
    with np.load(io.BytesIO(get(root + "audit/all_ca.npz")), allow_pickle=False) as data:
        ca = data["xyz"].astype(float) / 10  # archived Cα traces are in angstrom
    with np.load(io.BytesIO(get(root + "full100/pool.npz")), allow_pickle=False) as pool:
        site = np.isin(np.arange(len(seq)), pool["site"])
    if (seq != other or ca.shape != (5, 1000, len(seq), 3) or frozen["passing"] != 10
            or frozen["full_equal"]["eligible"] != [1000] * 5 or not site.any()):
        raise ValueError(f"{case}: expected complete legacy reverse pools and matched sequences")
    scores = dict(baseline=_measure(holo, apo, site))
    saved = np.arange(5000)
    for key, crystal_ca in (("", apo), ("input_", holo)):
        errors = [_errors(frame, crystal_ca, site)[:2] for frame in ca.reshape(5000, len(seq), 3)]
        scores[key + "ca_rmsd_nm"], scores[key + "pocket_ca_rmsd_nm"] = np.asarray(errors).T
    candidates = indices(frozen["full_equal"]["candidates"])
    stages = {method: stage_scores(scores, saved, saved, candidates, [True] * 10, indices(frozen[method]))
              for method in ("WT", "crossWT")}
    # The archive lacks solvent and velocities. Stop at the candidate stage for all new shortlists.
    for name in ("full_ess", "late_equal", "late_ess"):
        window = saved[saved % 1000 >= 500] if name.startswith("late") else saved
        chosen = indices(frozen[name]["candidates"])
        stats = stage_scores(scores, saved, window, chosen, [False] * 10, [])
        stages[name] = {k: stats[k] for k in ("window", "candidates")}
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="original bidir3 cpu-replay.zip")
    parser.add_argument("--reverse-stages", action="store_true", help="score frozen lists against both crystals")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        lines = archive.read("SHA256SUMS").decode().splitlines()
        sums = {name: sha for sha, name in (line.split("  ", 1) for line in lines)}
        cases = [f"{protein}-{way}" for protein in ("rbsb", "gmpk", "lao") for way in ("forward", "reverse")]
        results = {case: audit(archive, case, sums) for case in cases}
        if args.reverse_stages:
            for protein in ("rbsb", "gmpk", "lao"):
                frozen = results[protein + "-reverse"]
                frozen["stages"] = reverse_stages(archive, protein, sums, frozen)
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
