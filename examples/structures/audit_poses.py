"""Retrospective check of ligand drift on the frozen December 2026 forward picks."""

import argparse
import csv
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import openmm.app as app
import openmm.unit as unit
from rdkit import Chem

from fmeta.analysis.poses import experimental_ligand, local_ligand, mappings, pose_rmsd
from fmeta.analysis.structure_accuracy import POSE_LIMIT_NM, prediction_distances
from fmeta.system.alignment import ca_chains, superposition


def _protein(pdb):
    model = app.PDBFile(io.StringIO(pdb))
    xyz = np.asarray(model.positions.value_in_unit(unit.nanometer))
    (sequence, ca), = ca_chains(model.topology).values()
    return model.topology, xyz, sequence, xyz[ca]


def predict(read, protein):
    """Evaluate drift using only the Apo reference, starting models and archived frames."""
    root = f"work/{protein}-forward/"
    audit = root + "audit/"
    _, _, sequence, apo = _protein(read(f"inputs/{protein}/apo.pdb"))
    templates = [Chem.MolFromMolBlock(read(audit + f"pred{i}.sdf")) for i in range(5)]
    positions = [mol.GetConformer().GetPositions() / 10 for mol in templates]
    candidates = json.loads(read(audit + "candidates.json"))
    summaries = json.loads(read(root + "full100/summary.json"))["methods"]
    picks = []
    for method in ("WT", "crossWT"):
        rows = summaries[method]["structures"]
        if len(rows) != 5:
            raise ValueError("expected five frozen structures per selection")
        for row in rows:
            start = row["start"]
            index = row["pool_id"]
            data = candidates[str(index)]
            if any(row[k] != data[k] for k in ("start", "trajectory", "frame")):
                raise ValueError("candidate and published frame IDs disagree")
            _, _, seq, ca = _protein(read(audit + f"candidate{index}.pdb"))
            if seq != sequence:
                raise ValueError("candidate and Apo sequences disagree")
            images = data["imaging"]
            ligand = local_ligand(np.array(images["raw_ligand_A"]), np.array([images["pocket_center_A"]]),
                                  np.array(images["cell_A"])) / 10
            np.testing.assert_allclose(ligand, np.array(data["ligand"]) / 10, rtol=0, atol=1e-8)
            rotation, shift, _ = superposition(ca, apo)
            nearest = min(prediction_distances(templates, positions, start, ligand @ rotation.T + shift))
            scores = dict(method=method, rank=row["rank"], trajectory=row["trajectory"], frame=row["frame"],
                          nearest_start_A=nearest * 10, flagged=nearest > POSE_LIMIT_NM)
            picks.append((scores, ca, ligand, templates[start]))
    return sequence, picks


def compare(read, protein, sequence, picks, archived):
    """Score each fixed prediction against the original chain's experimental Holo coordinates."""
    top, xyz, seq, holo = _protein(read(f"inputs/{protein}/holo.pdb"))
    if seq != sequence:
        raise ValueError("Apo and Holo sequences disagree")
    _, target, pose = experimental_ligand(top, xyz, picks[0][3], None)
    checked = []
    for row, ca, ligand, template in picks:
        rotation, shift, _ = superposition(ca, holo)
        score = pose_rmsd(ligand @ rotation.T + shift, pose, mappings(template, target))
        recorded = archived[protein + "-forward", row["method"], row["rank"]]
        np.testing.assert_allclose(10 * score, recorded, rtol=0, atol=0.001)
        checked.append(dict(**row, crystal_A=10 * score, exceeds_2A=score > POSE_LIMIT_NM))
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="original bidir3 cpu-replay.zip")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        lines = archive.read("SHA256SUMS").decode().splitlines()
        sums = {name: sha for sha, name in (line.split("  ", 1) for line in lines)}

        def read(path):
            key = "bidir3/" + path
            data = archive.read(key)
            if hashlib.sha256(data).hexdigest() != sums[key]:
                raise ValueError(f"wrong SHA-256 for {key}")
            return data.decode()

        frozen = {protein: predict(read, protein) for protein in ("rbsb", "gmpk", "lao")}
        archived = {(r["case"], r["method"], int(r["rank"])): float(r["ligand_A"])
                    for r in csv.DictReader(io.StringIO(read("final/poses.csv")))}
        results = {protein: compare(read, protein, *data, archived) for protein, data in frozen.items()}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
