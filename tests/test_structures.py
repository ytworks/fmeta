"""Selection across replicas and walkers with a wrapped, rotated soluble protein."""

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest
import yaml

from fmeta.config import Config
from fmeta.engine.pocket import PocketCV
from fmeta.engine.trajectory import subset_topology
from fmeta.funnel.geometry import Funnel, compute_cvs
from fmeta.structures import export_structures
from fmeta.system.structure import _spec, structure_id


def _saved_runs(root, task, replicas=2):
    holo = task == "apo-to-holo"
    prepared = root / "prepared"
    prepared.mkdir()
    config = Config.from_dict(dict(task=task, run=dict(replicas=replicas, walkers=2)))
    config.save(root / "config.yaml")
    top = app.Topology()
    top.setPeriodicBoxVectors((mm.Vec3(4, 0, 0), mm.Vec3(0, 4, 0), mm.Vec3(2, 2, 3)) * unit.nanometer)
    # A solvent atom ahead of the protein is absent in the DCD. A cap, an
    # ion and, in a Holo trajectory, a ligand are present but must not be exported.
    top.addAtom("O", app.element.oxygen, top.addResidue("HOH", top.addChain("W")))
    chain = top.addChain("P")
    top.addAtom("CH3", app.element.carbon, top.addResidue("ACE", chain, "9"))
    xyz = [[-1, 0, 0], [-0.3, 0, 0]]
    reference = np.array([[0, 0, 0], [0.38, 0, 0], [0.38, 0.38, 0]])
    for i, ca in enumerate(reference):
        residue = top.addResidue("ALA", chain, str(10 + i), "B" if i == 2 else "")
        for name, offset in (("N", [-0.1, 0, 0]), ("CA", [0, 0, 0]), ("C", [0.1, 0, 0]), ("O", [0.1, 0, 0.1])):
            top.addAtom(name, app.Element.getBySymbol(name[0]), residue)
            xyz.append(ca + offset)
    top.addAtom("NA", app.element.sodium, top.addResidue("NA", top.addChain("I")))
    xyz.append([0.9, 0.1, 0.7])
    ligand = []
    if holo:
        ligand = [len(xyz)]
        top.addAtom("C", app.element.carbon, top.addResidue("LIG", top.addChain("L")))
        xyz.append([0, 0, 0.25])
        funnel = Funnel(ligand, [11], [3], lower=0.15, inflection=0.7)
        funnel.save(prepared / "funnel.yaml")
    xyz = np.asarray(xyz)
    with (prepared / "topology.cif").open("w") as handle:
        app.PDBxFile.writeFile(top, xyz * unit.nanometer, handle, keepIds=True)
    np.save(prepared / "positions.npy", xyz)
    (prepared / "system.xml").write_text(mm.XmlSerializer.serialize(mm.System()))
    meta = dict(task=task, spec=_spec(config), n_atoms=len(xyz), ligand_atoms=ligand, kept_atoms=[14],
                fit_atoms=[3, 7, 11], reference_xyz_nm=reference.tolist(), pocket_atoms=[3])
    if not holo:
        pocket = PocketCV.from_positions(xyz, meta["fit_atoms"])
        meta["pocket"] = pocket.to_dict()
    meta["structure_id"] = structure_id(prepared, meta)
    (prepared / "meta.json").write_text(json.dumps(meta))
    indices = list(range(1, len(xyz)))
    settings = dict(trajectory_hills=1, trajectory_atoms=indices)
    run = dict(task=task, structure_id=meta["structure_id"], backend="openmm", settings=settings,
               bias=dict(pace=10), timestep_ps=0.002)
    run.update(dict(funnel=funnel.to_dict()) if holo else dict(pocket=meta["pocket"]))
    batches = ([-100, -90], [-7, -7], [-8, -5], [-6, -7])
    for index, energies in enumerate(batches[:replicas * 2]):
        directory = root / f"rep{index // 2}" / f"w{index % 2}"
        directory.mkdir(parents=True)
        (directory / "run.yaml").write_text(yaml.safe_dump(run))
        with zipfile.ZipFile(directory / "checkpoint.zip", "w") as archive:
            archive.writestr("meta.json", json.dumps(dict(step=20, n_frames=2)))
        with (directory / "traj.dcd").open("wb") as dcd, (directory / "energies.csv").open("w") as log:
            writer = app.DCDFile(dcd, subset_topology(top, indices), 0.002 * unit.picosecond, 0, 10)
            cvs = "s_nm,rho_nm" if holo else "d1_nm,d2_nm"
            log.write(f"frame,step,time_ps,potential_kj_mol,{cvs},wall_kj_mol\n")
            for frame, energy in enumerate(energies, 1):
                # The two lowest-energy frames miss the site and contact tests respectively.
                moved = xyz.copy()
                if holo and energy == -100:
                    moved[-1] = [-0.2, -0.2, 0.24]              # contact beyond the inflection
                if holo and energy == -90:
                    moved[-1] = reference[1] + [0, 0, 0.25]     # wrong residue
                x, y = compute_cvs(funnel, moved) if holo else pocket.distances(moved)
                log.write(f"{frame},{10 * frame},{0.02 * frame},{energy},{x},{y},0\n")
                moved[5, 2] += 0.01 * (index + frame)
                moved = moved[:, [1, 2, 0]] + [1, 1, 1]
                moved[5] += [2, 2, 3]                            # separate image of bonded oxygen
                writer.writeModel(moved[indices] * unit.nanometer)
    return reference


@pytest.mark.parametrize("task", ["apo-to-holo", "holo-to-apo"])
def test_export_ranks_whole_system_frames_and_aligns_only_protein(tmp_path, task):
    reference = _saved_runs(tmp_path, task)
    result = export_structures(tmp_path)
    dest = tmp_path / "structures"
    assert result == json.loads((dest / "summary.json").read_text())
    assert result["n_frames"] == 8
    with (dest / "ranking.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    energies = [float(row["potential_kj_mol"]) for row in rows]
    if task == "apo-to-holo":
        assert result["n_eligible"] == 6
        assert energies == [-8, -7, -7, -7, -6]
        assert [(r["replica"], r["walker"], r["frame"]) for r in rows[1:4]] == [
            ("0", "1", "1"), ("0", "1", "2"), ("1", "1", "2")]
    else:
        assert result["n_eligible"] == 8
        assert energies == [-100, -90, -8, -7, -7]
        assert "d1_nm" in rows[0] and "s_nm" not in rows[0]
    for i, row in enumerate(rows, 1):
        assert row["pdb"] == f"rank_{i:02d}.pdb"
        pdb = app.PDBFile(str(dest / row["pdb"]))
        assert [res.name for res in pdb.topology.residues()] == ["ALA"] * 3
        coords = np.array(pdb.positions.value_in_unit(unit.nanometer))
        assert np.allclose(coords[[1, 5, 9]], reference, atol=1e-4)
        source = 2 * int(row["replica"]) + int(row["walker"])
        assert coords[3, 2] == pytest.approx(0.1 + 0.01 * (source + int(row["frame"])), abs=1e-4)


def test_no_partial_export_for_mixed_runs_or_too_few_bound_samples(tmp_path):
    _saved_runs(tmp_path, "apo-to-holo", replicas=1)
    with pytest.raises(ValueError, match="only 2 eligible"):
        export_structures(tmp_path)
    path = tmp_path / "rep0" / "w1" / "run.yaml"
    path.write_text(yaml.safe_dump(dict(yaml.safe_load(path.read_text()), structure_id="another")))
    with pytest.raises(ValueError, match="prepared system"):
        export_structures(tmp_path)
    assert not (tmp_path / "structures").exists()


@pytest.mark.parametrize("damage", ["reference", "replicas", "topology"])
def test_inconsistent_run_cannot_overwrite_previous_export(tmp_path, damage):
    _saved_runs(tmp_path, "holo-to-apo")
    export_structures(tmp_path)
    dest = tmp_path / "structures"
    before = {p: p.read_bytes() for p in dest.iterdir()}
    if damage == "reference":
        path = tmp_path / "prepared" / "meta.json"
        meta = json.loads(path.read_text())
        meta["reference_xyz_nm"][0][0] += 1
        path.write_text(json.dumps(meta))
    elif damage == "replicas":
        path = tmp_path / "config.yaml"
        path.write_text(path.read_text().replace("replicas: 2", "replicas: 1"))
    else:
        path = tmp_path / "prepared" / "topology.cif"
        path.write_text(path.read_text().replace("ALA", "GLY"))
    with pytest.raises(ValueError, match="replicas" if damage == "replicas" else "prepared system"):
        export_structures(tmp_path)
    assert before == {p: p.read_bytes() for p in dest.iterdir()}


def test_export_rejects_desynchronized_energy_and_coordinate_records(tmp_path):
    _saved_runs(tmp_path, "holo-to-apo")
    directory = tmp_path / "rep1" / "w1"
    log = directory / "energies.csv"
    original = log.read_text()
    log.write_text(original.replace("1,10,0.02,", "1,10,0.04,"))
    with pytest.raises(ValueError, match="time disagrees"):
        export_structures(tmp_path)
    lines = original.splitlines()
    values = lines[1].split(",")
    values[4] = "12.34"      # right time, different coordinates
    lines[1] = ",".join(values)
    log.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="CVs"):
        export_structures(tmp_path)
    log.write_text(original)
    dcd = directory / "traj.dcd"
    dcd.write_bytes(dcd.read_bytes()[:-1])
    with pytest.raises(ValueError, match="frame count"):
        export_structures(tmp_path)
    assert not (tmp_path / "structures").exists()


def test_failed_reexport_restores_previous_results(tmp_path, monkeypatch):
    _saved_runs(tmp_path, "apo-to-holo")
    export_structures(tmp_path)
    dest = tmp_path / "structures"
    (dest / "rank_01.pdb").write_text("previous result")
    (dest / "notes").write_text("other file")
    before = {p: p.read_bytes() for p in dest.iterdir()}
    original = Path.replace
    failed = False

    def interrupted(path, target):
        nonlocal failed
        if target == dest / "rank_03.pdb" and not failed:
            failed = True
            raise OSError("interrupted write")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        export_structures(tmp_path)
    assert before == {p: p.read_bytes() for p in dest.iterdir()}
    export_structures(tmp_path)
    assert (dest / "notes").read_text() == "other file"
    assert (dest / "rank_01.pdb").read_text() != "previous result"
