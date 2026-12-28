"""Short CPU structure workflows, with a fixed prediction and real explicit solvent."""

import json
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest
import selection_experiment
import yaml
from fixtures import BENZENE_XML, write_membrane_inputs

from fmeta.cli import main as cli
from fmeta.engine.runner import load_run_metadata
from fmeta.engine.samples import read_samples
from fmeta.system.alignment import AMINO_CODES, ca_chains
from fmeta.system.inputs import read_ligand, read_structure
from fmeta.workflow import load_prepared

pytestmark = pytest.mark.slow


def _config(directory, task, source, membrane=False):
    settings = {"fix_protein": False}
    if task == "apo-to-holo":
        settings.update(ligand_method="xml", ligand_xml=[BENZENE_XML], ligand_resname="BNZ")
    data = dict(task=task, input=source, system=settings, membrane=membrane, ensemble=False,
                equilibration=dict(minimize_iterations=100, heating_ps=0.012, release_ps=0.008,
                                   free_ps=0.008, timestep_fs=1.0, seed=3),
                run=dict(platform="CPU", replicas=1, length_ns=0.000032, timestep_fs=1.0,
                         checkpoint_ps=0.016, trajectory_ps=0.004, pace_ps=0.004, seed=7))
    path = directory / "task.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def _check_output(work, task, reference):
    directory = work / "structures"
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["task"] == task and summary["n_frames"] == 8
    rows = summary["structures"]
    assert len(rows) == len(list(directory.glob("*.pdb"))) == 5
    energies = [row["potential_kj_mol"] for row in rows]
    assert energies == sorted(energies)
    if task == "holo-to-apo":
        samples = read_samples(work / "rep0", 8, pocket=True)
        assert energies == sorted(s.potential_kj_mol for s in samples)[:5]
    topology, xyz = read_structure(reference)
    sequence, indices = ca_chains(topology)["A"]
    target = xyz[indices]
    for row in rows:
        protein, positions = read_structure(directory / row["pdb"])
        assert all(r.name in AMINO_CODES for r in protein.residues())
        actual, indices = ca_chains(protein)["A"]
        assert actual == sequence
        aligned = positions[indices]
        # The PDB rounds each coordinate to 0.001 angstrom. No refit on readback.
        np.testing.assert_allclose(aligned.mean(axis=0), target.mean(axis=0), atol=1e-4)
        rmsd = np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1)))
        assert rmsd == pytest.approx(row["rmsd_nm"], abs=1e-4)


def test_apo_to_holo_generates_aligned_proteins(inputs, tmp_path, monkeypatch):
    protein, ligand = inputs
    sequence, _ = ca_chains(app.PDBFile(protein).topology)["A"]
    (tmp_path / "protein.fasta").write_text(f">A\n{sequence}\n")
    (tmp_path / "query.a3m").write_text(f">A\n{sequence}\n>aligned\n{sequence[:-1]}-\n")
    source = dict(protein=protein, sequence="protein.fasta", msa="query.a3m", ligand_smiles="c1ccccc1")

    def fixed_prediction(config, workdir, device=None):
        assert Path(config.input.sequence).is_file() and Path(config.input.msa).is_file()
        return protein, ligand, {"matched_ca": len(sequence), "rmsd_nm": 0.0}

    monkeypatch.setattr("fmeta.system.boltz.predict_complex", fixed_prediction)
    work = tmp_path / "forward"
    cli(["-v", "apo-to-holo", _config(tmp_path, "apo-to-holo", source), "-o", str(work)])
    assert load_prepared(work).selection.ligand.size == 12
    assert "funnel" in load_run_metadata(work / "rep0")
    _check_output(work, "apo-to-holo", protein)


@pytest.mark.parametrize("membrane", [False, True], ids=["water", "bilayer"])
def test_holo_to_apo_without_ligand_parameters(inputs, tmp_path, membrane):
    protein, ligand = write_membrane_inputs(tmp_path) if membrane else inputs
    reference = app.PDBFile(protein)
    model = app.Modeller(reference.topology, reference.positions)
    topology, positions = read_ligand(ligand, "BNZ")
    model.add(topology, positions * unit.nanometer)
    holo = tmp_path / "holo.pdb"
    with holo.open("w") as handle:
        app.PDBFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    source = dict(complex=holo.name, ligand_resname="BNZ", ligand_chain="L")
    if membrane:
        # Exercise the residue-to-Cα mapping after addMembrane reorders the solute.
        source["pocket_groups"] = [["A:22"], ["A:29"], ["A:22"], ["A:25"]]
    config = _config(tmp_path, "holo-to-apo", source, membrane)
    work = tmp_path / "reverse"
    cli(["-v", "prepare", config, "-o", str(work)])
    prepared = load_prepared(work)
    assert not prepared.selection.ligand.size and not (work / "prepared" / "funnel.yaml").exists()
    assert not any(force.getName() == "FunnelRestraint" for force in prepared.system.getForces())
    assert prepared.selection.water.size and bool(prepared.selection.lipid.size) == membrane
    cli(["-v", "equilibrate", str(work)])
    cli(["-v", "run", str(work), "--length-ns", "0.000016"])
    directory = work / "rep0"
    metadata = load_run_metadata(directory)
    assert "pocket" in metadata and "funnel" not in metadata
    if membrane:
        atoms = list(prepared.topology.atoms())
        assert [atoms[i].residue.id for (i,) in metadata["pocket"]["groups"]] == ["22", "29", "22", "25"]
        assert metadata["system"]["barostat"] == "MonteCarloMembraneBarostat"
    prefix = (directory / "energies.csv").read_bytes()
    assert len(prefix.splitlines()) == 5  # header and four frames
    cli(["-v", "run", str(work)])
    assert (directory / "energies.csv").read_bytes().startswith(prefix)
    assert json.loads((directory / "device.json").read_text())["restored_from"] == "checkpoint"
    cli(["-v", "export", str(work)])
    _check_output(work, "holo-to-apo", holo)

    # Reusing a completed preparation must not rebuild the membrane or change the run.
    checkpoint = (directory / "checkpoint.zip").read_bytes()
    cli(["-v", "prepare", config, "-o", str(work)])
    cli(["-v", "equilibrate", str(work)])
    with holo.open("a") as handle:
        handle.write("REMARK changed input\n")
    with pytest.raises(ValueError, match="inputs or prepared system changed"):
        cli(["-v", "prepare", config, "-o", str(work)])
    with (work / "equil" / "state.xml").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="equilibration changed"):
        cli(["-v", "run", str(work)])
    assert (directory / "checkpoint.zip").read_bytes() == checkpoint


@pytest.mark.parametrize("task,membrane", [
    ("holo-to-apo", False), ("apo-to-holo", False), ("holo-to-apo", True)])
def test_directional_ensemble_challenges_and_replays(inputs, tmp_path, monkeypatch, task, membrane):
    """Real CPU production, unbiased restarts and export. Only Boltz inference is replaced."""
    from test_boltz import _prediction

    protein, ligand = write_membrane_inputs(tmp_path) if membrane else inputs
    forward = task == "apo-to-holo"
    receptor = app.PDBFile(protein)
    model = app.Modeller(receptor.topology, receptor.positions)
    topology, positions = read_ligand(ligand, "BNZ")
    model.add(topology, positions * unit.nanometer)
    holo = tmp_path / "complex.pdb"
    with holo.open("w") as handle:
        app.PDBFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    if forward:
        boltz_config, calls = _prediction(inputs, tmp_path, monkeypatch)
        source = boltz_config.to_dict()["input"]
    else:
        source = dict(complex=holo.name, ligand_resname="BNZ")
    path = Path(_config(tmp_path, task, source, membrane))
    data = yaml.safe_load(path.read_text())
    data["run"].update(replicas=2, length_ns=0.000048)
    data["ensemble"] = dict(models=2, validation_repeats=2, candidates=6,
                            pilot_ps=0.008, validation_ps=0.004)
    path.write_text(yaml.safe_dump(data))
    work = tmp_path / "ensemble"
    args = ["-v", task, str(path), "-o", str(work), "--evaluate", str(holo if forward else protein)]
    if not membrane:
        # CPU device numbers are scheduler slots, including challenges and MD controls.
        args.extend(["--controls", "md", "--gpus", "0,1"])
    cli(args)
    output = work / "structures"
    doc = json.loads((output / "summary.json").read_text())
    assert len(doc["structures"]) == len(list(output.glob("*.pdb"))) == 5
    assert doc["n_frames"] == 24
    assert len(doc["validation"]) == 6
    assert all(len(item["repeats"]) == 2 for item in doc["validation"])
    assert sum(r["mass"] for r in doc["structures"]) == pytest.approx(1)
    assert doc["evaluation"]["input"]["ca_rmsd_nm"] < 0.001
    assert len(doc["evaluation"]["structures"]) == 5
    assert len(doc["starts"]) == (2 if forward else 1)
    if forward:
        assert len(calls) == 1
        assert [s["source"]["boltz"]["model"] for s in doc["starts"]] == [2, 1]
        assert len(list(output.glob("rank_*.sdf"))) == 5
        assert "boltz" in doc["evaluation"]["averages"]
        assert doc["evaluation"]["averages"]["selected"]["n_within_2A"] == 5
        control = json.loads((work / "controls/summary.json").read_text())
        assert control["target_sha256"] == doc["evaluation"]["target_sha256"]
        assert control["mean"]["md"]["target_ligand_rmsd_nm"] < 0.2
    elif membrane:
        prepared = load_prepared(work / "starts/model_00")
        assert prepared.selection.lipid.size and not prepared.selection.ligand.size
        assert prepared.meta["pocket"]["kind"] == "contacts-water"
    else:
        from fmeta.scheduler import read_schedule, verify_schedule
        schedules = read_schedule(work / "schedule.jsonl")
        assert all(not verify_schedule(events) for events in schedules)
        names = [job["key"] for events in schedules for job in events[0]["jobs"]]
        assert sum(name.startswith("validate_") for name in names) == len(doc["validation"])
        assert sum(name.startswith("control_") for name in names) == 2
        assert doc["evaluation"]["stages"]["saved"]["count"] == 24
        assert doc["evaluation"]["stages"]["window"]["count"] == 12
        assert len(json.loads((work / "controls/summary.json").read_text())["replicas"]) == 2
        assert "contacts" in doc["structures"][0]
    for item in doc["structures"]:
        top, _ = read_structure(output / item["pdb"])
        assert all(r.name in AMINO_CODES for r in top.residues())
    def no_launch(*args, **kwargs):
        pytest.fail("re-export must only use recorded validation")

    monkeypatch.setattr("fmeta.ensemble.simulate", no_launch)
    cli(["-v", "export", str(work)])
    assert doc == json.loads((output / "summary.json").read_text())
    assert "comparison" not in doc and "options" not in doc
    selection_experiment.main([str(work), "--window", "second_half"])
    alternate = work / "selections/second_half-tp-equal-wt-wt/summary.json"
    assert json.loads(alternate.read_text())["structures"] == doc["structures"]
    assert doc == json.loads((output / "summary.json").read_text())
    if not membrane:
        cli(args)
        assert doc == json.loads((output / "summary.json").read_text())
        monkeypatch.setattr("fmeta.generation._prepare", no_launch)
        monkeypatch.setattr("fmeta.generation._production", no_launch)
        selection_experiment.main([str(work), "--reselect", "--window", "second_half"])
        assert json.loads(alternate.read_text())["structures"] == doc["structures"]
        assert "evaluation" not in json.loads(alternate.read_text())
        if forward:
            assert len(calls) == 1
        with pytest.raises(ValueError, match="ensemble already exists"):
            cli(["-v", "prepare", str(path), "-o", str(work)])
        config = yaml.safe_load((work / "config.yaml").read_text())
        config["evaluation"] = str(tmp_path / "missing.pdb")
        (work / "config.yaml").write_text(yaml.safe_dump(config))
        replayed = selection_experiment.main([str(work), "--reselect"])
        assert "evaluation" not in replayed
        assert replayed["structures"] == doc["structures"]
        assert doc == json.loads((output / "summary.json").read_text())
        with pytest.raises((OSError, ValueError)):
            cli(["-v", "export", str(work)])
        assert "evaluation" not in json.loads((output / "summary.json").read_text())
        assert len(list(output.glob("*.pdb"))) == 5
