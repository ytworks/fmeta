"""Short CPU structure workflows, with a fixed prediction and real explicit solvent."""

import json
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest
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
    data = dict(task=task, input=source, system=settings, membrane=membrane,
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
