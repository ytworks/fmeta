"""Offline fixtures for the Boltz-2 interface. No model or GPU is needed."""

import json
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest
import yaml

from fmeta.config import Config
from fmeta.system import boltz
from fmeta.system.alignment import ca_chains
from fmeta.system.inputs import read_ligand, read_structure


@pytest.fixture
def prediction(inputs, tmp_path, monkeypatch):
    """Write rigidly moved models in the layout of the Boltz-2 writer."""
    pytest.importorskip("rdkit")
    cache = tmp_path / "cache"
    (cache / "mols").mkdir(parents=True)
    for name in ("mols.tar", "mols/ALA.pkl", "boltz2_conf.ckpt", "boltz2_aff.ckpt"):
        (cache / name).write_bytes(b"fixture")
    monkeypatch.setenv("BOLTZ_CACHE", str(cache))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,9")
    protein, xyz = read_structure(inputs[0])
    seq, _ = ca_chains(protein)["A"]
    fasta, msa = tmp_path / "input.fa", tmp_path / "input.a3m"
    fasta.write_text(f">protein\n{seq}\n")
    msa.write_text(f">query\n{seq}\n>aligned\n{seq[:-1]}-\n")
    config = Config.from_dict(dict(task="apo-to-holo", input=dict(
        protein=inputs[0], sequence=str(fasta), msa=str(msa), ligand_smiles="c1ccccc1")))
    ligand, coords = read_ligand(inputs[1])
    model = app.Modeller(protein, xyz * unit.nanometer)
    model.add(ligand, coords * unit.nanometer)
    model.delete([a for a in model.topology.atoms() if a.element.symbol == "H"])
    rotated = model.positions.value_in_unit(unit.nanometer)
    rotated = np.asarray(rotated) @ [[0, -1, 0], [1, 0, 0], [0, 0, 1]] + [0.1, -3.1, 2.5]
    calls = []

    def run(command, *, check, env):
        query = yaml.safe_load(Path(command[2]).read_text())
        calls.append((command, query, env["CUDA_VISIBLE_DEVICES"]))
        directory = Path(command[command.index("--out_dir") + 1])
        out = directory / "boltz_results_complex" / "predictions" / "complex"
        out.mkdir(parents=True)
        for i, score in enumerate((0.1, 0.6, 0.9, 0.3, 0.5)):
            with (out / f"complex_model_{i}.cif").open("w") as handle:
                app.PDBxFile.writeFile(model.topology, rotated * unit.nanometer, handle, keepIds=True)
            (out / f"confidence_complex_model_{i}.json").write_text(json.dumps(dict(confidence_score=score)))

    monkeypatch.setattr(boltz.subprocess, "run", run)
    return config, calls


def test_offline_prediction_aligns_ligand_and_protein_together(inputs, prediction, tmp_path):
    config, calls = prediction
    work = tmp_path / "work"
    file, sdf, info = boltz.predict_complex(config, work, device=1)
    assert info["boltz"]["model"] == 2
    command, query, device = calls[0]
    assert device == "9" and "--use_msa_server" not in command
    assert query["sequences"][0]["protein"]["msa"] == config.input.msa
    assert query["sequences"][1]["ligand"]["smiles"] == config.input.ligand_smiles
    reference, positions = read_structure(inputs[0])
    heavy = [a.index for a in reference.atoms() if a.element.symbol != "H"]
    assert read_structure(file)[1] == pytest.approx(positions[heavy], abs=1e-4)
    assert read_ligand(sdf)[1][:6] == pytest.approx(read_ligand(inputs[1])[1][:6], abs=1e-4)

    # Reuse is content-based, including the model weights, MSA and seed.
    assert boltz.predict_complex(config, work, device=1)[2] == info
    assert len(calls) == 1
    with Path(config.input.msa).open("a") as handle:
        handle.write(">another\n" + "-" * 35 + "\n")
    boltz.predict_complex(config, work, device=1)
    assert len(calls) == 2
    cached = work / "boltz" / info["boltz"]["cache_key"] / info["boltz"]["path"]
    cached.write_text("damaged")
    msa = Path(config.input.msa)
    msa.write_text(msa.read_text().split(">another")[0])
    with pytest.raises(ValueError, match="manifest"):
        boltz.predict_complex(config, work)


def test_invalid_inputs_fail_before_inference(prediction, tmp_path):
    config, calls = prediction
    cache = tmp_path / "cache"
    (cache / "mols.tar").unlink()
    with pytest.raises(ValueError, match="mols.tar"):
        boltz.predict_complex(config, tmp_path)
    Path(config.input.msa).write_text(">wrong\nMA\n")
    with pytest.raises(ValueError, match="first MSA row"):
        boltz.predict_complex(config, tmp_path)
    config.input.msa = None
    with pytest.raises(ValueError, match="local msa"):
        boltz.predict_complex(config, tmp_path)
    assert not calls


def test_opm_hetero_are_added_only_when_selected_in_the_reference_frame(prediction, tmp_path):
    config, _ = prediction
    topology, xyz = read_structure(config.input.protein)
    model = app.Modeller(topology, xyz * unit.nanometer)
    extras = app.Topology()
    chain = extras.addChain("A")
    for name, element in (("NA", "Na"), ("DUM", "O"), ("POP", "C"), ("CL", "Cl")):
        extras.addAtom(name, app.Element.getBySymbol(element), extras.addResidue(name, chain))
    ion = [1.25, 2.5, 0.33]
    coords = np.array([ion, [0, 0, 1.5], [0.5, 0, 0], [0, 1.1, 3.]])
    model.add(extras, coords * unit.nanometer)
    path = tmp_path / "opm.pdb"
    with path.open("w") as handle:
        app.PDBFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    config.input.protein = str(path)
    config.system.keep_hetero = ["NA"]
    protein, _, info = boltz.predict_complex(config, tmp_path, device=1)
    result, positions = read_structure(protein)
    assert result.getNumResidues() == topology.getNumResidues() + 1
    assert list(result.residues())[-1].name.upper() == "NA"
    assert positions[-1] == pytest.approx(ion)
    assert [r["resname"].upper() for r in info["kept_hetero"]] == ["NA"]


def test_paired_alignment_by_chain(tmp_path):
    paths = {}
    for chain, seq in (("A", "MID"), ("B", "KAC")):
        path = tmp_path / f"{chain}.csv"
        path.write_text(f"key,sequence\n0,{seq}\n1,Aa-C\n")
        paths[chain] = str(path)
    assert boltz._local_msas(paths, {"A": "MID", "B": "KAC"})[0] == paths
    with pytest.raises(ValueError, match="first MSA row"):
        boltz._local_msas(paths, {"A": "KAC", "B": "MID"})
