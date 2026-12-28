"""Offline fixtures for the Boltz-2 interface. No model or GPU is needed."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest
import yaml
from fixtures import BENZENE_XML, write_membrane_inputs

from fmeta.config import Config
from fmeta.system import boltz
from fmeta.system.alignment import ca_chains
from fmeta.system.inputs import read_ligand, read_structure


@pytest.fixture
def prediction(inputs, tmp_path, monkeypatch):
    return _prediction(inputs, tmp_path, monkeypatch)


def _prediction(inputs, tmp_path, monkeypatch):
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
            # Distinguish source structures even after fitting to the protein.
            sample = rotated.copy()
            sample[-6:, 2] += (i - 2) * 0.01
            with (out / f"complex_model_{i}.cif").open("w") as handle:
                app.PDBxFile.writeFile(model.topology, sample * unit.nanometer, handle, keepIds=True)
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
    assert command[command.index("--num_workers") + 1] == "0"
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
        handle.write(">another\n" + "A" + "-" * 34 + "\n")
    boltz.predict_complex(config, work, device=1)
    assert len(calls) == 2
    cached = work / "boltz" / info["boltz"]["cache_key"] / info["boltz"]["path"]
    cached.write_text("damaged")
    msa = Path(config.input.msa)
    msa.write_text(msa.read_text().split(">another")[0])
    with pytest.raises(ValueError, match="manifest"):
        boltz.predict_complex(config, work)


def test_starts_use_distinct_ranked_models_from_one_prediction(prediction, tmp_path):
    legacy, calls = prediction
    config = Config.from_dict({**legacy.to_dict(), "run": {}, "ensemble": {"model_index": 0}})
    work = tmp_path / "work"
    models = boltz.ranked_models(config, work, device=1)
    assert [m["model"] for m in models] == [2, 1, 4, 3, 0]
    heights = []
    for rank, model in enumerate(models):
        start = work / "starts" / f"model_{rank:02d}"
        config.ensemble = replace(config.ensemble, model_index=rank)
        _, sdf, info = boltz.predict_complex(config, start, device=1)
        assert info["boltz"] == model and not (start / "boltz").exists()
        heights.append(read_ligand(sdf)[1][:6, 2].mean())
    assert heights - np.mean(heights) == pytest.approx([0, -0.01, 0.02, 0.01, -0.02], abs=1e-4)
    assert len(calls) == 1

    # A changed checkpoint must invalidate the root cache even within the process.
    (tmp_path / "cache" / "boltz2_conf.ckpt").write_bytes(b"changed model")
    assert boltz.ranked_models(config, work, device=1)[0]["cache_key"] != models[0]["cache_key"]
    assert len(calls) == 2


def test_retry_invalid_and_duplicate_predictions_without_mixing_ranks(prediction, tmp_path, monkeypatch):
    legacy, calls = prediction
    cfg = Config.from_dict({**legacy.to_dict(), "run": {}, "ensemble": {"models": 2}})
    original = boltz._run_boltz

    def faulty(directory, request, cache, seed, device):
        original(directory, request, cache, seed, device)
        folder = directory / "boltz_results_complex/predictions/complex"
        if seed == 0:
            # Leave one valid complex in the first batch. Move a ring atom
            # out of bonding range in the others, including confidence rank 0.
            for i in (0, 2, 3, 4):
                path = folder / f"complex_model_{i}.cif"
                top, xyz = read_structure(path)
                xyz[-1, 0] += 1.0
                with path.open("w") as handle:
                    app.PDBxFile.writeFile(top, xyz * unit.nanometer, handle, keepIds=True)
        else:
            # A changed CIF comment alone cannot turn a reused pose into an independent start.
            duplicate = (folder / "complex_model_1.cif").read_text()
            (folder / "complex_model_2.cif").write_text(duplicate + "\n# second batch\n")

    monkeypatch.setattr(boltz, "_run_boltz", faulty)
    work = tmp_path / "work"
    cfg.ensemble.max_prediction_batches = 1
    with pytest.raises(ValueError, match=r"short by 1.*connectivity"):
        boltz.ranked_models(cfg, work, device=1)
    assert len(calls) == 1
    cfg.ensemble.max_prediction_batches = 2
    models = boltz.ranked_models(cfg, work, device=1)
    assert [(m["settings"]["seed"], m["model"]) for m in models] == [(0, 1), (1, 4)]
    report = json.loads((work / "boltz/selection.json").read_text())
    assert sum("connectivity" in r["reason"] for r in report["attempts"]) == 4
    assert any(r["reason"] == "duplicate" for r in report["attempts"])
    with monkeypatch.context() as patch:
        patch.setattr(boltz, "_place", lambda *a: pytest.fail("unexpected re-screen of completed selection"))
        assert boltz.ranked_models(cfg, work, device=1) == models
    cfg.ensemble.model_index = 1
    info = boltz.predict_complex(cfg, work / "starts/model_01", device=1)[2]
    assert info["boltz"] == models[1] and len(calls) == 2
    cached = work / "boltz" / models[1]["cache_key"] / models[1]["path"]
    cached.write_text("damaged")
    with pytest.raises(ValueError, match="manifest"):
        boltz.ranked_models(cfg, work, device=1)


def test_missing_boltz_executable_explains_how_to_run(prediction, tmp_path, monkeypatch):
    config, _ = prediction

    def missing(*args, **kwargs):
        raise FileNotFoundError(boltz.BOLTZ)

    monkeypatch.setattr(boltz.subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="--boltz DIR"):
        boltz.predict_complex(config, tmp_path)


def test_replicas_share_one_stereoisomer(prediction, tmp_path, monkeypatch):
    legacy, _ = prediction
    cfg = Config.from_dict({**legacy.to_dict(), "run": {}, "ensemble": {"models": 2}})
    cfg.input.ligand_smiles = "FC(Cl)(Br)I"

    def place(config, inputs, path, info, out):
        return {"ligand_isomeric_smiles": "F[C@](Cl)(Br)I" if info["model"] == 1 else "F[C@@](Cl)(Br)I",
                "coordinates_sha256": info["sha256"]}

    monkeypatch.setattr(boltz, "_place", place)
    models = boltz.ranked_models(cfg, tmp_path, device=1)
    assert [m["model"] for m in models] == [2, 4]
    report = json.loads((tmp_path / "boltz/selection.json").read_text())
    assert "stereochemistry" in report["attempts"][1]["reason"]


@pytest.mark.parametrize("correct, opposite, unspecified", [
    ("F[C@](Cl)(Br)I", "F[C@@](Cl)(Br)I", "FC(Cl)(Br)I"),
    ("F/C=C/F", "F/C=C\\F", "FC=CF"),
])
def test_pose_must_match_only_explicit_smiles_stereo(prediction, tmp_path, monkeypatch,
                                                     correct, opposite, unspecified):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    config, _ = prediction
    molecule = Chem.AddHs(Chem.MolFromSmiles(correct))
    assert AllChem.EmbedMolecule(molecule, randomSeed=9) == 0
    molecule = Chem.RemoveHs(molecule)
    protein, xyz = read_structure(config.input.protein)
    model = app.Modeller(protein, xyz * unit.nanometer)
    topology = app.Topology()
    ligand = topology.addResidue("LIG1", topology.addChain("L"))
    for i, atom in enumerate(molecule.GetAtoms()):
        element = app.Element.getBySymbol(atom.GetSymbol())
        topology.addAtom(f"{element.symbol}{i}", element, ligand)
    model.add(topology, molecule.GetConformer().GetPositions() * unit.angstrom)
    path = tmp_path / "model.cif"
    with path.open("w") as handle:
        app.PDBxFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    monkeypatch.setattr(boltz, "_predict", lambda *args: (path, {}))
    for smiles in (correct, unspecified):
        config.input.ligand_smiles = smiles
        _, sdf, info = boltz.predict_complex(config, tmp_path)
        assert info["ligand_isomeric_smiles"] == Chem.MolToSmiles(molecule)
        assert Chem.MolFromMolFile(sdf).HasSubstructMatch(Chem.MolFromSmiles(correct), useChirality=True)
    config.input.ligand_smiles = opposite
    with pytest.raises(ValueError, match="stereochemistry"):
        boltz.predict_complex(config, tmp_path)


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


def test_metal_tracks_local_site_and_rejects_clash():
    ref = app.Topology()
    protein = ref.addChain("A")
    for _ in range(4):
        res = ref.addResidue("GLY", protein)
        ref.addAtom("CA", app.Element.getBySymbol("C"), res)
        ref.addAtom("O", app.Element.getBySymbol("O"), res)
    metal = ref.addResidue("CA", ref.addChain("M"))
    ref.addAtom("CA", app.Element.getBySymbol("Ca"), metal)
    xyz = np.array([axis * d for axis in np.eye(3) for d in (0.41, 0.24)])
    xyz = np.vstack([xyz, [2, 0, 0], [2.1, 0, 0], [0, 0, 0]])
    shift = np.array([0.12, -0.32, 0.45])
    moved = xyz.copy()
    moved[:6] += shift
    model = app.Modeller(ref, moved * unit.nanometer)
    model.delete([metal])
    boltz._add_hetero(model, ref, xyz, ["CA"])
    assert model.positions[-1].value_in_unit(unit.nanometer) == pytest.approx(shift)
    moved[7] = shift
    model = app.Modeller(ref, moved * unit.nanometer)
    model.delete([metal])
    with pytest.raises(ValueError, match="clash"):
        boltz._add_hetero(model, ref, xyz, ["CA"])
    moved[7] = xyz[7]
    moved[1] += [0.20, 0, 0]
    model = app.Modeller(ref, moved * unit.nanometer)
    model.delete([metal])
    with pytest.raises(ValueError, match="coordination changed"):
        boltz._add_hetero(model, ref, xyz, ["CA"])


def test_opm_hetero_are_added_only_when_selected_in_the_reference_frame(prediction, tmp_path):
    config, _ = prediction
    topology, xyz = read_structure(config.input.protein)
    model = app.Modeller(topology, xyz * unit.nanometer)
    extras = app.Topology()
    chain = extras.addChain("A")
    for name, element in (("NA", "Na"), ("DUM", "O"), ("POP", "C"), ("CL", "Cl"), ("CA", "Ca")):
        extras.addAtom(name, app.Element.getBySymbol(element), extras.addResidue(name, chain))
    # Both ions have protein donors, 0.25 nm from an exposed carbonyl O.
    ion = [2.463, 2.085, 0.745]
    coords = np.array([ion, [0, 0, 1.5], [0.5, 0, 0], [0, 1.1, 3.], [3.096, 3.129, 2.490]])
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

    config = Config.from_dict({**config.to_dict(), "run": {}, "ensemble": {"keep_metals": True}})
    protein, _, info = boltz.predict_complex(config, tmp_path, device=1)
    assert [r["resname"].upper() for r in info["kept_hetero"]] == ["NA", "CA"]
    assert read_structure(protein)[1][-1] == pytest.approx(coords[-1])


def test_paired_alignment_by_chain(tmp_path):
    paths = {}
    for chain, seq in (("A", "MID"), ("B", "KAC")):
        path = tmp_path / f"{chain}.csv"
        path.write_text(f"key,sequence\n0,{seq}\n1,Aa-C\n")
        paths[chain] = str(path)
    assert boltz._local_msas(paths, {"A": "MID", "B": "KAC"})[0] == paths
    with pytest.raises(ValueError, match="first MSA row"):
        boltz._local_msas(paths, {"A": "KAC", "B": "MID"})


@pytest.mark.slow
def test_predicted_complex_is_in_the_apo_frame_before_membrane_build(tmp_path, monkeypatch):
    from fmeta.workflow import prepare_stage

    inputs = write_membrane_inputs(tmp_path)
    prediction, calls = _prediction(inputs, tmp_path, monkeypatch)
    config = Config.from_dict(dict(
        task="apo-to-holo", preset="membrane", input=prediction.to_dict()["input"],
        system=dict(fix_protein=False, ligand_method="xml", ligand_xml=[BENZENE_XML], ligand_resname="BNZ"),
        run=dict(platform="CPU")))
    system = prepare_stage(config, tmp_path / "forward", device=0)
    assert len(calls) == 1 and system.membrane and system.selection.lipid.size
    reference, xyz = read_structure(inputs[0])
    target = xyz[ca_chains(reference)["A"][1]]
    np.testing.assert_allclose(system.positions[system.meta["fit_atoms"]], target, atol=1e-4)
    ligand = system.positions[system.selection.heavy_atoms("ligand")]
    np.testing.assert_allclose(ligand, read_ligand(inputs[1])[1][:6], atol=1e-4)


@pytest.mark.parametrize("tail", ["", ">gap\n---\n", ">gap\n-k--\n"])
def test_msa_requires_an_aligned_sequence_beyond_the_query(tmp_path, tail):
    path = tmp_path / "query.a3m"
    path.write_text(f">query\nMID\n{tail}")
    with pytest.raises(ValueError, match="aligned sequence"):
        boltz._local_msas(path, {"A": "MID"})
