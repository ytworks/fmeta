"""Post-selection accuracy on a regular tetrahedron with known distortions."""

import hashlib
import json

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from fmeta.analysis.poses import experimental_ligand
from fmeta.analysis.structure_accuracy import evaluate, publish_poses, score_frames
from fmeta.config import Config
from fmeta.funnel.validate import FunnelReport
from fmeta.system.builder import Prepared
from fmeta.system.inputs import read_structure
from fmeta.system.selection import classify
from fmeta.system.structure import _spec
from fmeta.workflow import save_prepared

XYZ = 0.1 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
RESIDUES = ("ALA", "GLY", "VAL", "LEU")


def _topology(names=RESIDUES):
    top = app.Topology()
    chain = top.addChain("A")
    for name in names:
        top.addAtom("CA", app.element.carbon, top.addResidue(name, chain))
    top.setUnitCellDimensions(mm.Vec3(4, 4, 4) * unit.nanometer)
    return top


def _write(path, coords, names=RESIDUES):
    with path.open("w") as fh:
        app.PDBFile.writeFile(_topology(names), coords * unit.nanometer, fh)
    return path


def _start(path, site):
    out = path / "prepared"
    out.mkdir(parents=True)
    config = Config.from_dict(dict(task="holo-to-apo"))
    config.save(path / "config.yaml")
    top, system = _topology(), mm.System()
    for _ in XYZ:
        system.addParticle(12)
    system.setDefaultPeriodicBoxVectors(*top.getPeriodicBoxVectors())
    inputs = Prepared(top, system, 1.5 * XYZ, None, classify(top, []), FunnelReport(), None, False)
    save_prepared(inputs, out, dict(task=config.task, spec=_spec(config), fit_atoms=list(range(4)),
                                    reference_xyz_nm=(2 * XYZ).tolist(), pocket_atoms=site))
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    equil = 1.25 * XYZ
    equil[3] += [4, 0, 0]  # the last CA was imaged across the box
    context.setPositions(equil)
    data = mm.XmlSerializer.serialize(context.getState(getPositions=True)).encode()
    directory = path / "equil"
    directory.mkdir()
    (directory / "state.xml").write_bytes(data)
    (directory / "equil.json").write_text(json.dumps(dict(structure_id=inputs.meta["structure_id"],
                                                          state_sha256=hashlib.sha256(data).hexdigest())))
    return path


def test_global_fit_common_pocket_and_improvement(tmp_path):
    starts = [_start(tmp_path / "a", [0]), _start(tmp_path / "b", [1])]
    target = _write(tmp_path / "target.pdb", XYZ)
    _write(tmp_path / "rank_01.pdb", XYZ * [1.4, 1, 1])
    _write(tmp_path / "rank_02.pdb", XYZ[:, [1, 2, 0]] + [1, 2, 3])
    ranking = [dict(rank=1, start=0, pdb="rank_01.pdb"), dict(rank=2, start=1, pdb="rank_02.pdb")]
    result = evaluate(target, starts, tmp_path, ranking)
    assert result["n_ca"] == 4 and result["n_pocket_ca"] == 2
    assert result["input"]["ca_rmsd_nm"] == pytest.approx(np.sqrt(3) * 0.1)
    assert result["starts"][0]["prepared"]["ca_improvement_pct"] == pytest.approx(50)
    assert result["starts"][1]["equilibrated"]["ca_improvement_pct"] == pytest.approx(75)
    # The two pocket atoms move together. A local refit would hide this displacement.
    first, second = result["structures"]
    assert first["pocket_ca_rmsd_nm"] == pytest.approx(0.04)
    assert first["pocket_distance_rmsd_nm"] == pytest.approx(0)
    assert second["ca_rmsd_nm"] == pytest.approx(0)
    assert second["ca_improvement_pct"] == pytest.approx(100)
    json.dumps(result, allow_nan=False)


def test_holdout_gaps_small_baseline_and_mismatched_sequence(tmp_path):
    starts = [_start(tmp_path / "a", [0, 3])]
    target = _write(tmp_path / "target.pdb", 2 * XYZ[:3], RESIDUES[:3])
    _write(tmp_path / "rank_01.pdb", XYZ)
    ranking = [dict(rank=1, start=0, pdb="rank_01.pdb")]
    result = evaluate(target, starts, tmp_path, ranking)
    assert result["n_ca"] == 3 and result["n_pocket_ca"] == 1
    assert result["structures"][0]["ca_improvement_pct"] is None
    assert result["structures"][0]["ca_improvement_nm"] < 0
    assert result["structures"][0]["pocket_distance_rmsd_nm"] is None
    assert result["warnings"]
    _write(target, XYZ, ("TRP", *RESIDUES[1:]))
    with pytest.raises(ValueError, match="sequence"):
        evaluate(target, starts, tmp_path, ranking)


def test_forward_raw_pose_and_publication_in_protein_frame(tmp_path, monkeypatch):
    """An incorrect Boltz pose can be stable. A correct one can move far from Boltz."""
    from fmeta import workflow

    chem = pytest.importorskip("rdkit.Chem")
    path = _start(tmp_path / "a", [0])
    prepared = workflow.load_prepared(path)
    top = _topology()
    residue = top.addResidue("LIG", top.addChain("L"), "5")
    a, b = [top.addAtom(f"C{i}", app.element.carbon, residue) for i in (1, 2)]
    top.addBond(a, b)
    # Two equally valid C atom assignments, tested below with a reversed pose.
    native = np.array([[.075, 0., 0.], [-.075, 0., 0.]])
    bad = native + [0., .35, 0.]
    target = tmp_path / "target.pdb"
    with target.open("w") as f:
        app.PDBFile.writeFile(top, np.vstack([XYZ, native]) * unit.nanometer, f, keepIds=True)
    inputs = path / "inputs"
    inputs.mkdir()
    with (inputs / "protein.cif").open("w") as f:
        app.PDBxFile.writeFile(_topology(), XYZ * unit.nanometer, f, keepIds=True)
    mol = chem.MolFromSmiles("CC")
    conf = chem.Conformer(2)
    for i, position in enumerate(bad):
        conf.SetAtomPosition(i, tuple(position * 10))
    mol.AddConformer(conf)
    prepared.meta["ligand_molblock"] = chem.MolToMolBlock(mol)
    (inputs / "ligand.sdf").write_text(prepared.meta["ligand_molblock"] + "$$$$\n")
    prepared.topology = top
    prepared.selection = classify(top, [4, 5])
    prepared.positions = np.vstack([1.5 * XYZ, bad])
    monkeypatch.setattr(workflow, "load_prepared", lambda _: prepared)
    system = mm.System()
    for _ in prepared.positions:
        system.addParticle(12)
    system.setDefaultPeriodicBoxVectors(*top.getPeriodicBoxVectors())
    context = mm.Context(system, mm.VerletIntegrator(.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(np.vstack([XYZ, native + [0., 4., 0.]]))
    state = mm.XmlSerializer.serialize(context.getState(getPositions=True)).encode()
    (path / "equil/state.xml").write_bytes(state)
    (path / "equil/equil.json").write_text(json.dumps(dict(
        structure_id=prepared.meta["structure_id"], state_sha256=hashlib.sha256(state).hexdigest())))

    ranking = [dict(rank=i, start=0, pdb=f"rank_{i:02d}.pdb", trajectory=i-1) for i in (1, 2)]
    for row in ranking:
        _write(tmp_path / row["pdb"], XYZ)
    poses = [pose[::-1] for pose in (bad, native)]
    diagnostics = publish_poses([path], [prepared], tmp_path, ranking, poses)
    assert diagnostics["n_pose_outliers"] == 1
    assert not ranking[0]["pose_outlier"] and ranking[1]["pose_outlier"]
    result = evaluate(target, [path], tmp_path, ranking, ligand_selector="LIG:L:5")
    assert result["n_pocket_ca"] == 4  # experimental site, not the one-residue predicted site
    start = result["starts"][0]
    assert start["boltz"]["ca_rmsd_nm"] == pytest.approx(0)
    assert start["prepared"]["ca_rmsd_nm"] > 0.01
    assert start["boltz"]["ligand_rmsd_nm"] == pytest.approx(.35)
    assert start["equilibrated"]["ligand_rmsd_nm"] == pytest.approx(0)
    assert result["averages"]["selected"]["n_within_2A"] == 1
    assert result["structures"][0]["ligand_rmsd_nm"] == pytest.approx(.35)
    assert result["structures"][1]["contact_recall"] == 1
    assert result["structures"][1]["pocket_fit_ligand_rmsd_nm"] == pytest.approx(0)
    scores = score_frames(target, [path], [XYZ, XYZ], ligands=[bad, native[::-1]])
    np.testing.assert_allclose(scores["ligand_rmsd_nm"], [.35, 0], atol=1e-8)
    json.dumps(result, allow_nan=False)


def test_partial_conect_can_be_completed_but_not_contradicted(tmp_path):
    chem = pytest.importorskip("rdkit.Chem")
    target = tmp_path / "partial.pdb"
    atoms = ("HETATM    1  C1  LIG L   1       0.000   0.000   0.000  1.00  0.00           C\n"
             "HETATM    2  C2  LIG L   1       1.530   0.000   0.000  1.00  0.00           C\n"
             "HETATM    3  O3  LIG L   1       2.000   1.340   0.000  1.00  0.00           O\n")
    template = chem.MolFromSmiles("CCO")
    target.write_text(atoms + "CONECT    1    2\nEND\n")
    _, ligand, pose = experimental_ligand(*read_structure(target), template, None)
    assert chem.MolToSmiles(ligand) == "CCO"
    np.testing.assert_allclose(pose, [[0, 0, 0], [.153, 0, 0], [.2, .134, 0]])
    target.write_text(atoms + "CONECT    1    3\nEND\n")
    with pytest.raises(ValueError, match="connectivity"):
        experimental_ligand(*read_structure(target), template, "LIG:L:1")


def test_multi_residue_evaluation_excludes_all_selected_ca_atoms(tmp_path):
    chem = pytest.importorskip("rdkit.Chem")
    target = tmp_path / "group.pdb"
    top = _topology()
    chain = top.addChain("L")
    for name, number in (("ALA", "1"), ("GLY", "2")):
        top.addAtom("CA", app.element.carbon, top.addResidue(name, chain, number))
    pose = np.array([[.075, 0., 0.], [-.075, 0., 0.]])
    with target.open("w") as handle:
        app.PDBFile.writeFile(top, np.vstack([XYZ, pose]) * unit.nanometer, handle, keepIds=True)
    config = Config.from_dict(dict(task="apo-to-holo", ensemble=True, evaluation=str(target),
                                   evaluation_ligand=["GLY:L:2", "ALA:L:1"]))
    config.save(tmp_path / "config.yaml")
    selector = Config.load(tmp_path / "config.yaml").evaluation_ligand
    assert selector == ["ALA:L:1", "GLY:L:2"]
    # The simulation uses a distinct ligand residue, the experimental target two amino-acid labels.
    for residue in list(top.residues())[4:]:
        residue.name = "LIG"
    meta = dict(fit_atoms=list(range(4)), reference_xyz_nm=XYZ.tolist(), pocket_atoms=[0],
                ligand_molblock=chem.MolToMolBlock(chem.MolFromSmiles("CC")))
    system = Prepared(top, mm.System(), np.vstack([XYZ, pose]), None, classify(top, [4, 5]),
                      FunnelReport(), None, False, meta=meta)
    scores = score_frames(target, [tmp_path], [XYZ], ligand_selector=selector, ligands=[pose], systems=[system])
    assert scores["ligand_rmsd_nm"][0] == pytest.approx(0)
