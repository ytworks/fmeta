"""Post-selection reporting uses published summaries and never reads an experimental file."""

import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples/structures/compare_accuracy.py"
compare = runpy.run_path(str(SCRIPT))["compare"]


def _reports(root, *, reverse=False, selection="structures"):
    task = "holo-to-apo" if reverse else "apo-to-holo"
    target = dict(target_sha256="a" * 64, evaluation_ligand=None if reverse else "ABC:B:1")
    model = dict(structure_id="model", state_sha256="b" * 64)
    structures = [dict(rank=i, start=0, replica=i % 2, pdb=f"rank_{i:02d}.pdb") for i in range(1, 6)]
    averages = dict(selected=dict(n=5, ca_rmsd_nm=0.2, pocket_ca_rmsd_nm=0.15))
    evaluation = dict(**target, structures=structures, averages=averages, warnings=[])
    md = dict(target_ca_rmsd_nm=0.3, target_pocket_ca_rmsd_nm=0.2)
    if reverse:
        evaluation.update(input=dict(ca_rmsd_nm=0.3, pocket_ca_rmsd_nm=0.3),
                          stages=dict(uniform_five=dict(mean_ca_nm=0.15, mean_pocket_nm=0.17)))
    else:
        evaluation.update(pocket_source="experimental_ligand")
        averages["boltz"] = dict(n=1, ca_rmsd_nm=0.21, pocket_ca_rmsd_nm=0.3, ligand_rmsd_nm=0.12)
        averages["selected"]["ligand_rmsd_nm"] = 0.1
        md["target_ligand_rmsd_nm"] = 0.15
    summary = dict(task=task, structures=structures, starts=[model], backend="openmm", evaluation=evaluation,
                   warnings=[], reliability="exploratory",
                   replicas=[dict(start=0, replica=i, total=50) for i in (0, 1)])
    controls = dict(task=task, **target, mean=dict(md=md),
                    replicas=[dict(**model, start=0, replica=i, frames=50, backend="openmm") for i in (1, 0)])
    for name, data in ((selection, summary), ("controls", controls)):
        (root / name).mkdir(parents=True)
        (root / name / "summary.json").write_text(json.dumps(data))
    return summary, controls


def test_accuracy_requires_strict_improvement_against_both_baselines(tmp_path):
    summary, _ = _reports(tmp_path)
    report = compare(tmp_path)
    assert report["improves_both"] and report["reliability"] == "exploratory"
    assert report["metrics"]["ligand_rmsd_nm"]["boltz_minus_selected"] == pytest.approx(0.02)
    assert report["metrics"]["pocket_ca_rmsd_nm"]["md_minus_selected"] == pytest.approx(0.05)
    summary["evaluation"]["averages"]["boltz"]["ligand_rmsd_nm"] = 0.1
    (tmp_path / "structures/summary.json").write_text(json.dumps(summary))
    assert not compare(tmp_path)["improves_both"]


@pytest.mark.parametrize("key,value", [("target_sha256", "f" * 64), ("evaluation_ligand", "ABC:B:2"),
                                       ("structure_id", "other"), ("state_sha256", "c" * 64),
                                       ("replica", 0), ("frames", 51)])
def test_refuse_unmatched_controls(tmp_path, key, value):
    _, controls = _reports(tmp_path)
    row = controls if key in controls else controls["replicas"][0]
    row[key] = value
    (tmp_path / "controls/summary.json").write_text(json.dumps(controls))
    with pytest.raises(ValueError, match="differ"):
        compare(tmp_path)


def test_forward_rejects_md_regression_and_missing_ligand(tmp_path):
    summary, controls = _reports(tmp_path)
    controls["mean"]["md"]["target_ca_rmsd_nm"] = 0.19
    (tmp_path / "controls/summary.json").write_text(json.dumps(controls))
    assert not compare(tmp_path)["improves_both"]
    summary["evaluation"]["pocket_source"] = "initial_union"
    (tmp_path / "structures/summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="experimental ligand"):
        compare(tmp_path)


def test_experiment_uses_its_own_control_report_and_canonical_ligand(tmp_path):
    summary, controls = _reports(tmp_path, selection="selections/group")
    folder = tmp_path / "selections/group"
    selectors = ["GLC:B:1", "GLC:B:2"]
    summary["evaluation"]["evaluation_ligand"] = selectors
    controls["evaluation_ligand"] = selectors[::-1]
    (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "controls.json").write_text(json.dumps(controls))
    assert compare(tmp_path, "group")["evaluation_ligand"] == selectors


def test_reverse_accuracy_reports_uniform_five_only_when_available(tmp_path):
    summary, _ = _reports(tmp_path, reverse=True, selection="selections/test")
    report = compare(tmp_path, "test")
    assert "improves_both" not in report
    assert report["metrics"]["ca_rmsd_nm"]["uniform_five_minus_selected"] == pytest.approx(-0.05)
    assert report["metrics"]["pocket_ca_rmsd_nm"]["input_minus_selected"] == pytest.approx(0.15)
    summary["evaluation"]["stages"]["uniform_five"] = None
    (tmp_path / "selections/test/summary.json").write_text(json.dumps(summary))
    assert compare(tmp_path, "test")["metrics"]["ca_rmsd_nm"]["uniform_five"] is None
