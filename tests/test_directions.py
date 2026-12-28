"""The command determines the task, including when the YAML has no task key."""

import pytest

from fmeta.cli import main


def test_directional_entrypoints(monkeypatch, tmp_path):
    def capture(config, out):
        calls.append(config)
        return {"task": config.task, "n_eligible": 5, "n_frames": 5, "structures": []}

    calls = []
    monkeypatch.setattr("fmeta.workflow.run_all", capture)
    main(["apo-to-holo", "--protein", "apo.pdb", "--sequence", "seq.fasta",
          "--msa", "seq.a3m", "--ligand-smiles", "C", "--backend", "openmm"])
    assert calls[0].run.backend == "openmm"
    path = tmp_path / "task.yaml"
    path.write_text("input: {complex: holo.pdb, ligand_resname: LIG}")
    main(["holo-to-apo", str(path), "--ligand-chain", "A", "--ligand-resid", "52"])
    assert calls[0].task == "apo-to-holo" and calls[0].input.msa.endswith("seq.a3m")
    assert calls[1].task == "holo-to-apo" and calls[1].input.complex == str(tmp_path / "holo.pdb")
    assert calls[1].input.ligand_chain == "A" and calls[1].input.ligand_resid == "52"
    path.write_text("task: apo-to-holo")
    with pytest.raises(SystemExit, match="holo-to-apo"):
        main(["holo-to-apo", str(path)])
    with pytest.raises(SystemExit) as removed:
        main(["auto", str(path)])
    assert removed.value.code == 2
    assert len(calls) == 2 and all(c.ensemble for c in calls)
    path.write_text("ensemble: false\ninput: {complex: holo.pdb, ligand_resname: LIG}")
    main(["holo-to-apo", str(path)])
    assert calls[-1].ensemble is None
    monkeypatch.setattr("fmeta.workflow.format_summary", lambda result: "binding")
    main(["binding", "--protein", "apo.pdb", "--ligand", "ligand.sdf", "--backend", "cupotential"])
    assert calls[-1].run.backend == "cupotential"
    assert calls[-1].task == "binding" and calls[-1].ensemble is None
    main(["holo-to-apo", "--complex", "holo.pdb", "--ligand-residue", "GLC:B:1",
          "--ligand-residue", "GLC:B:2", "--backend", "openmm"])
    assert calls[-1].input.ligand_residues == ["GLC:B:1", "GLC:B:2"]
    assert calls[-1].run.backend == "openmm"
    main(["apo-to-holo", "--protein", "apo.pdb", "--sequence", "seq.fasta",
          "--msa", "seq.a3m", "--ligand-smiles", "CC", "--evaluate", "target.pdb",
          "--evaluate-ligand", "GLC:B:2", "--evaluate-ligand", "GLC:B:1"])
    assert calls[-1].evaluation_ligand == ["GLC:B:1", "GLC:B:2"]


@pytest.mark.parametrize("command", ["apo-to-holo", "holo-to-apo", "export"])
def test_experimental_options_are_not_product_cli(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--evaluate-ligand" in help_text
    for flag in ("--window", "--estimator", "--mixing", "--shortlist", "--selector", "--reselect"):
        assert flag not in help_text


def test_resume_does_not_mix_predictions_or_drop_starts(tmp_path, monkeypatch):
    import json

    from fmeta.config import Config
    from fmeta.generation import _check_starts, _local_config, _plan, _prepare

    cfg = Config.from_dict({"task": "apo-to-holo", "ensemble": {"models": 2}, "run": {"replicas": 5}})
    starts = _plan(tmp_path, cfg)
    for i, work in enumerate(starts):
        work.mkdir(parents=True)
        local = _local_config(cfg, i, 2)
        assert local.run.replicas == (3 if i == 0 else 2)
        local.save(work / "config.yaml")
    (starts[0] / "prepared").mkdir()
    (starts[0] / "prepared/meta.json").write_text("{}")
    report = {"info": {"source": {"boltz": {"model": 2, "sha256": "original"}}}}
    (starts[0] / "prepared/report.json").write_text(json.dumps(report))
    monkeypatch.setattr("fmeta.system.boltz.ranked_models",
                        lambda *_: [{"model": 2, "sha256": "new"}, {"model": 0}])
    with pytest.raises(ValueError, match="predictions changed"):
        _prepare(tmp_path, cfg, starts, None)
    cfg.run.replicas = 4
    with pytest.raises(ValueError, match="start configuration"):
        _check_starts(tmp_path, cfg, complete=True)
    cfg.ensemble.models = 1
    with pytest.raises(ValueError, match="starting models"):
        _check_starts(tmp_path, cfg, complete=True)
