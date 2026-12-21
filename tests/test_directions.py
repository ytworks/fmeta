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
          "--msa", "seq.a3m", "--ligand-smiles", "C"])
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
    assert len(calls) == 2
