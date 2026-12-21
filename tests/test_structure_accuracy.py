"""Post-selection accuracy on a regular tetrahedron with known distortions."""

import hashlib
import json

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from fmeta.analysis.structure_accuracy import evaluate
from fmeta.config import Config
from fmeta.funnel.validate import FunnelReport
from fmeta.system.builder import Prepared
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
