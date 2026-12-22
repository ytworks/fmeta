"""Predicted contacts and metal retention in the final, solvated atom order."""

from dataclasses import replace

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pytest

from fmeta.config import Config, EnsembleSettings
from fmeta.engine.equilibration import _add_position_restraints, _clone
from fmeta.system.builder import Prepared
from fmeta.system.inputs import read_ligand, read_structure
from fmeta.system.selection import classify
from fmeta.system.structure import _site, checked_meta
from fmeta.testing.toy import make_toy
from fmeta.workflow import load_prepared, prepare_stage


@pytest.mark.parametrize("k", [0.0, 175.0])
def test_toy_contact_is_flat_inside_tolerance_and_released_with_positions(k):
    toy = make_toy(well_depth=0.0)
    prepared = Prepared(toy.topology, toy.system, toy.positions, toy.funnel, classify(toy.topology, [0]),
                        None, toy.restraint_group, False)
    prepared.meta = dict(predicted_contacts=[[1, 0, toy.site_s]],
                         spec=dict(ensemble=dict(contact_k=k, contact_tolerance_nm=0.1)))
    system = _clone(toy.system)
    _add_position_restraints(system, prepared, k=0.0)  # isolate the contact
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    for step in (-0.2, 0.05, 0.25):
        xyz = toy.positions.copy()
        xyz[0, 2] += step
        context.setPositions(xyz)
        stretch = max(0.0, step - 0.1)
        for scale in (1.0, 0.2, 0.0):
            context.setParameter("fm_posres_scale", scale)
            state = context.getState(getEnergy=True, getForces=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            assert energy == pytest.approx(0.5 * scale * k * stretch**2)
            assert force[0, 2] == pytest.approx(-scale * k * stretch)
            assert force[1, 2] == pytest.approx(scale * k * stretch)


def test_one_predicted_contact_per_residue_in_the_final_topology(prepared):
    site = _site(prepared, None, None, EnsembleSettings())
    atoms = list(prepared.topology.atoms())
    contacts = site["predicted_contacts"]
    residues = {atoms[i].residue for i in site["pocket_atoms"]}
    assert len(contacts) == len(residues) > 0
    ligand = prepared.selection.heavy_atoms("ligand")
    xyz = prepared.positions
    for i, j, distance in contacts:
        residue = atoms[i].residue
        residues.remove(residue)
        heavy = [a.index for a in residue.atoms() if a.element.symbol != "H"]
        reference = np.linalg.norm(xyz[heavy, None] - xyz[ligand], axis=-1).min()
        assert j in ligand and i in heavy
        assert np.linalg.norm(xyz[i] - xyz[j]) == pytest.approx(distance)
        assert distance == pytest.approx(reference)
    assert "predicted_contacts" not in _site(prepared, None, None)


def test_after_ligand_removal_structural_metals_and_manual_ions_survive_solvation(inputs, tmp_path):
    topology, xyz = read_structure(inputs[0])
    model = app.Modeller(topology, xyz * unit.nanometer)
    ligand, coords = read_ligand(inputs[1], "BNZ")
    model.add(ligand, coords * unit.nanometer)
    ions = app.Topology()
    chain = ions.addChain("M")
    for symbol in ("Ca", "Na", "Cl"):
        ions.addAtom(symbol, app.Element.getBySymbol(symbol), ions.addResidue(symbol.upper(), chain))
    coords = np.array([xyz.min(axis=0), xyz.max(axis=0), xyz.min(axis=0) + [0.5, 0, 0]])
    model.add(ions, coords * unit.nanometer)
    holo = tmp_path / "holo.pdb"
    with holo.open("w") as handle:
        app.PDBFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    config = Config.from_dict(dict(
        task="holo-to-apo", input=dict(complex=str(holo), ligand_resname="BNZ", ligand_chain="L"),
        ensemble=dict(keep_metals=True, pocket_cv="contacts-water"), run=dict(platform="CPU"),
        system=dict(keep_hetero=["NA"], fix_protein=False)))
    work = tmp_path / "reverse"
    prepare_stage(config, work)
    prepared = load_prepared(work)
    atoms = list(prepared.topology.atoms())
    kept = [atoms[i].element.symbol for i in prepared.selection.kept]
    assert kept == ["Ca", "Na"] and config.system.keep_hetero == ["NA"]
    assert not prepared.selection.ligand.size and "predicted_contacts" not in prepared.meta
    cv = prepared.meta["pocket"]
    assert cv["kind"] == "contacts-water" and cv["water_oxygens"]
    assert cv["water_oxygens"] == prepared.selection.heavy_atoms("water").tolist()
    # Changing a held-out evaluation path leaves the preparation reusable.
    config.evaluation = str(tmp_path / "unavailable.pdb")
    assert checked_meta(work / "prepared", config, check_inputs=True) == prepared.meta
    config.ensemble = replace(config.ensemble, keep_metals=False)
    with pytest.raises(ValueError, match="inputs or prepared system changed"):
        checked_meta(work / "prepared", config)
