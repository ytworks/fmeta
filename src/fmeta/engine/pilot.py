"""An unbiased control from the equilibrated state, before any production hills."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import openmm as mm
import openmm.unit as unit

from ..analysis.conformations import assemble_chains, image_links
from ..funnel.geometry import compute_cvs
from ..system.alignment import superposition
from ..system.imaging import _wrap
from .equilibration import model_seed
from .pocket import pocket_from_dict
from .unbiased import simulate


def adapt(settings, values, *, adapt_height=True):
    """Limit initial forcing, avoid a narrow kernel on an unresolved pilot signal.

    One observed SD per hill width, bounded around the configured scale. A short
    pilot cannot measure the full range. A poorly resolved CV gets smaller hills.
    These heuristics are proposals for sampling, not a variance estimator for the PMF.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all() or len(values) < 2:
        raise ValueError("pilot calibration needs at least two finite CV samples")
    widths = np.array([settings.sigma_s, settings.sigma_rho])
    spread = values.std(axis=0, ddof=1)
    a, b = np.clip(spread, widths * 0.5, widths * 2.0)
    scale = float(np.clip(np.min(spread / widths), 0.25, 1.0))
    height = min(settings.height, 0.2 * settings.kT) * scale if adapt_height else settings.height
    return replace(settings, sigma_s=float(a), sigma_rho=float(b), height=height)


def _calibrate(config, values):
    if not config.ensemble.adapt_bias:
        return config.metad
    return adapt(config.metad, values, adapt_height=config.ensemble.adapt_height)


def _key(config, meta, initial):
    return dict(structure_id=meta["structure_id"], state_sha256=hashlib.sha256(initial).hexdigest(),
                pilot_ps=config.ensemble.pilot_ps, adapt_bias=config.ensemble.adapt_bias,
                adapt_height=config.ensemble.adapt_height)


def _settings(config):
    seed = model_seed(config.run.seed, config.ensemble)
    return dict(seed=(seed + 97531) % 2147483646 + 1 if seed else 0,
                requested_bias=config.metad.to_dict(), pace_ps=config.metad.pace * config.run.timestep_fs / 1000)


def calibrated(workdir, config, meta, initial):
    """Recompute all parameters from the original settings and the recorded pilot."""
    if config.ensemble is None:
        return config.metad
    path = workdir / "equil" / "pilot.json"
    record = json.loads(path.read_text())
    # Existing pilots always scaled both widths and height when adaptive.
    if {"adapt_height": True, **record["source"]} != _key(config, meta, initial):
        raise ValueError("pilot belongs to another system or equilibration")
    if "adapt_height" in record["source"] and any(record.get(k) != v for k, v in _settings(config).items()):
        raise ValueError("inconsistent pilot seed, requested bias or interval")
    bias = _calibrate(config, record["cvs"])
    if bias.to_dict() != record["bias"]:
        raise ValueError("inconsistent pilot calibration")
    return bias


def run_pilot(workdir, config, prepared, initial, device):
    meta = prepared.meta
    path = workdir / "equil" / "pilot.json"
    if path.exists():
        calibrated(workdir, config, meta, initial)
        return
    if any(workdir.glob("rep*/run.yaml")):
        raise ValueError("cannot recalibrate a system with recorded production")
    state = mm.XmlSerializer.deserialize(initial.decode())
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    links = image_links(prepared)
    reference = assemble_chains(xyz, box, links)
    indices = meta["fit_atoms"]
    site = np.isin(indices, meta["pocket_atoms"])
    if not site.any():
        raise ValueError("the input reference must cover at least one pocket Cα for the pilot")
    values, drift = [], []
    pocket = pocket_from_dict(meta["pocket"]) if prepared.funnel is None else None
    settings = _settings(config)
    for coords, lattice, _backend in simulate(prepared, config, reference, box, config.ensemble.pilot_ps,
                                              settings["seed"], device, samples=100):
        coords = assemble_chains(coords, lattice, links)
        if pocket is not None:
            values.append(pocket.evaluate(coords, lattice))
        else:
            # Without the funnel wall, ligand and protein can cross the box independently.
            ligand = prepared.selection.ligand
            delta = (coords[ligand].mean(0) - coords[indices][site].mean(0))[None, :]
            coords[ligand] += (_wrap(delta, lattice) - delta)[0]
            values.append(compute_cvs(prepared.funnel, coords))
        rot, trans, rmsd = superposition(coords[indices], reference[indices])
        diff = (coords[indices] @ rot.T + trans - reference[indices])[site]
        drift.append([rmsd, float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))])
    cfg = _calibrate(config, values)
    record = dict(source=_key(config, meta, initial), **settings, backend=_backend, cvs=values,
                  bias=cfg.to_dict(), global_and_pocket_drift_nm=drift)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
