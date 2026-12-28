"""Experimental selection methods for replay of fixed production trajectories."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from fmeta.analysis import MAX_SLICES, SLICE_PS, fes
from fmeta.analysis.representatives import _replay, medoids
from fmeta.analysis.selection import weights as equal_weights
from fmeta.engine.bias import spline_coefficients


@dataclass(frozen=True)
class Selection:
    window: str = "auto"
    estimator: str = "tp"
    mixing: str = "equal"
    shortlist: str = "wt"
    selector: str = "wt"

    def validate(self, config):
        if not config.ensemble:
            raise ValueError("selection options require an ensemble")
        for field, choices in (("window", ("auto", "full", "second_half")), ("estimator", ("tp", "mbar")),
                               ("mixing", ("equal", "ess")), ("shortlist", ("wt", "opening")),
                               ("selector", ("wt", "crosswt"))):
            if getattr(self, field) not in choices:
                raise ValueError(f"invalid {field}: choose from {choices}")
        if self.shortlist == "opening" and (config.task != "holo-to-apo"
                                            or config.ensemble.pocket_cv != "contacts-water"
                                            or config.ensemble.candidates != 10):
            raise ValueError("opening requires holo-to-apo with contacts-water and 10 candidates")
        if self.selector == "crosswt" and config.ensemble.candidates > 10:
            raise ValueError("exact crossWT comparison supports up to 10 candidates")

    @property
    def output(self):
        name = "-".join((self.window, self.estimator, self.mixing, self.shortlist, self.selector))
        return Path("selections") / name


def weights(logs, ids, mixing):
    """Rescale each represented trajectory's equal share by its conditional Kish ESS."""
    w = equal_weights(logs, ids)
    if mixing == "equal" or w is None:
        return w
    if mixing != "ess":
        raise ValueError("expected equal or ess mixing")
    for replica in np.unique(ids[w > 0]):
        keep = ids == replica
        local = w[keep]
        w[keep] = local / (local @ local)
    return w / w.sum()


def _bicubic(grid, s, rho):
    """Evaluate the force's natural cubic B-spline at paired CVs on the clamped grid."""
    x = (s - grid.s_min) * (grid.n_s - 1) / (grid.s_max - grid.s_min)
    y = rho * (grid.n_rho - 1) / grid.rho_max
    # Coefficient k + 1 corresponds to grid node k. Use the force's end conditions.
    coordinates = [np.clip(y, 0, grid.n_rho - 1) + 1, np.clip(x, 0, grid.n_s - 1) + 1]
    return map_coordinates(spline_coefficients(grid.values), coordinates, order=3, prefilter=False)


def _sliced(grid, settings, hills, at, mask, start_ps, end_ps):
    """Fit MBAR separately within each window on its in-grid snapshots, before bound-state filtering."""
    result = np.full(len(at), -np.inf)
    if not mask.any():
        return result
    count = min(MAX_SLICES, max(1, math.ceil((end_ps - start_ps) / SLICE_PS)))
    edges = np.linspace(start_ps, end_ps, count + 1)
    times, s, rho = hills[at[mask], :3].T
    indices = np.clip(np.searchsorted(edges, times, side="left") - 1, 0, count - 1)
    occupied, counts = np.unique(indices, return_counts=True)
    midpoints = (edges[occupied] + edges[occupied + 1]) / 2
    work = grid.empty_copy()
    reduced = []
    first = 0
    # Each midpoint includes *all* earlier deposits, even those outside the analysis window.
    for stop in np.searchsorted(hills[:, 0], midpoints, side="left"):
        work.add_hills(hills[first:stop, 1], hills[first:stop, 2], hills[first:stop, 5])
        reduced.append(_bicubic(work, s, rho) / settings.kT)
        first = stop
    try:
        result[mask] = fes.sliced_log_weights(np.asarray(reduced), counts)
    except ArithmeticError as error:
        raise ValueError(f"MBAR failed for ({start_ps}, {end_ps}] ps: {error}") from error
    if not np.isfinite(result[mask]).all():
        raise ValueError("nonfinite MBAR weights")
    return result


def mbar_logs(frames, window):
    """Fit only the requested window per trajectory, conditioning on eligible frames afterwards."""
    if window not in ("full", "second_half"):
        raise ValueError("resolve the MBAR window to full or second_half before fitting")
    result = np.full(len(frames), -np.inf)
    by_file = defaultdict(list)
    for i, frame in enumerate(frames):
        if window == "full" or frame.sample.frame > frame.count // 2:
            by_file[frame.directory].append(i)
    for directory, indices in by_file.items():
        count = frames[indices[0]].count
        grid, settings, hills, at, mask = _replay(directory, count)
        first = count // 2 if window == "second_half" else 0
        mask[:first] = False
        start = hills[at[first - 1], 0] if first else 0.
        try:
            logs = _sliced(grid, settings, hills, at, mask, start, hills[at[-1], 0])
        except ValueError as exc:
            raise ValueError(f"{directory} ({window}): {exc}") from exc
        result[indices] = logs[[frames[i].sample.frame - 1 for i in indices]]
    return result


def opening_shortlist(x, w, ids, opening, contacts, hydration):
    """Preserve five WT centres and seek recurring open shapes in the best quartile."""
    support = np.flatnonzero(w)
    if len(support) < 10:
        raise ValueError("opening needs at least 10 positive-weight frames")
    chosen = medoids(x, w, 5).tolist()
    ranks = sum(rankdata(v[support]) for v in (opening, -contacts, hydration))
    top = support[np.argsort(-ranks, kind="stable")[:(len(ranks) + 3) // 4]]
    # Visit trajectories in order of their best eligible frame, avoiding a slot for a duplicate.
    for trajectory in dict.fromkeys(ids[top]):
        pool = top[(ids[top] == trajectory) & ~np.isin(top, chosen)]
        if pool.size:
            chosen.append(int(pool[medoids(x[pool], w[pool], 1)[0]]))
        if len(chosen) == 10:
            break
    if len(chosen) < 10:
        chosen.extend(int(i) for i in medoids(x, w, 10) if i not in chosen)
    return np.asarray(chosen[:10])


def cross_selection(x, w, ids, candidates, passed):
    """Exact five-member coverage by representatives from other independent trajectories."""
    eligible = np.flatnonzero(passed)
    if len(eligible) < 5 or np.unique(ids[candidates[eligible]]).size < 2:
        return None
    distance = cdist(x, x[candidates])
    loss = np.where(ids[:, None] == ids[candidates], distance.max() + 0.1, distance)
    subset = min(combinations(eligible, 5), key=lambda s: w @ loss[:, s].min(axis=1))
    chosen = candidates[list(subset)]
    labels = distance[:, subset].argmin(axis=1)
    labels[chosen] = np.arange(5)
    mass = np.bincount(labels, w, minlength=5)
    return chosen[np.argsort(-mass, kind="stable")]
