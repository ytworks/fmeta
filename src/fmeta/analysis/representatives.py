"""Reweight independent WT-MetaD trajectories and represent them by observed structures."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from ..engine.grid import BiasGrid, BiasSettings
from ..engine.pocket import pocket_from_dict
from ..engine.runner import load_run_metadata
from ..engine.samples import read_samples


def _log_weight(values, bias, settings):
    """Tiwary & Parrinello (doi:10.1021/jp504920s), with F ≈ -gamma V/(gamma-1).

    Integrate over the actual nonperiodic grid with the trapezoidal rule. The grid
    cell area cancels. The CV density already includes any radial degeneracy.
    """
    peak = values.max()
    z = (values - peak) / settings.delta_kT

    def integral(exponent):
        terms = np.exp(exponent)
        terms[[0, -1], :] *= 0.5
        terms[:, [0, -1]] *= 0.5
        return terms.sum()

    # Subtract a common offset first, including from the logged pre-deposition bias.
    return (bias - peak) / settings.kT + math.log(integral(z) / integral(settings.bias_factor * z))


def _history(directory, run, settings, n_hills, n_frames):
    """Match hill centers, heights and saved frame records to pre-deposition COLVAR rows."""
    options = run["settings"]
    pace, dt = settings.pace, run["timestep_ps"]
    col_stride = options.get("colvar_stride") or pace
    if col_stride <= 0 or pace % col_stride:
        raise ValueError(f"{directory}: invalid COLVAR stride")
    per_hill = pace // col_stride
    hills = np.loadtxt(directory / "HILLS", ndmin=2)
    col = np.loadtxt(directory / "COLVAR", ndmin=2)
    if (hills.shape != (n_hills, 7) or col.shape != (n_hills * per_hill, 5)
            or not np.isfinite(hills).all() or not np.isfinite(col).all()
            or np.any(hills[:, 5] <= 0) or np.any(col[:, 4] < 0)):
        raise ValueError(f"{directory}: invalid HILLS or COLVAR records, check the checkpoint")

    def check(a, b, label, atol=6e-9, rtol=0.0):
        if not np.allclose(a, b, atol=atol, rtol=rtol):
            raise ValueError(f"{directory}: inconsistent {label}")

    check(col[:, 0], np.arange(1, len(col) + 1) * dt * col_stride, "COLVAR times", atol=6e-7)
    dep = col[per_hill - 1::per_hill]
    check(hills[:, 0], dep[:, 0], "HILLS times")
    check(hills[:, 1:3], dep[:, 1:3], "HILLS centers", rtol=1e-9)
    check(hills[:, 3:5], [settings.sigma_s, settings.sigma_rho], "HILLS widths", atol=0, rtol=1e-9)
    check(hills[:, 6], settings.bias_factor, "HILLS bias factor", atol=0, rtol=1e-9)
    # The PLUMED-style HILLS file contains gamma/(gamma-1) times the deposited height.
    hills[:, 5] /= settings.fes_scale
    implied = settings.delta_kT * (math.log(settings.height) - np.log(hills[:, 5]))
    check(implied, dep[:, 3], "WT height and COLVAR bias", atol=6e-9 + settings.delta_kT * 1e-11)

    pocket = "pocket" in run
    if pocket and np.any(col[:, 4]):
        raise ValueError(f"{directory}: a ligand-free pocket cannot have a funnel wall")
    fields = pocket_from_dict(run["pocket"]).fields if pocket else None
    samples = np.array(list(read_samples(directory, n_frames, pocket=pocket, fields=fields)))
    at = np.arange(options["trajectory_hills"] - 1, n_hills, options["trajectory_hills"])
    check(samples[:, 1], (at + 1) * pace, "frame steps")
    check(samples[:, 2], dep[at, 0], "frame times", atol=6e-7)
    check(samples[:, 4:6], dep[at, 1:3], "frame CVs")
    check(samples[:, 6], dep[at, 4], "frame walls")
    return hills, at, dep[at, 3]


def _sliced(grid, settings, hills, at, mask, start_ps, end_ps):
    """Fit MBAR separately within each window on its in-grid snapshots, before bound-state filtering."""
    from . import MAX_SLICES, SLICE_PS
    from .fes import sliced_log_weights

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
        reduced.append(work.interpolate(s, rho) / settings.kT)
        first = stop
    try:
        result[mask] = sliced_log_weights(np.asarray(reduced), counts)
    except ArithmeticError as error:
        raise ValueError(f"MBAR failed for ({start_ps}, {end_ps}] ps: {error}") from error
    if not np.isfinite(result[mask]).all():
        raise ValueError("nonfinite MBAR weights")
    return result


def log_weights(directory: Path, n_frames: int, *, coverage: dict | None = None,
                estimator="tp", split=False) -> np.ndarray:
    """Return (V(t)-c(t))/RT, one value per DCD frame of a single WT replica.

    This corrects the metadynamics bias only. The caller chooses the time window
    and conditional ensemble (e.g. bound with zero wall energy), then normalizes.
    The estimator assumes a slowly varying bias and sufficient CV coverage.
    Excursions beyond the grid have log weight -inf. With split=True return
    columns for the full, first and second half, fitting each MBAR window separately.
    """
    directory = Path(directory)
    run = load_run_metadata(directory)
    options = run["settings"]
    stride = options["trajectory_hills"]
    settings = BiasSettings(**run["bias"])
    dt = run["timestep_ps"]
    if (options.get("walker_dirs") or settings.bias_factor is None or n_frames < 1 or stride < 1
            or dt <= 0 or not np.isfinite([dt, settings.height, settings.kT, settings.delta_kT]).all()):
        raise ValueError(f"{directory}: expected an independent well-tempered trajectory with saved frames")
    with zipfile.ZipFile(directory / "checkpoint.zip") as archive:
        meta = json.loads(archive.read("meta.json"))
        with archive.open("bias.npy") as fh:
            saved = np.load(fh, allow_pickle=False)
    grid = BiasGrid(**run["grid"])
    n_hills = meta["n_hills"]
    if (n_hills // stride != n_frames or meta["n_frames"] != n_frames or meta["step"] != n_hills * settings.pace
            or not math.isclose(meta["time_ps"], meta["step"] * dt)
            or saved.shape != grid.values.shape or not np.isfinite(saved).all()
            or not np.isfinite([grid.s_min, grid.s_max, grid.rho_max]).all()
            or grid.s_max <= grid.s_min or grid.rho_max <= 0
            or (grid.sigma_s, grid.sigma_rho) != (settings.sigma_s, settings.sigma_rho)):
        raise ValueError(f"{directory}: inconsistent checkpoint or bias grid")
    hills, at, bias = _history(directory, run, settings, n_hills, n_frames)
    result = np.zeros(n_frames)
    start = 0
    for i, stop in enumerate(at if estimator == "tp" else ()):
        # The contemporaneous hill has not acted on these coordinates yet.
        grid.add_hills(hills[start:stop, 1], hills[start:stop, 2], hills[start:stop, 5])
        result[i] = _log_weight(grid.values, bias[i], settings)
        start = stop
    # The checkpoint includes that last hill and possibly further unsaved steps.
    grid.add_hills(hills[start:, 1], hills[start:, 2], hills[start:, 5])
    error = np.max(np.abs(saved - grid.values))
    if not np.isfinite(result).all() or not error <= 1e-6 * max(1.0, np.abs(saved).max()):
        raise ValueError(f"{directory}: invalid weights or HILLS replay differs from checkpoint")
    s, rho = hills[:, 1], hills[:, 2]
    outside = (s < grid.s_min) | (s > grid.s_max) | (rho < 0) | (rho > grid.rho_max)
    if coverage is not None:
        coverage.update(outside_grid_hills=int(outside.sum()), outside_grid_frames=int(outside[at].sum()))
    if estimator not in ("tp", "mbar"):
        raise ValueError("expected tp or mbar estimator")
    end = hills[at[-1], 0]
    half = hills[at[n_frames // 2 - 1], 0] if n_frames > 1 else 0.
    windows = [(0., end), (0., half), (half, end)]
    columns = []
    for lo, hi in (windows if split else windows[:1]):
        mask = ~outside[at] & (hills[at, 0] > lo) & (hills[at, 0] <= hi)
        columns.append(_sliced(grid, settings, hills, at, mask, lo, hi) if estimator == "mbar"
                       else np.where(mask, result, -np.inf))
    return np.column_stack(columns) if split else columns[0]


def _observations(x, w):
    x, w = np.asarray(x), np.asarray(w, dtype=float)
    if (x.ndim != 2 or not x.shape[1] or w.shape != (len(x),) or not np.isfinite(x).all()
            or not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0)):
        raise ValueError("expected finite feature rows and nonnegative weights with positive total mass")
    w = w / w.max()
    return x, w / w.sum()


def _distances(x, rows, centers):
    # Keep a block of features and the rectangular distance table in memory.
    distances = np.empty((len(rows), len(centers)))
    y = x[centers]
    for start in range(0, len(rows), 1024):
        block = slice(start, start + 1024)
        cdist(x[rows[block]], y, out=distances[block])
    if not np.isfinite(distances).all():
        raise ValueError("nonfinite feature distances")
    return distances


def _assign(distances, centers):
    labels = distances.argmin(axis=1)
    # Coincident medoids each represent their own frame, even for exact ties.
    labels[centers] = np.arange(len(centers))
    return labels


def medoids(x, w, k: int) -> np.ndarray:
    """Deterministic weighted k-medoids for Euclidean feature rows, returned by decreasing mass.

    Greedy initialization and alternating updates minimize mean nearest distance
    locally. For long trajectories restrict candidate *centers* to evenly spaced
    quantiles of cumulative weight. All positive-weight frames score every choice.
    """
    x, w = _observations(x, w)
    support = np.flatnonzero(w)
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(support):
        raise ValueError("need at least k positive-weight frames and k >= 1")
    weights = w[support]
    # Budget ~64 MiB for the table, with at least k columns. Use every candidate
    # on small inputs. Repeated quantiles can map to the same high-weight frame.
    limit = max(k, min(512, 8_000_000 // len(support)))
    if len(support) <= limit:
        candidates = np.arange(len(support))
    else:
        cumulative = np.cumsum(weights)
        cumulative[-1] = 1.0
        candidates = np.unique(np.searchsorted(cumulative, (np.arange(limit) + 0.5) / limit))
        if len(candidates) < k:
            candidates = np.union1d(candidates, np.argsort(-weights, kind="stable")[:k])
    distances = _distances(x, support, support[candidates])
    centers = np.empty(k, dtype=int)
    nearest = np.full(len(weights), np.inf)
    for j in range(k):
        cost = np.einsum("i,ij->j", weights, np.minimum(distances, nearest[:, None]))
        cost[centers[:j]] = np.inf
        chosen = np.argmin(cost)
        if nearest[candidates[chosen]] == 0 and np.any(nearest):
            # Regular quantiles can miss whole states in a periodic sequence.
            # Replace a redundant candidate by a frame the current medoids miss.
            farthest = nearest.argmax()
            if farthest in candidates:
                chosen = np.flatnonzero(candidates == farthest)[0]
            else:
                candidates[chosen] = farthest
                distances[:, chosen] = _distances(x, support, [support[farthest]])[:, 0]
        centers[j] = chosen
        nearest = np.minimum(nearest, distances[:, chosen])

    for _ in range(30):
        labels = _assign(distances[:, centers], candidates[centers])
        previous = centers.copy()
        for j in range(k):
            members = np.flatnonzero(labels == j)
            choices = np.flatnonzero(labels[candidates] == j)
            cost = np.einsum("i,ij->j", weights[members], distances[np.ix_(members, choices)])
            centers[j] = choices[np.argmin(cost)]
        if np.array_equal(centers, previous):
            break
    labels = _assign(distances[:, centers], candidates[centers])
    order = np.argsort(-np.bincount(labels, weights), kind="stable")
    return support[candidates[centers[order]]]


def diagnostics(x, w, indices, replica_ids, late_mask, *, window_weights=None) -> dict:
    """Check population stability at fixed medoids. Supply weights for *both* time windows.

    Window masses average per-replica distributions, so a replica with more eligible
    frames in a window does not get more votes. A missing window yields None. Kish
    effective sample sizes measure weight concentration and ignore autocorrelation.
    """
    x, w = _observations(x, w)
    indices = np.asarray(indices)
    replica_ids, late = np.asarray(replica_ids), np.asarray(late_mask)
    if (indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)
            or len(np.unique(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= len(w))):
        raise ValueError("expected distinct frame indices")
    if (late.shape != w.shape or late.dtype != bool or replica_ids.shape != w.shape
            or not np.issubdtype(replica_ids.dtype, np.integer)):
        raise ValueError("expected an integer replica ID and boolean time mask per frame")

    distances = _distances(x, np.arange(len(w)), indices)
    labels = _assign(distances, indices)
    n = len(indices)
    mass = np.bincount(labels, w, minlength=n)
    replicas, inverse = np.unique(replica_ids, return_inverse=True)
    ids = inverse * n + labels

    def by_replica(values):
        totals = np.bincount(ids, values, minlength=n * len(replicas)).reshape(-1, n)
        total = totals.sum(axis=1, keepdims=True)
        return np.divide(totals, total, out=np.zeros_like(totals), where=total > 0)

    def window(mask, index):
        if window_weights is not None:
            weights = window_weights[index]
            if weights is None or not by_replica(weights).sum(axis=1).all():
                return None
            return np.bincount(labels, weights, minlength=n).tolist()
        per_replica = by_replica(w * mask)
        return per_replica.mean(axis=0).tolist() if per_replica.sum(axis=1).all() else None

    per_replica = by_replica(w)
    represented = per_replica.sum(axis=1) > 0
    support = np.count_nonzero(per_replica, axis=0)
    rep_tv = np.abs(per_replica[represented] - mass).sum(axis=1) / 2
    early_mass, late_mass = window(~late, 0), window(late, 1)
    warnings = []
    tv = None
    if early_mass is None or late_mass is None:
        warnings.append("At least one replica has no weight in one time window.")
    else:
        tv = float(np.abs(np.subtract(early_mass, late_mass)).sum() / 2)
        if tv > 0.25:
            warnings.append("More than a quarter of the mass shifts between time windows.")
    if represented.sum() < 2:
        warnings.append("Fewer than two replicas contribute.")
    if rep_tv.max() > 0.25:
        warnings.append("A replica differs from the pooled distribution by more than 0.25 in total variation.")
    if (support < 2).any():
        warnings.append("Some representatives have support from fewer than two replicas.")
    ess = float(1 / np.square(w).sum())
    if ess < n:
        warnings.append("The Kish effective sample size is below the number of medoids.")
    if len(np.unique(x[indices], axis=0)) < n:
        warnings.append("Some representative frames have identical features.")
    return dict(mass=mass.tolist(), ess=ess, max_weight=float(w.max()),
                mean_nearest=float(w @ distances.min(axis=1)),
                replica_ids=replicas.tolist(), replica_mass=per_replica.tolist(),
                replica_support=support.tolist(), max_replica_tv=float(rep_tv.max()),
                early_mass=early_mass, late_mass=late_mass, early_late_tv=tv, warnings=warnings)
