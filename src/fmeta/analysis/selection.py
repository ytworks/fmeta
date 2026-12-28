"""Analysis-only choices for independent trajectories. No target is accepted here."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.stats import rankdata

from .representatives import medoids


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
    def experimental(self):
        return self != Selection()

    @property
    def output(self):
        if not self.experimental:
            return Path("structures")
        name = "-".join((self.window, self.estimator, self.mixing, self.shortlist, self.selector))
        return Path("selections") / name


def weights(logs, ids, mixing):
    """Mix conditional per-replica distributions. A missing window has no weight vector."""
    valid = np.isfinite(logs)
    if not valid.any():
        return None
    w = np.zeros(len(logs))
    for replica in np.unique(ids[valid]):
        keep = valid & (ids == replica)
        local = softmax(logs[keep])
        w[keep] = local if mixing == "equal" else local / (local @ local)
    return w / w.sum()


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


def stage_scores(scores, eligible, window, candidates, passed, chosen):
    """Measure loss at each step only after freezing the selected frames.

    Indices refer to the concatenated saved trajectories. Expected mean of a
    uniform subset without replacement is the mean of the passing pool.
    """
    global_nm, pocket_nm = (np.asarray(scores[key]) for key in ("ca_rmsd_nm", "pocket_ca_rmsd_nm"))
    baseline = scores["baseline"]
    better = (global_nm < baseline["ca_rmsd_nm"]) & (pocket_nm < baseline["pocket_ca_rmsd_nm"])
    closer = (global_nm < scores["input_ca_rmsd_nm"]) & (pocket_nm < scores["input_pocket_ca_rmsd_nm"])

    def stats(indices):
        if not len(indices):
            return {"count": 0}
        return dict(count=len(indices), mean_ca_nm=float(global_nm[indices].mean()),
                    mean_pocket_nm=float(pocket_nm[indices].mean()), best_ca_nm=float(global_nm[indices].min()),
                    best_pocket_nm=float(pocket_nm[indices].min()), improved=int(better[indices].sum()),
                    closer_to_target=int(closer[indices].sum()))

    passing = candidates[np.asarray(passed, dtype=bool)]
    result = dict(saved=stats(np.arange(len(global_nm))), eligible=stats(eligible), window=stats(window),
                  candidates=stats(candidates), passing=stats(passing), selected=stats(chosen))
    result["uniform_five"] = None
    if len(passing) >= 5:
        result["uniform_five"] = {key: result["passing"][key] for key in ("mean_ca_nm", "mean_pocket_nm")}
    return result
