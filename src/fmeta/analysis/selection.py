"""Mix independent trajectories and score the frozen selection."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax


def weights(logs, ids):
    """Mix conditional per-replica distributions equally. A missing window has no weight vector."""
    valid = np.isfinite(logs)
    if not valid.any():
        return None
    w = np.zeros(len(logs))
    for replica in np.unique(ids[valid]):
        keep = valid & (ids == replica)
        w[keep] = softmax(logs[keep])
    return w / w.sum()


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
