"""Report accuracy of a frozen selection against controls from the same run.

Positive differences mean lower error in the five published structures.
The forward flag compares means for this case only. It cannot promote a method.
"""

import argparse
import json
import math
from pathlib import Path

from fmeta.config import normalize_evaluation_ligand


def _check_match(summary, evaluation, controls):
    if summary["task"] != controls["task"] or summary["task"] not in ("apo-to-holo", "holo-to-apo"):
        raise ValueError("expected the same directional task")
    if not evaluation["target_sha256"] or evaluation["target_sha256"] != controls.get("target_sha256"):
        raise ValueError("target hashes differ")
    if normalize_evaluation_ligand(evaluation["evaluation_ligand"]) != normalize_evaluation_ligand(
            controls["evaluation_ligand"]):
        raise ValueError("evaluation ligand selectors differ")

    starts = summary["starts"]
    expected = {}
    for row in summary["replicas"]:
        i = row["start"]
        if not 0 <= i < len(starts):
            raise ValueError("unknown starting model")
        expected[i, row["replica"]] = (starts[i]["structure_id"], starts[i]["state_sha256"],
                                      row["total"], summary["backend"])
    actual = {(r["start"], r["replica"]): (r["structure_id"], r["state_sha256"], r["frames"], r["backend"])
              for r in controls["replicas"]}
    if (not expected or len(expected) != len(summary["replicas"]) or len(actual) != len(controls["replicas"])
            or {i for i, _ in expected} != set(range(len(starts))) or expected != actual):
        raise ValueError("models, equilibrated states, replica identities, frame counts or backends differ")

    if len(summary["structures"]) != 5 or evaluation["averages"]["selected"]["n"] != 5:
        raise ValueError("expected five evaluated structures")
    for rank, (row, scored) in enumerate(zip(summary["structures"], evaluation["structures"], strict=True), 1):
        if (row["rank"] != rank or (row["start"], row["replica"]) not in expected
                or any(row[key] != scored[key] for key in ("rank", "start", "pdb"))):
            raise ValueError("evaluation does not match the published structures")


def compare(root: Path, selection=None):
    """Read only the two JSON summaries, without rescoring or selecting frames."""
    if selection is not None and (not selection or Path(selection).name != selection or selection == ".."):
        raise ValueError("selection must be the name of a subdirectory of selections")
    output = Path("structures") if selection is None else Path("selections") / selection
    summary = json.loads((root / output / "summary.json").read_text())
    report = root / output / "controls.json"
    if selection is None or not report.is_file():
        report = root / "controls/summary.json"
    controls = json.loads(report.read_text())
    if "evaluation" not in summary:
        raise ValueError("the selection needs an explicit --evaluate target before comparison")
    evaluation = summary["evaluation"]
    _check_match(summary, evaluation, controls)
    averages = evaluation["averages"]
    metrics = {}
    result = dict(task=summary["task"], output=str(output), target_sha256=evaluation["target_sha256"],
                  evaluation_ligand=evaluation["evaluation_ligand"], reliability=summary["reliability"],
                  warnings=summary["warnings"] + evaluation["warnings"], metrics=metrics)
    forward = summary["task"] == "apo-to-holo"
    fields = {"ca_rmsd_nm": "mean_ca_nm", "pocket_ca_rmsd_nm": "mean_pocket_nm"}
    if forward:
        if evaluation["pocket_source"] != "experimental_ligand":
            raise ValueError("the forward comparison requires an experimental ligand")
        if averages["boltz"]["n"] != len(summary["starts"]):
            raise ValueError("expected one raw Boltz prediction per start")
        fields["ligand_rmsd_nm"] = None
    else:
        result["stages"] = evaluation["stages"]

    for key, stage_field in fields.items():
        selected = averages["selected"][key]
        references = {"md": controls["mean"]["md"]["target_" + key]}
        if forward:
            references["boltz"] = averages["boltz"][key]
        else:
            references["input"] = evaluation["input"][key]
            uniform = result["stages"]["uniform_five"]
            if uniform is not None:
                references["uniform_five"] = uniform[stage_field]
        if any(v is None or not math.isfinite(v) or v < 0 for v in (selected, *references.values())):
            raise ValueError(f"invalid RMSD for {key}")
        metrics[key] = dict(selected=selected, **references)
        for name, value in references.items():
            metrics[key][name + "_minus_selected"] = value - selected
        if not forward and "uniform_five" not in references:
            metrics[key].update(uniform_five=None, uniform_five_minus_selected=None)
    if forward:
        result["improves_both"] = all(m["selected"] < min(m["md"], m["boltz"]) for m in metrics.values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="work directory containing structures/ and controls/")
    parser.add_argument("--selection", help="use selections/NAME instead of structures/", metavar="NAME")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.root, args.selection), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(f"incomplete or incompatible summaries: {exc}")
