# Apo ↔ Holo accuracy and controls

Scope covers [#11](https://github.com/ytworks/fmeta/issues/11) and issues
#7–#10. The implementation follows [FM-D19](../design/structures.md).
The existing binding free-energy gates and thresholds stay in force.

## Decisions before running

- Structure accuracy is primary. For forward runs compare the arithmetic
  mean error of the five published structures to both the raw Boltz-2
  starts and the matched ordinary MD ensemble. Require lower global Cα,
  site Cα and ligand heavy-atom RMSDs against both for a positive result
  on that case. Report pose success at 2 Å, contact recall, each selected
  frame's own start, and the equilibrated baseline as well. A case-level
  positive result alone cannot promote a method.
- For reverse runs compare with the starting Holo, matched MD, the current
  WT selector, and uniform sampling from passing candidates. Report the
  best and mean errors at each stage, the number improving on the crystal
  separation in both metrics and the number closer to Apo than Holo.
- Score against original experimental coordinates. Freeze methods before
  the independent case. Report every system, failed run and exploratory
  verdict. Require replicated improvement on the large motions and the
  independent case, and inspect regression on the small-motion control,
  before proposing any default change. Keep failures and uncertainty visible.
  The cutoffs for TV, independent support and stability are unchanged.
- Control means are unfiltered, within replica then equally across replicas.
  A selected five versus a raw MD mean compares two output strategies. Also
  inspect raw MetaD versus raw MD to separate sampling from selection.
  A low RMSD for one of many available frames is only a sampling diagnostic.

## Inputs

Use the same common residues, chain names, alternate locations and charge
states as [the three-protein study](../../examples/structures/bidirectional.md).
Stage each monomer pair as `apo.pdb` and `holo.pdb`. Leave the original
ligand coordinates in the latter. Use `query.fasta` and a local `local.a3m`
with the query first. The reference endpoint enters only via evaluation.
The example commands use the separately stored `runs/structures/bidir3/inputs`
layout. Use a new work directory for each new dynamics plan.

| Directory | Apo / Holo | Holo selector | Forward SMILES |
|---|---|---|---|
| rbsb | 1URP A / 2DRI A | RIP:A:272 | `O[C@@H]1CO[C@@H](O)[C@H](O)[C@@H]1O` |
| gmpk | 9J8L A / 9JAC A, residues 2–193 | 5GP:A:201 | `C1=NC2=C(N1[C@H]3[C@@H]([C@@H]([C@H](O3)COP(=O)([O-])[O-])O)O)N=C(NC2=O)N` |
| lao | 2LAO A / 1LAH E renamed A | ORN:A:240 | `C(C[C@@H](C(=O)[O-])[NH3+])C[NH3+]` |
| trypsin | 2PTN A / 3PTB A | BEN:A:1 | `NC(=[NH2+])c1ccccc1` |

Use the [directional templates](../configuration.md#directional-inputs) with
these filenames, the listed SMILES and the corresponding reverse ligand.
Save as `forward.yaml` and `reverse.yaml` in each directory. Use
`ensemble: true`, five total replicas, 100 ns per replica and 100 ps between
frames. Use the same backend for every arm. Preserve the original seed-0
Boltz batch for the historical RbsB check. For prospective replicates record
explicit nonzero run and equilibration seeds in the YAML with each trial.
Archive the configurations, source file checksums and selection manifests.

Reserve XylF (3M9W A / 3MA0 A, XYP:A:400) for an independent test after
matching the observed sequence and preparing its own local MSA. Exclude
tags and unmatched termini. Keep the open ligand-bound 3M9X separate.
For membrane coverage use the [OPM 5MZJ example](../../examples/structures/README.md)
with Na retained for reverse production. A forward smoke test needs a
ligand-free OPM-oriented input, FASTA, local MSA and appropriate theophylline
SMILES. A ligand-stripped Holo reference cannot establish Apo accuracy.

## Product commands

Run the following from a clean revision in the official image with cached
Boltz assets. Repeat for every staged pair, changing the directory and
ligand selector together. The first two commands exercise the default
selection, including its automatic window and independent controls.

```bash
case_id=rbsb
ligand=RIP:A:272
inputs=runs/structures/bidir3/inputs/$case_id
out=runs/structures/accuracy/$case_id
scripts/in_docker.sh --offline --gpus 0,1 fmeta apo-to-holo "$inputs/forward.yaml" \
  --gpus all -o "$out/apo-to-holo" --controls md \
  --evaluate "$inputs/holo.pdb" --evaluate-ligand "$ligand"
scripts/in_docker.sh --offline --gpus 0,1 fmeta holo-to-apo "$inputs/reverse.yaml" \
  --gpus all -o "$out/holo-to-apo" --controls md --evaluate "$inputs/apo.pdb"
```

## Selection experiments

Use [selection_experiment.py](../../examples/structures/selection_experiment.py)
from the source checkout. Supply a completed ensemble with full solvated DCDs,
energy logs, HILLS, COLVAR, checkpoints, prepared systems and pilot states.
The script reads the saved sampling plan and never restarts production.
It ignores saved evaluation paths. Specify the target again when scoring.

| Script option | Behaviour |
|---|---|
| `--window` | `auto` prefers the second half. Explicit `full` and `second_half` never fall back. |
| `--estimator` | `tp` or `mbar`. MBAR solves only the requested interval. |
| `--mixing` | `equal` or `ess` for the selected interval. |
| `--shortlist` | `wt` or `opening`. Opening requires reverse contacts-water with ten candidates and ten weighted frames. |
| `--selector` | `wt` or `crosswt`. CrossWT needs at most ten candidates and five passes from at least two trajectories. |
| `--reselect` | Run missing stability checks. Without this flag, incomplete validation stops replay. |

The following Bash example uses the product work directories above. Supply
`--mode`, `--gpus` or `--per-gpu` with `--reselect` to change scheduling for
this invocation. An explicit multi-GPU list overrides a saved sequential
schedule. Follow the [MPS instructions](../gpu-runbook.md) for multiple jobs
per GPU. The first five options determine the output directory under
`selections/`, even with all default values. Product outputs in `structures/`
remain intact.

```bash
experiment=examples/structures/selection_experiment.py
for task in apo-to-holo holo-to-apo; do
  work="$out/$task"
  target=(--evaluate "$inputs/apo.pdb")
  if [ "$task" = apo-to-holo ]; then
    target=(--evaluate "$inputs/holo.pdb" --evaluate-ligand "$ligand")
  fi
  for window in full second_half; do
    run=(scripts/in_docker.sh --offline --gpus 0,1 python "$experiment" "$work"
         --window "$window" --reselect --gpus all "${target[@]}")
    "${run[@]}"
    "${run[@]}" --mixing ess
    "${run[@]}" --estimator mbar
    if [ "$task" = holo-to-apo ]; then
      "${run[@]}" --shortlist opening
    fi
    scripts/in_docker.sh --offline python "$experiment" "$work" \
      --window "$window" --selector crosswt "${target[@]}"
    scripts/in_docker.sh --offline python examples/structures/compare_accuracy.py \
      "$work" --selection "$window-tp-equal-wt-wt"
  done
done
```

Inspect `window`, `selection_diagnostics`, `replicas`, `validation`,
`comparison` and optional `evaluation` in each summary. Whole-run and
split diagnostics always use TP with equal trajectory weights. The
selected interval uses the requested estimator and mixing. A missing
crossWT result leaves the WT publication intact.

The same validation path identifies the same challenge across windows.
Use `-v` to count missing repeats before dispatch. Add `--controls md` to
`--reselect` to compute or rescore the matched control. Its report is
`controls.json` in the selection directory. The comparison script otherwise
reads the product control report. It checks the target, ligand, starting
states, backend, replica set and frame counts. Metal comparisons require
fresh production with the directional command.

For the height comparison set `ensemble.adapt_height: false` in a second
configuration with identical inputs, seeds and widths. Use a new output
directory. Check requested and applied heights in each `equil/pilot.json`,
grid excursions, replica agreement, first-10-ns mass and errors. For
trypsin use `--controls metals` to compare both compositions, inspecting
the atom placement report and starting model hashes. Run the two clean
[GPU gates](../gpu-runbook.md) before merge.

## Evidence boundary

CPU replay reproduces the original [trypsin windows](../../examples/structures/trypsin-audit.md),
[three-protein selections](../../examples/structures/window-audit.md)
and [ligand measurements](../../examples/structures/pose-audit.md).
These archives preserve the historical eligibility and validation rules.

On clean revision `a56530d`, the [formal gates](../gpu-runbook.md) passed on
two idle CUDA GPUs for both [cuPotential](../../bench/results/2026-12-28-a56530dba-cupotential-gpu-gates.json)
and [OpenMM](../../bench/results/2026-12-28-a56530dba-gpu-gates.json).
Each run passed 27 GPU tests and all 19 `fmeta check` items, including POPC.
The re-selection test moved from a saved sequential configuration to two GPUs,
restored one missing repeat and preserved the other 19 and both checkpoints.
Real-system candidate checks, matched long MD, height comparisons, directional
membrane runs and independent structure accuracy remain unverified on this revision.
