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

A complete work directory includes the prepared systems, state, pilot, full
solvated DCDs, energy logs, HILLS, COLVAR and checkpoints. Reuse it for the
following paired comparisons. A saved partial CPU archive is insufficient.
The directional command can complete missing challenges. Export never
launches dynamics. An unavailable crossWT result leaves the WT publication
in place and must be reported as unavailable.

```bash
for task in apo-to-holo holo-to-apo; do
  work="$out/$task"
  scripts/in_docker.sh --offline python examples/structures/compare_accuracy.py "$work"
  for window in full second_half; do
    scripts/in_docker.sh --offline --gpus 0,1 fmeta -v "$task" --reselect \
      -o "$work" --gpus all --window "$window"
    scripts/in_docker.sh --offline fmeta export "$work" --window "$window" --selector crosswt
    for selector in wt crosswt; do
      scripts/in_docker.sh --offline python examples/structures/compare_accuracy.py "$work" \
        --selection "$window-tp-equal-wt-$selector"
    done
    for option in '--mixing ess' '--estimator mbar'; do
      scripts/in_docker.sh --offline --gpus 0,1 fmeta "$task" --reselect \
        -o "$work" --gpus all --window "$window" $option
    done
    if [ "$task" = holo-to-apo ]; then
      scripts/in_docker.sh --offline --gpus 0,1 fmeta "$task" --reselect \
        -o "$work" --gpus all --window "$window" --shortlist opening
      scripts/in_docker.sh --offline fmeta export "$work" --window "$window" \
        --shortlist opening --selector crosswt
    fi
  done
done
```

Read the actual `window`, `selection_diagnostics`, `diagnostics.first_10ns_mass`,
`replicas`, `validation`, `comparison` and `evaluation` in each summary.
The same validation path identifies the same challenge across windows.
Verbose output counts missing repeats before each dispatch. Check the MD
report with the corresponding name under `selections/`. The report rejects
different targets, starting states, backends, replica sets and frame counts.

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

On efc6c76, 25 GPU tests passed and each backend passed all 19 `fmeta check`
items on shared CUDA devices, including the POPC checks. A synthetic two-chain
test exercised parallel production and re-selection on two GPUs per backend.
With one of 20 repeats withheld, only the missing repeat ran again.
The [formal gates](../gpu-runbook.md) still need two idle GPUs. Real-system
candidate checks, matched long MD, height comparisons, directional membrane
runs and independent structure accuracy remain unverified on this revision.
