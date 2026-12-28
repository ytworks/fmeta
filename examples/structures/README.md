# Short structure generation checks

Run from the repository root. Each example uses a single 1 ns replica, one
starting model, a production snapshot every 10 ps, a 10 ps pilot and two 10 ps
unbiased checks for each of six candidates. These are functional checks.
Single-replica output is exploratory. The normal equilibration stages are retained.
For the full defaults omit **both** `ensemble` and `run` from the short YAML
files and invoke the directional command in a fresh output directory. This uses
five 100 ns replicas with snapshots every 100 ps and up to five Boltz starts.

See the [new 5 × 100 ns results](ensemble-production.md) for all three systems,
the two trypsin comparisons on the same 13-residue pocket and the limitations
of the selected ensembles.

The [bidirectional benchmark](bidirectional.md) compares two methods for
selecting five structures on RbsB, human GMPK and LAO. The primary references
are the original experimental coordinates in each direction.

See the [current comparison procedure](../../docs/plans/2026-12-28-apo-holo-corrections.md)
for product commands and matched controls. Use [selection_experiment.py](selection_experiment.py)
on a complete work directory to vary the analysis window, estimator or
selector. It writes to `selections/` and needs an explicit `--evaluate`
to score a held-out target. The [trypsin replay](trypsin-audit.md),
[window comparison](window-audit.md) and [pose audit](pose-audit.md)
use archived data from the earlier implementation.

The [earlier production runs](production.md) and [selection comparison](selection.md)
used a single prepared system and a different selection protocol. They do not
by themselves establish the accuracy of the new defaults.

## Trypsin with benzamidine, Apo to Holo

Copy the [configuration](trypsin/apo-to-holo.yaml) to `runs/structures/trypsin/`.
Place the Apo structure `2ptn.pdb`, its mature sequence `trypsin.fasta` and a
local alignment `trypsin.a3m` beside it. The first row is the query, followed
by aligned sequences. Verify that the protonation state in the template is the
one you intend to simulate. Leave 3PTB out of the inputs for later comparison.

```bash
scripts/in_docker.sh --gpus 0 fmeta apo-to-holo \
    runs/structures/trypsin/apo-to-holo.yaml -o runs/structures/trypsin/work
```

The first invocation fetches pinned assets in a separate container with no work directory mount. The inference
container mounts the cache read-only, has networking disabled and reads the
local alignment. Its `work/boltz/` directory holds the prediction manifest and
models. Each aligned complex is in `work/starts/model_00/inputs/` or the corresponding model directory.
The initial binding site is defined by the selected prediction.

For a cached image built before the Triton compiler was included, rebuild once
and verify the runtime toolchain without inference or a GPU.

```bash
scripts/in_docker.sh --build --boltz "$HOME/.cache/fmeta/boltz2" /opt/boltz/bin/python docker/check_boltz.py
```

## Trypsin without benzamidine, Holo to Apo

Place the original [3PTB complex](https://files.rcsb.org/download/3PTB.pdb)
in `runs/structures/reverse/3ptb.pdb`. The [configuration](trypsin/holo-to-apo.yaml)
selects BEN on chain A, residue 1. The workflow identifies its contact residues
before removing it. No ligand force field, Apo reference or MSA is needed.

```bash
cp examples/structures/trypsin/holo-to-apo.yaml runs/structures/reverse/
scripts/in_docker.sh --offline --gpus 0 fmeta holo-to-apo \
    runs/structures/reverse/holo-to-apo.yaml -o runs/structures/reverse/work
```

## A2A receptor in POPC, Holo to Apo

Use the original OPM complex, including the sodium ion. The existing example's
download script checks its checksum. The [configuration](a2a/holo-to-apo.yaml)
selects theophylline, chain A residue 2401. Neither ligand parameters nor
Boltz-2 are needed for this direction.

```bash
mkdir -p runs/structures/a2a
cp examples/structures/a2a/holo-to-apo.yaml runs/structures/a2a/
scripts/in_docker.sh python examples/a2a_theophylline/fetch.py runs/structures/a2a/download
scripts/in_docker.sh --offline --gpus 0 fmeta holo-to-apo \
    runs/structures/a2a/holo-to-apo.yaml -o runs/structures/a2a/work
```

Inspect ligand removal and contacts in `work/starts/model_00/prepared/report.json`.
The site atoms and water indices are in `work/starts/model_00/prepared/meta.json`.
For manual widths set `ensemble.pocket_cv` to `widths` and choose two pairs of
opposing Cα groups with [input.pocket_groups](../../docs/configuration.md#directional-inputs).

## Inspect the five candidates

Both tasks write `work/structures/rank_01.pdb` through `rank_05.pdb`,
`ranking.csv` and `summary.json`. Forward ensembles pair each protein
with a heavy-atom ligand SDF in the same frame. Inspect `warnings`, `reliability` and each
candidate's `stability_passed` field. The workflow ranks representative frames
after reweighting and unbiased stability checks. Each row identifies the start,
replica, one-based frame, step and full-system physical potential.
To resume, repeat the same command. To regenerate the output from completed
validation records, run `scripts/in_docker.sh --offline fmeta export WORKDIR`.

### Compare trypsin with held-out experimental structures

Supply both files in the paths used above. Each command opens its experimental
target after publishing the five predictions. Add `--controls md` for a
matched-duration unbiased control, or `--controls metals` to run both methods
with and without the supported ions. Both options require extra simulation.

```bash
scripts/in_docker.sh --gpus 0 fmeta apo-to-holo runs/structures/trypsin/apo-to-holo.yaml \
    --evaluate runs/structures/reverse/3ptb.pdb --evaluate-ligand BEN:A:1 -o runs/structures/trypsin/work
scripts/in_docker.sh --gpus 0 fmeta holo-to-apo runs/structures/reverse/holo-to-apo.yaml \
    --evaluate runs/structures/trypsin/2ptn.pdb -o runs/structures/reverse/work
```

Compare `evaluation.input` with `evaluation.structures` in `structures/summary.json`.
Positive `ca_improvement_nm` and `pocket_ca_improvement_nm` indicate movement
toward the held-out target. A small final RMSD alone cannot demonstrate improvement.

## GPU checks of the ensemble workflow

On commit `9e1e31f` we ran the three short configurations above with
cuPotential. Each used one 1 ns trajectory, 100 production frames, six
candidate frames and two independent 10 ps checks per candidate. Only one
replica contributes to each estimate, so the reliability flag is
`exploratory`. The offline Boltz-2 run produced five models from the local
four-row MSA. This short configuration used the highest confidence model.
Both trypsin systems retained Ca. The reverse runs used pocket contact and
water coordination CVs.

### Comparison with held-out trypsin structures

All RMSDs in this table are in Å after fitting the same 223 Cα atoms.
The pocket columns use 14 residues for the predicted site and 13 for the
crystallographic site. Each row uses a fixed site across the four stages.
The input is the original experimental structure. The prepared stage
includes Boltz-2 in the forward direction.

| Direction and target | Metric | Input | Prepared | Equilibrated | Mean of five |
|---|---|---:|---:|---:|---:|
| Apo → Holo, 3PTB | Global | 0.096 | 0.218 | 0.808 | 0.766 |
| Apo → Holo, 3PTB | Pocket | 0.182 | 0.139 | 0.524 | 0.607 |
| Holo → Apo, 2PTN | Global | 0.096 | 0.096 | 0.859 | 0.749 |
| Holo → Apo, 2PTN | Pocket | 0.184 | 0.184 | 0.544 | 0.673 |

**Neither direction improved agreement relative to the original input.**
All six candidates in each direction passed both short stability checks.
This checks resistance to short-term drift. It cannot establish accuracy
against a crystal structure. Both pairs of time windows disagreed by more
than 0.25 in total variation, and the second-half effective sample sizes
were only 8.79 and 11.59. These short results do not establish convergence
or measure a gain over the earlier 5 × 100 ns protocol.

The short 5MZJ preparation contained 196,748 atoms with Na and 484 POPC
molecules. All 100 frames were eligible and all six candidates passed.
Offline re-export reproduced the PDB, CSV and JSON files for all three cases.

### Matched ordinary MD

We repeated the commands with `--controls md` and the held-out targets.
The original energy logs, five PDBs, ranking CSV and selection summary for
each direction retained identical checksums. These **unweighted averages
over all 100 frames** use the same equilibrated start and output schedule
in each pair. They measure a different quantity from the five selected
representatives above. Lower RMSD means closer to the target.

| Direction | Ordinary MD global / pocket (Å) | MetaD global / pocket (Å) |
|---|---:|---:|
| Apo → Holo | 0.768 / 0.638 | 0.806 / 0.738 |
| Holo → Apo | 0.884 / 0.719 | 0.776 / 0.668 |

The ordering changes with direction. More independent replicas are needed
to distinguish the effect of the bias from variation between trajectories.

## GPU observations on 2026-12-21

These observations used the earlier single-system, full-potential workflow.
The tests used a single 1 ns production trajectory per system, saved every
10 ps. These checks exercise the pipeline. They do not establish the accuracy
of the method or the populations of the conformations.

**Soluble Apo to Holo.** For [2PTN](https://www.rcsb.org/structure/2PTN) we
aligned three public homologs (UniProt P00761, P07477 and P00762) to the mature
sequence locally. The four-row MSA was a small test fixture. The prediction
container ran with networking disabled and a read-only model cache. Of five
Boltz-2 models, model 0 had the highest confidence score (0.98907). The fit to
Apo used 223 Cα pairs. The prepared 68,361-atom system had a +1 ligand charge.
All 100 production frames met the binding criteria. The five lowest potentials
were frames 33, 44, 24, 52 and 69, in that order.

The [3PTB](https://www.rcsb.org/structure/3PTB) coordinates were withheld from
the forward workflow. After a whole-chain Cα fit to 3PTB, the initial prediction
had a global Cα RMSD of 0.02178 nm. The five exports ranged from 0.08743 to
0.10116 nm. The ligand heavy-atom centroid in the selected simulation frames
was 0.196–0.332 nm from the crystal centroid after the same protein fit.

**Soluble Holo to Apo.** Removing BEN A:1 from 3PTB gave a 13-residue pocket.
Frames 48, 86, 16, 33 and 96 were selected. For the control, we started from
the same equilibrated state, used the same seed (65237), cuPotential, time
step and sampling interval and omitted the pocket bias. Each trajectory was
ranked independently. The table reports the mean Cα RMSD of those 13 residues
after fitting all 223 Cα atoms to 2PTN.

| Run | All 100 frames (nm) | Five lowest whole-system potentials (nm) |
|---|---:|---:|
| Pocket MetaD | 0.0988 | 0.1070 |
| Unbiased MD | 0.1105 | 0.1017 |

The two experimental structures are already very similar (global Cα RMSD
0.00961 nm). These results provide no evidence that selecting the five lowest
potentials improves agreement with the experimental structure. Solvent
fluctuations contribute to the ranking by design.

**Membrane Holo to Apo.** We removed TEP A:2401 from OPM 5MZJ, kept Na A:2400
and identified 10 pocket residues. The prepared system contained 196,721 atoms,
including 484 POPC molecules (242 per leaflet). The mean membrane area changed
by −0.53% between halves of the unrestrained equilibration stage. The pocket
widths covered 0.776–0.994 and 0.857–1.094 nm over 100 production frames.
Frames 59, 67, 62, 78 and 65 had the lowest potentials. After fitting 296 Cα
atoms to the input complex, the exported Cα RMSDs were 0.124–0.136 nm.

**Independent checks.** For each of the three runs, we loaded the final full
state in a fresh cuPotential context without metadynamics or funnel walls.
The recomputed potential matched the logged value at step 250,000. For all
15 PDBs, we checked the sequence, protein-only contents, Cα coordinates in
the input frame and ranking against the corresponding energy log. The MD
source was f4532c4, unchanged in 9440fbf. Inference used the compiler fix
from 9440fbf. Both GPU back ends passed all 20 gates on that commit.

**Restart.** Copies of both soluble runs continued from 1.00 to 1.02 ns using
the binary checkpoint on CUDA with cuPotential. Each energy log preserved the
original 100 rows byte for byte, added two frames and passed export again.
All frame numbers above refer to the original 1.00 ns runs.
