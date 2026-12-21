# Independent ensembles at 5 × 100 ns

## What was measured

These runs use the [directional workflows](README.md) at commit
`9e1e31f`. The [previous production results](production.md) used an earlier
single-system protocol. The change affects the entire simulation and
selection procedure. This comparison cannot isolate the effect of ranking.
The [selection comparison on these same trajectories](ensemble-selection.md)
holds sampling fixed and examines the choice of five frames.

We used the input files and ligand selections of the three short examples.
To reproduce the production settings, replace the examples' entire
`ensemble` and `run` blocks with the following. Keep `seed: 65237` under
`run` for the reverse trypsin case only. The other two runs request automatic
seeds, so repeats will differ. For trypsin, pass the opposite experiment via
`--evaluate`. It is read after the five structures have been selected.

```yaml
ensemble: true
run:
  replicas: 5
  walkers: 1
  length_ns: 100
  trajectory_ps: 100
  platform: CUDA
  backend: cupotential
  gpus: all
```

- **2PTN → Holo.** Use the five models from one offline Boltz-2 inference
  with the local four-sequence MSA and benzamidinium SMILES. Fit each to
  Apo, transfer Ca, solvate and equilibrate each system separately, then
  run one Funnel MetaD replica per model. All five models share the same
  hashed prediction manifest with the short test.
- **3PTB → Apo.** Remove BEN A:1, retain Ca and use contact and hydration
  collective variables. All five replicas start from the same equilibrated
  ligand-free system with individual velocities and biases.
- **5MZJ → Apo.** Use the OPM orientation, remove TEP A:2401, retain Na and
  build a POPC bilayer. Sample the pocket as for the soluble reverse case.

The production simulations started at step zero with fresh preparations and
100 ps pilots. The short trajectories contributed no frames. Each replica
saved 1,000 full frames in 25,000,000 integration steps. The earlier study
saved ten times as frequently. Each new job tested ten candidate frames with
two independent 100 ps unbiased trajectories each. These checks prioritise
short-term stability. They do not use the experimental target.

## Accuracy against the opposite experimental structure

For each export, fit all 223 matched Cα atoms once and evaluate both RMSDs
after that fit. The comparison below fixes the 13-residue pocket from BEN
in 3PTB in both directions, matching the earlier analysis. It consists of
residues 189–192, 195, 213–216, 219, 220, 226 and 228. The values are
arithmetic means of five separate RMSDs, in Å. Lower is closer.

| Target | Region | Input | Earlier five | Current five | Closer than input |
|---|---|---:|---:|---:|---:|
| 3PTB | Whole protein | 0.096 | 0.964 | 0.835 | 0/5 |
| 3PTB | Pocket | 0.184 | 1.051 | 0.766 | 0/5 |
| 2PTN | Whole protein | 0.096 | 2.775 | 0.959 | 0/5 |
| 2PTN | Pocket | 0.184 | 6.231 | 1.322 | 0/5 |

**Every selected structure was farther from its target than the original
input.** Mean errors decreased relative to the previous five exports in
both directions. The two experimental inputs already agree within 0.1 Å
globally. These observations provide no evidence that simulating either
input moves it closer to the opposite structure.

| Rank | To 3PTB, global | To 3PTB, pocket | To 2PTN, global | To 2PTN, pocket |
|---|---:|---:|---:|---:|
| 1 | 1.032 | 1.040 | 0.755 | 0.737 |
| 2 | 0.733 | 0.689 | 1.044 | 1.480 |
| 3 | 0.941 | 0.782 | 0.877 | 0.972 |
| 4 | 0.718 | 0.641 | 1.057 | 1.782 |
| 5 | 0.753 | 0.679 | 1.063 | 1.639 |

The forward workflow defines its own site without access to 3PTB.
Its `summary.json` uses the union of 15 residues across the five poses,
giving **0.739 Å** for mean pocket RMSD. The common 13-residue comparison
was performed only after selection. In reverse the two site definitions
agree. The forward prepared models had global RMSDs of 0.212–0.234 Å to
3PTB before equilibration. The reverse structure after BEN removal had
global RMSD 0.096 Å to 2PTN. After equilibration these values were
0.702–0.799 Å forward and 0.782 Å in reverse.

## Selection and reliability

| Case | Eligible / 5,000 | Passed both MD checks / 10 | Selected passing / 5 | Selection ESS | Maximum replica TV |
|---|---:|---:|---:|---:|---:|
| Trypsin, Apo → Holo | 953 | 6 | 5 | 9.70 | 0.665 |
| Trypsin, Holo → Apo | 5,000 | 10 | 5 | 302.89 | 0.798 |
| A2A, Holo → Apo | 5,000 | 10 | 5 | 316.75 | 0.800 |

All three summaries report `exploratory`. ESS here is the Kish effective
sample size of the selection weights, without correction for temporal
correlation. TV is the total variation distance between one replica's
assignment and the pooled distribution over the five representatives.
All selections used the second half of the trajectories. No recorded hill
or saved frame was outside the bias grid.

- The forward starts yielded 325, 271, 71, 101 and 185 eligible frames.
  The highest-confidence start supplied no eligible second-half frames.
  Ranks 1 through 5 came from starts 4, 1, 3, 1 and 1 (zero based).
  One start therefore supplied three of the five selected frames.
- Reverse trypsin and A2A each yielded one representative from each replica.
  Early and late assignments differed by 0.410 and 0.540 TV, respectively.
  Short stability and coverage of all replicas do not establish equilibrium
  populations.
- The new A2A preparation contained 196,829 atoms, including the retained Na
  and 484 POPC molecules. No independent experimental Apo target was supplied
  for this receptor, so no accuracy claim follows from its stability checks.

## Verification

All 15 checkpoints reached the requested length and all production jobs
recorded cuPotential. The audit compared energy logs with ranking rows,
recomputed the decisions from the 60 saved validation traces, checked
protein-only coordinates and alignment, and recalculated target RMSDs
from the exported PDBs. Offline CPU re-export reproduced the 15 PDBs
and all three CSV and JSON pairs byte for byte. The [short controls](README.md#matched-ordinary-md)
are 1 ns experiments. No matched 100 ns ordinary MD controls were run.
