# Selecting five structures across three domain motions

This study extends the [full-window trypsin comparison](ensemble-windows.md)
to three soluble proteins with larger differences between their experimental
Apo and Holo structures. It uses the calculation code at `9e1e31f`.
The study uses the full trajectory and leaves the product defaults unchanged.

## Experimental endpoints

The last two columns give baseline Cα RMSDs in Å between the original crystal
structures. The same distances apply in both directions.

| Protein | Apo | Holo | Ligand, author ID, net charge | Common Cα | Site Cα | Global | Site |
|---|---|---|---|---:|---:|---:|---:|
| RbsB | [1URP A](https://www.rcsb.org/structure/1URP) | [2DRI A](https://www.rcsb.org/structure/2DRI) | β-D-ribopyranose, RIP A 272, 0 | 271 | 12 | 4.062 | 3.640 |
| Human GMPK | [9J8L A](https://www.rcsb.org/structure/9J8L) | [9JAC A](https://www.rcsb.org/structure/9JAC) | GMP, 5GP A 201, −2 | 192 | 19 | 5.889 | 6.771 |
| LAO | [2LAO A](https://www.rcsb.org/structure/2LAO) | [1LAH E](https://www.rcsb.org/structure/1LAH) | L-ornithine, ORN E 240, +1 | 238 | 13 | 4.755 | 5.019 |

The monomers have identical sequences within each pair. Use the common
observed range for GMPK (author residues 2–193) and all residues for RbsB
and LAO. Use Ile102 as observed in both LAO crystals. Rename the LAO Holo
chain to A for simulation. Exclude crystallization additives and crystal
waters. Retain the original coordinates, choosing altloc A at alternate
positions. Only the simulated systems receive missing heavy atoms and
hydrogens. The side-chain comparison uses only atoms observed in both
experiments.

## Simulation and selection

Each direction uses five independent 100 ns cuPotential trajectories with
100 ps between saved frames. Forward runs use five Boltz-2 predictions from
the sequence, a local MSA and the ligand SMILES. Align each complex to
the Apo monomer after prediction. The MSAs contain 277, 459 and 232 rows
including the query for RbsB, GMPK and LAO respectively. Reverse runs share
one equilibrated start per protein after ligand removal and bias pocket
contacts and hydration. All runs use the existing directional preparation,
equilibration, pilot and production stages.

### RbsB starting structures

Only one of the first five Boltz-2 predictions preserved the specified
β-D-ribopyranose stereochemistry. For this study, generate batches of five
with seeds 0, 1, 2 and 3. Run the same connectivity and stereochemistry
checks on each prediction. Keep the first five distinct valid models in
seed order, breaking ties within a batch by descending confidence. Their
zero-based (seed, rank) pairs were (0, 0), (1, 0), (1, 1), (2, 1) and
(3, 0). Fourteen models failed stereochemistry and one failed connectivity.
GMPK and LAO passed all five checks in their respective first batches.
This study used a separate retry procedure. The CLI at that revision
stopped on invalid chemistry. Current runs use bounded retries and record
the actual decisions in `boltz/selection.json`. See the [window replay](window-audit.md)
and [pose checks](pose-audit.md) for what can be verified on the CPU archive.

### Shared candidates and stability checks

Use the same eligibility and [WT reweighting](ensemble-selection.md) in both
methods. Forward frames must stay in the funnel pocket, retain contacts
with the original predicted site, preserve at least 30% of predicted pairs
and have zero wall energy. Compute weights over (0, 100] ns within each
eligible trajectory and give each represented trajectory equal total weight.
Choose ten candidate medoids per direction. Apply the same two unbiased
100 ps stability checks as in the full-window trypsin study. Require at
least five passing candidates to report a set.

- **WT** uses the product's weighted representative selection on passing frames.
- **crossWT** evaluates all five-member combinations of the same passing
  candidates. For each observation, only representatives from other
  trajectories can contribute to its nearest distance. If none is available,
  the loss is the largest observation-to-candidate distance plus 1 Å.

The selection steps use no target structure or target-defined pocket.
Export the original candidate coordinates aligned to the input protein.
Ranks reflect assigned mass. The stability runs measure local persistence
and supply no replacement coordinates.

## Evaluation

Each exported protein is compared directly with both original crystals.
For each comparison, fit the common Cα atoms once. Apply that transform to
the pocket Cα atoms and side chains. The evaluation pocket is fixed in both
directions by a 4.5 Å heavy-atom cutoff around the experimental Holo ligand.

The primary metrics are the arithmetic means of the five global and pocket
Cα RMSDs to the destination crystal. Count separately how often a prediction
beats the unmodified input-to-target distance and how often it is closer
to the destination than to the source. Compare each selection to the
corresponding equilibrated starts and, in the forward direction, the initial
Boltz-2 predictions, always using the same experimental target.

For Apo → Holo also evaluate the pose of the ligand in the corresponding
saved complex. Apply the protein fit to the ligand without refitting it.
Report symmetry-corrected ligand heavy-atom RMSD, the number at or below
2 Å, and the fraction of experimental contact residues recovered within
4.5 Å. A separate pocket fit measures pose error relative to the site.
The protein-only PDBs do not contain the ligand.

Report overlap between the two sets. Shared frames and repeated picks
from one trajectory are correlated. The six comparisons do not establish
equilibrium populations or a causal benefit over ordinary MD.

## Holo → Apo results

All 15 trajectories reached 100 ns. All 5,000 frames per protein were
eligible and all ten candidates per protein passed both stability checks.
Pairs of distances are mean global / pocket Cα RMSDs in Å to the original
Apo crystal. The counts in the last three columns are out of five.

| Protein | Crystals | WT | crossWT | Improved, WT / crossWT | Closer to Apo, WT / crossWT | Shared |
|---|---:|---:|---:|---:|---:|---:|
| RbsB | 4.06 / 3.64 | 2.98 / 2.76 | 2.91 / 2.73 | 4 / 4 | 2 / 2 | 4 |
| GMPK | 5.89 / 6.77 | 2.87 / 3.25 | 3.31 / 3.71 | 5 / 5 | 3 / 3 | 3 |
| LAO | 4.75 / 5.02 | 3.98 / 4.02 | 3.46 / 3.71 | 3 / 3 | 1 / 2 | 2 |

“Improved” requires both distances to be below the corresponding crystal
separation. “Closer to Apo” requires both distances to the Apo crystal to
be smaller than those to the Holo crystal. Each reference gets its own
global fit. For example, the RbsB WT mean is 2.98 / 2.76 Å from Apo and
2.76 / 2.50 Å from Holo. Four selections improved over the starting crystal
and two were closer to Apo.

The equilibrated starts were 4.40 / 3.86, 5.33 / 6.29 and 4.53 / 4.97 Å
from Apo, respectively. The smallest global RMSDs among all 5,000 frames
were 0.83, 1.03 and 0.94 Å. Among the ten passing representatives they
were 1.62, 1.75 and 1.89 Å. Thus some of the closest frames were already
absent before either five-member selection.

### Retrospective check of selection within the ten candidates

Enumerate all 252 subsets of five passing candidates per protein. The
uniform mean is the expected error of five drawn without replacement.
The two minima may come from different sets. Ranks run from 1 (closest
to the experimental target) to 252 and use identical candidate coordinates
before PDB rounding. The original target is used only to score the sets.

| Protein | Uniform mean | Minimum mean | WT rank, global / pocket | crossWT rank, global / pocket |
|---|---:|---:|---:|---:|
| RbsB | 2.53 / 2.61 | 1.88 / 2.09 | 235 / 176 | 225 / 170 |
| GMPK | 2.79 / 3.17 | 1.93 / 2.12 | 148 / 139 | 225 / 221 |
| LAO | 3.89 / 3.93 | 2.92 / 2.79 | 153 / 145 | 37 / 84 |

Only crossWT on LAO beat the uniform mean on both metrics. The coverage
objectives can favor representatives of residual Holo-like populations.
The 252 overlapping subsets provide a descriptive comparison, with no
independence assumption or significance test.

## Apo → Holo results

All 15 forward trajectories reached 100 ns. The table gives the mean
global / pocket Cα RMSDs in Å to the original Holo crystal. Each stage
has five models. All ten candidates per protein passed both stability
checks. Every selected protein was closer to Holo than to Apo on both
metrics. The last column counts shared frames between the two methods.

| Protein | Boltz-2 | Equilibrated | WT | crossWT | Shared |
|---|---:|---:|---:|---:|---:|
| RbsB | 0.52 / 0.50 | 0.88 / 0.67 | 0.92 / 0.73 | 0.80 / 0.72 | 3 |
| GMPK | 0.98 / 0.52 | 1.38 / 0.91 | 2.15 / 1.88 | 1.43 / 1.16 | 2 |
| LAO | 0.37 / 0.23 | 0.99 / 0.73 | 0.98 / 0.75 | 1.01 / 0.78 | 3 |

### Ligand pose in the experimental Holo frame

Mean ligand heavy-atom RMSDs are in Å. Parentheses count poses within
2 Å out of five. All 15 Boltz-2 and all 15 equilibrated poses met this
threshold. Contact recall is the mean fraction of experimental pocket
residues contacting the selected ligand. The final column uses a local
pocket fit only as a diagnostic. Both fits preserve the protein–ligand
geometry.

| Protein | Boltz-2 | Equilibrated | WT | crossWT | Recall, WT / crossWT | Pocket fit, WT / crossWT |
|---|---:|---:|---:|---:|---:|---:|
| RbsB | 0.69 | 0.89 | 0.95 (5) | 0.93 (5) | 96.7% / 96.7% | 0.60 / 0.60 |
| GMPK | 0.47 | 0.73 | 2.18 (3) | 1.31 (4) | 86.3% / 87.4% | 1.72 / 1.33 |
| LAO | 0.21 | 0.59 | 0.47 (5) | 0.46 (5) | 100% / 100% | 0.42 / 0.44 |

GMPK accounts for most of the difference between the methods. Its fifth
WT frame, at 53.3 ns, retained 14 of 19 experimental contact residues
but had a ligand RMSD of 6.23 Å, still 4.55 Å after a local fit. A pose
can remain stable in two short trials while differing from the crystal.
The fifth crossWT frame had a 3.01 Å ligand RMSD.

### Selection and sampling diagnostics

Of 5,000 saved frames per protein, 748, 1,913 and 2,140 were eligible for
RbsB, GMPK and LAO. The first 10 ns carried 94.6%, 81.4% and 66.0% of
their respective reweighted mass. Both RbsB selections fell entirely
within the first 1.2 ns. The weight-based effective sample sizes were
35, 55 and 47, before accounting for time correlations.

The same retrospective comparison of 252 five-member sets gives the
following results. Triples are global Cα / pocket Cα / ligand. The
uniform mean is in Å.

| Protein | Uniform mean | WT rank | crossWT rank |
|---|---:|---:|---:|
| RbsB | 0.88 / 0.76 / 1.00 | 187 / 70 / 93 | 23 / 61 / 66 |
| GMPK | 1.95 / 1.58 / 1.75 | 143 / 171 / 177 | 4 / 47 / 72 |
| LAO | 1.08 / 0.79 / 0.50 | 28 / 77 / 90 | 52 / 120 / 59 |

On these three forward systems crossWT beat the uniform mean on all
three metrics. Both selections had higher mean errors than the initial
Boltz-2 predictions on every forward system, including when each frame
was compared with its own starting prediction. The reverse results and
the small number of systems give insufficient evidence for changing the
default selection method.

### Checks across both directions

All 30 production checkpoints had 25 million steps and 1,000 frames.
We checked 120 unbiased stability traces, replayed both rankings on
CPU and verified all 60 exported protein PDBs against the deposited
coordinates in a separate alignment calculation. There were 43 distinct
frames after accounting for overlap. We also read back all 30 forward
pose files and checked their periodic images, stereochemistry, contacts
and symmetry mappings using the Holo PDB connectivity records. The
largest ligand RMSD change due to SDF rounding was below 0.00002 Å.
