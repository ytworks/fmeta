# Can five frames represent the target ensemble?

This is a retrospective analysis of the [five-replica runs](production.md).
At the time the product exported five low-potential frames. The [current
workflow](../../docs/configuration.md#selection-replay-and-optional-comparisons)
adds multi-start sampling and independent validation. This historical trial asked
which five snapshots best cover a specified distribution. The trial used
no target crystal coordinates to choose frames.

## Physical objective

The probability of a conformation involves many arrangements of solvent,
lipids and the protein itself. A single potential energy does not measure that
probability. In particular, scoring an already sampled configuration with a
second Boltzmann factor for its physical energy would count the energy twice.

For Holo to Apo the target was the ligand-free system. For Apo to Holo the
target was conditional on the product's site and contact criteria **and zero
funnel wall energy**. This restricts what we can say about bound conformations.
It avoids extrapolating from samples suppressed by the wall. The same
condition must be used when comparing correction methods.

1. Replay the actual HILLS history before each saved frame's hill. Undo the
   stored well-tempered height scale and reflect only the radial funnel axis.
   Check the bias against COLVAR at probe times and the last grid against the
   checkpoint. For each replica apply the [Tiwary–Parrinello estimator](https://pubmed.ncbi.nlm.nih.gov/25046020/)
   with log weight `(V(s(t),t) - c(t)) / RT`. Evaluate the time-dependent offset on
   the sampled run's bias grid. This assumes the bias changes slowly enough
   and relevant degrees of freedom have been sampled.
2. Use the second half for the main estimate, normalize within the target
   condition in each replica and combine the replicas with equal weight.
   Compare with the first half and with [MBAR](https://pubmed.ncbi.nlm.nih.gov/19045004/)
   applied separately to each replica, approximating the bias as static at
   the midpoint of 100 and 250 ps intervals. These estimates use the same
   samples. Agreement alone does not establish convergence.
3. Align all protein Cα coordinates to a common frame. Define squared distance
   as half the mean squared displacement of all Cα atoms plus half the mean
   squared displacement of the initial contact Cα atoms. There is no score
   for proximity to the starting structure. The relative importance of site
   and global shape is a modelling choice.
4. Choose five **actual frames** to minimize the estimated mean distance
   from a sample to its nearest representative. Use a weighted medoid search
   with 2,000 systematic resampling points, 12 initializations and refinement
   against all eligible frames in the second half. The search is approximate.
   The number of representatives comes from the requested output size.
   The resulting groups need not coincide with metastable states.
5. Keep these five representatives fixed to compare cluster masses between
   time intervals, correction methods and replicas. Separately, train on
   four replicas and evaluate on the fifth, rotating the held-out replica.
   Compare the weighted mean distance to the nearest representative on that
   replica. This measures generalization across trajectories of the same
   system. It cannot test generalization to another protein.

The resulting objective is `min_{|S|=5} sum_i w_i min_{j in S} d(x_i,x_j)`.
The target distribution supplies the weights. The choice to cover structures
with a distance in real space is separate. An experimental crystal can help
evaluate a prediction, but agreement with a single crystal and coverage of
an ensemble are different objectives.

## Evidence

For trypsin, the five reweighted representatives gave mean global / pocket
Cα RMSD of 0.0932 / 0.0826 nm to 3PTB and 0.2445 / 0.5447 nm to 2PTN.
The corresponding energy-ranked values were 0.0964 / 0.1051 nm and
0.2775 / 0.6231 nm. The mean symmetry-corrected ligand RMSD was 0.2445 nm
for the reweighted selection and 0.6435 nm for the original selection.
The forward eligibility conditions also differ, so those changes cannot be
attributed solely to the weights.

To isolate the choice of representative, we repeated the comparison with
the same candidates across four methods, all with zero wall energy in the
last 50 ns. The table reports five-frame means from the trajectories in nm.
Rounding the PDB coordinates changes some last digits.

| Method | 3PTB global | 3PTB pocket | BEN pose | 2PTN global | 2PTN pocket |
|---|---:|---:|---:|---:|---:|
| Energy | 0.0978 | 0.1001 | 0.5433 | 0.2505 | 0.5293 |
| WT medoids | 0.0932 | 0.0826 | 0.2445 | 0.2445 | 0.5447 |
| MBAR medoids | 0.0926 | 0.0839 | 0.3244 | 0.2301 | 0.4795 |
| Unweighted medoids | 0.1169 | 0.1561 | 0.4894 | 0.2374 | 0.5004 |

The forward WT selection improved on energy ranking under these matched
conditions. For the reverse pocket the WT estimate was slightly worse than
energy ranking and the two other medoid selections. Using WT on all 100 ns
gave still smaller mean pocket RMSDs (0.0604 and 0.4389 nm), but included
a frame at 0.02 ns for the forward case and 0.31 ns for the reverse.
This changes the time window and includes the initial transient.

We used MBAR only to test sensitivity to the correction. The largest
within-replica 95th percentile discrepancy between the 100 ps midpoint bias
and the recorded instantaneous bias was 0.85 RT in forward trypsin, 1.33 RT
in reverse trypsin and 0.95 RT in A2A. These windows can be far from a static bias.

The results below measure stability of the five groups. Total variation
(TV) is half the sum of absolute differences in group mass. It ranges
from 0 for agreement to 1 for disjoint distributions. The MBAR comparison
uses 100 ps slices. The last column is the **minimum**, over the five groups,
of the largest share contributed to that group by one replica.

| Case | Frames in target, last 50 ns | First vs second half TV | WT vs MBAR TV | Largest single replica share, minimum |
|---|---:|---:|---:|---:|
| Trypsin to Holo | 13,135 | 0.304 | 0.005 | 92.0% |
| Trypsin to Apo | 25,000 | 0.676 | 0.174 | 75.5% |
| A2A to Apo | 25,000 | 0.508 | 0.012 | 94.5% |

The following numbers are held-out mean distances in nm, averaged over five
folds. Lower values indicate better coverage of the held-out distribution.
The first column uses the original eligibility rules and the full 100 ns for
selection. The remaining methods share the second-half target conditions.
Every column is evaluated under the same second-half WT weights.

| Case | Original energy | Matched energy | WT medoids | MBAR medoids | Unweighted medoids |
|---|---:|---:|---:|---:|---:|
| Trypsin to Holo | 0.0827 | 0.0853 | 0.0818 | 0.0819 | 0.0807 |
| Trypsin to Apo | 0.3430 | 0.3265 | 0.3347 | 0.3212 | 0.3204 |
| A2A to Apo | 0.2295 | 0.2331 | 0.2201 | 0.2241 | 0.2101 |

## A check independent of grouping

We also decomposed the total variance of the coordinates into the average
variance within a replica and the variance of the five replica means. The
table gives the second term as a percentage of the total with WT weights
in the last 50 ns. For the pocket we used the initial contact residues in
each simulation. Their internal Cα pair distances remove rigid motions.

| Case | Global Cα coordinates | Pocket Cα coordinates | Internal pocket distances |
|---|---:|---:|---:|
| Trypsin to Holo | 44.6% | 42.2% | 49.5% |
| Trypsin to Apo | 71.3% | 72.8% | 67.8% |
| A2A to Apo | 71.2% | 76.0% | 79.9% |

A large fraction can arise when trajectories explore different regions
or when weights concentrate on short intervals. This is a descriptive
diagnostic. It does not give the number of independent observations.

## Decision

All three cases had a different dominant group in each replica.
A roughly equal split into five groups can be the result of assigning equal
weights to five simulations that remain in different regions. The unweighted
medoids had slightly smaller mean held-out distances than the WT medoids
in all three cases. The evidence is insufficient to rank these groups as
equilibrium states or to change the default selection automatically.

Selecting for similarity to the starting model can favor small RMSDs on this
unusually similar pair. It would penalize a genuine transition. We would
use the starting structure as a baseline in a prospective comparison.

For a prospective test, fix the target condition and structural distance in
advance. Include proteins with clearly different experimental states. Run
[independent unbiased checks](https://pmc.ncbi.nlm.nih.gov/articles/PMC6286151/) from several candidate basins and different
initial conditions. Check relaxation, ligand retention, recurrence across
replicas, sampling of transitions, sensitivity to the time window and
agreement on held-out targets. Equal numbers of short trajectories started
in different basins cannot by themselves establish equilibrium populations.
If estimates disagree, label the outputs exploratory and report the
disagreement instead of assigning confidence from their rank.
