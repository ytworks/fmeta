# Replaying the three-protein selection study

On 2026-12-28 the current CPU selectors reproduced all 60 candidate IDs, 120
stability decisions and 60 ordered WT and crossWT picks (43 distinct frames)
from the [full-window study](bidirectional.md) at `9e1e31f`. The replay used
the study's saved features, eligible frames and log weights. New residue
contact and symmetry-aware pose tests require the original coordinates.

Run from the repository root with the original, separately stored
`bidir3/cpu-replay.zip` (SHA-256
`b7e78e0c2a5785379be32f54b3bb5032116d4dc2d302b0fa2e1173adffb39558`).

```bash
scripts/in_docker.sh --offline env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python examples/structures/audit_windows.py runs/structures/bidir3/cpu-replay.zip
```

The script verifies the checksums of the summaries, feature pools, repeat
tables and stability traces. The default invocation never reads a target structure. The JSON
output gives original rankings, overlap, contributions by replica, and all
candidate IDs as pairs of zero-based trajectory and one-based frame numbers
(100 ps per frame). The full window covers (0, 100] ns, the late window
(50, 100] ns. For each window the script normalises the archived TP weights
within each represented replica, then mixes equally or in proportion to the
replica's Kish effective sample size (ESS).

## Concentration and coverage

Arrows show equal mixing → ESS mixing. Early mass is the percentage of
full-window weight in the first 10 ns. The last column is the largest single
frame weight in the late window. ESS ignores time correlation.

| Protein and destination | Eligible full | Eligible late by replica | Early mass (%) | Late ESS | Late peak (%) |
|---|---:|---|---:|---:|---:|
| RbsB Holo | 748 | 26, 1, 6, 2, 34 | 94.64 → 93.06 | 9.36 → 22.60 | 20.00 → 8.35 |
| GMPK Holo | 1,913 | 86, 0, 0, 0, 500 | 81.41 → 71.93 | 48.24 → 72.29 | 7.29 → 3.30 |
| LAO Holo | 2,140 | 3, 3, 58, 83, 31 | 66.01 → 43.10 | 11.01 → 16.16 | 16.62 → 8.98 |
| RbsB Apo | 5,000 | 500 each | 29.18 → 28.14 | 255.99 → 294.64 | 1.89 → 1.09 |
| GMPK Apo | 5,000 | 500 each | 34.61 → 33.46 | 237.38 → 258.85 | 1.45 → 1.46 |
| LAO Apo | 5,000 | 500 each | 37.13 → 32.88 | 271.73 → 311.03 | 1.18 → 0.85 |

The single late frame of the second RbsB forward trajectory falls from 20%
to 4.42%. The initial transient still carries 93% of full-window weight.
In forward GMPK, only two trajectories contribute late, and one receives
78.84% with ESS mixing. Higher ESS alone cannot establish better accuracy.

## Validation required

Each row compares ten medoids per setting against the ten original full-window
equal-mixing candidates. The last column counts distinct additions across
the three alternatives.

| Protein and destination | Late equal | Full ESS | Late ESS | Distinct additions |
|---|---:|---:|---:|---:|
| RbsB Holo | 10 | 2 | 10 | 15 |
| GMPK Holo | 8 | 2 | 8 | 15 |
| LAO Holo | 10 | 7 | 10 | 19 |
| RbsB Apo | 7 | 4 | 7 | 15 |
| GMPK Apo | 10 | 4 | 10 | 14 |
| LAO Apo | 10 | 8 | 10 | 19 |

Changing only the window replaces 55 of the 60 candidates. Across all three
alternatives 97 distinct new candidates require independent checks. Even
matching forward frames require new pose and contact observations under the
revised criteria, and recomputing eligibility may change the pools. The CPU
archive omits full solvated trajectories and checkpoints. Use complete work
directories for fresh validation, MBAR replay, opening-based selection and
matched ordinary MD. No new five-structure accuracy claim follows from this audit.

## Reverse accuracy by stage

Pass `--reverse-stages` after the archive path to open the original
experimental coordinates once all six lists and their alternatives are
frozen. The archive contains all 15,000 reverse Cα snapshots and the site
indices. Its contact and hydration series are unavailable, so the opening
shortlist requires the original runs. In each comparison a global Cα fit
is applied to the pocket. Distances here are in Å, converted from the JSON
values in nm.

All 5,000 frames per case were eligible. In the historical full window,
all ten candidates passed, so their mean equals the expected mean of five
drawn uniformly without replacement. The final columns count selected
frames closer to Apo than Holo in both global and site RMSD.

| Case | Best saved → best candidate, global | Uniform five, global / site | WT, global / site | crossWT, global / site | Closer WT / crossWT |
|---|---:|---:|---:|---:|---:|
| RbsB | 0.83 → 1.62 | 2.53 / 2.61 | 2.98 / 2.76 | 2.91 / 2.73 | 2 / 2 |
| GMPK | 1.03 → 1.75 | 2.79 / 3.17 | 2.87 / 3.25 | 3.31 / 3.71 | 3 / 3 |
| LAO | 0.94 → 1.89 | 3.89 / 3.93 | 3.98 / 4.02 | 3.46 / 3.71 | 1 / 2 |

The original WT shortlist lost the closest frame in every system. The WT
five also had higher mean error than uniform sampling in both metrics on
each system. CrossWT beat the uniform expectation only on LAO.

These are means across **ten candidates before stability checks** using
the same archived pool. The late window includes only frames after 50 ns.

| Case | Full equal | Late equal | Full ESS | Late ESS |
|---|---:|---:|---:|---:|
| RbsB | 2.53 / 2.61 | 1.91 / 2.19 | 2.60 / 2.55 | 2.13 / 2.44 |
| GMPK | 2.79 / 3.17 | 2.97 / 3.35 | 2.68 / 3.03 | 2.84 / 3.15 |
| LAO | 3.89 / 3.93 | 3.56 / 3.60 | 3.96 / 3.79 | 3.45 / 3.51 |

The late equal shortlist improved both mean errors on RbsB and LAO and
worsened both on GMPK. Changing late mixing to ESS reversed part of the
RbsB gain. None of these candidate means establishes accuracy of a new
validated five.
