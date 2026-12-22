# Structure generation at 5 × 100 ns

These results describe the earlier single-start, full-potential ranking.
For that protocol, replace the current examples' entire `ensemble` mapping
with `ensemble: false` and apply the production overrides below. The current
ensemble workflow has a separate validation requirement.

## Protocol

We used the [short examples](README.md) to prepare and equilibrate each system.
For each production experiment we copied its inputs, prepared system and
equilibrated state into a fresh work directory and started all five replicas
at step 0 with new velocities. The 1 ns trajectories did not enter the rankings.
The MD source was f4532c4, identical to 042e3ef under `src/`, in the official
image built on 9440fbf. The forward system used the offline Boltz-2 prediction
from the corrected inference image.

For these checks, keep the examples' 10 ps output interval so that each replica
saves 10,000 frames. The default interval for a new production job is 100 ps.
Use the following overrides before preparation. Preserve the example's seed
of 65237 for soluble Holo to Apo. The other examples use automatic seeds.
The actual values assigned for automatic seeds are unavailable.

```yaml
run:
  replicas: 5
  length_ns: 100
  trajectory_ps: 10
  backend: cupotential
```

We verified five distinct first frames, 25,000,000 steps per replica, matching
trajectory, checkpoint and energy records, and the five lowest eligible potentials
pooled across replicas. We checked each protein-only PDB against the corresponding
frame after alignment. Replica numbers start at 0 and frame numbers at 1.
The selection used only the physical potential of the entire system and, for
Apo to Holo, the pocket and contact criteria. The experimental RMSDs below
were calculated after selection.

## Trypsin

For Apo to Holo the evaluation target was
[3PTB](https://www.rcsb.org/structure/3PTB). For Holo to Apo it was
[2PTN](https://www.rcsb.org/structure/2PTN). We matched the same 223 residues
by sequence and fitted all Cα atoms with equal weights. We evaluated the pocket
after this global fit. The common pocket comprises the 13 residues with a
protein heavy atom within 0.45 nm of a BEN heavy atom in 3PTB (chain A,
residues 189–192, 195, 213–216, 219, 220, 226 and 228).
The `rmsd_nm` column in a run's `ranking.csv` refers to its input.
These tables use the **opposite** experimental structure.

### Mean Cα RMSD in nm

| Sample | To 3PTB, global | To 3PTB, pocket | To 2PTN, global | To 2PTN, pocket |
|---|---:|---:|---:|---:|
| Input crystal | 0.0096 | 0.0184 | 0.0096 | 0.0184 |
| Boltz-2 prediction or ligand removal | 0.0218 | 0.0135 | 0.0096 | 0.0184 |
| After equilibration | 0.0845 | 0.0590 | 0.0890 | 0.1002 |
| All 50,000 frames | 0.1040 | 0.1101 | 0.2147 | 0.4341 |
| Eligible frames | 0.1043 | 0.1089 | 0.2147 | 0.4341 |
| Five exported PDBs | **0.0964** | **0.1051** | **0.2775** | **0.6231** |

The two experimental structures are already extremely similar. In the forward
direction, 28,538 of 50,000 frames passed the filter. The five exports were
slightly closer than the eligible-frame mean, but all five were farther from
3PTB than the initial prediction. We also evaluated the ligand poses in the
source frames after the protein fit, allowing four symmetry-equivalent mappings
of the nine heavy atoms and no ligand fit. The mean pose RMSD was 0.6435 nm
(range 0.5216–0.9589), compared with 0.0190 nm before equilibration.
The contact filter allows poses far from the crystal pose.

In the reverse direction, all 50,000 frames were eligible. Pocket RMSD averaged
0.1510 nm in the first 10 ns and 0.5700 nm in the final 10 ns. Mean widths of
the exported pockets were 1.1863 and 0.4882 nm, compared with 0.7522 and
0.5726 nm for 2PTN. Four of the five exports had a first width above 1.2 nm.
These measurements show substantial pocket distortion. Isolating the effect
of the bias would require an unbiased control of the same length.

### Variability across replicas

The rows are means over all 10,000 frames of each replica. The forward
eligibility count is shown separately. SD is the sample standard deviation
across five replica means. Adjacent frames are correlated.

| Replica | To 3PTB, eligible | To 3PTB, global | To 3PTB, pocket | To 2PTN, global | To 2PTN, pocket |
|---|---:|---:|---:|---:|---:|
| 0 | 5,914 | 0.1290 | 0.1697 | 0.1941 | 0.3967 |
| 1 | 7,998 | 0.0937 | 0.0893 | 0.2290 | 0.4259 |
| 2 | 5,674 | 0.1032 | 0.0883 | 0.1608 | 0.3137 |
| 3 | 4,380 | 0.0896 | 0.0992 | 0.2074 | 0.4299 |
| 4 | 4,572 | 0.1045 | 0.1041 | 0.2822 | 0.6046 |
| SD | | 0.0153 | 0.0340 | 0.0451 | 0.1061 |

### Selected PDBs in energy order

| Rank | 3PTB target, replica / frame | Global | Pocket | 2PTN target, replica / frame | Global | Pocket |
|---|---|---:|---:|---|---:|---:|
| 1 | 4 / 2496 | 0.0954 | 0.1149 | 0 / 9683 | 0.2420 | 0.6085 |
| 2 | 2 / 1179 | 0.0894 | 0.1016 | 1 / 9524 | 0.3564 | 0.7413 |
| 3 | 2 / 7925 | 0.1167 | 0.1009 | 4 / 2835 | 0.2791 | 0.6375 |
| 4 | 4 / 6345 | 0.0836 | 0.1048 | 4 / 2437 | 0.3026 | 0.7567 |
| 5 | 3 / 2262 | 0.0969 | 0.1035 | 2 / 9057 | 0.2074 | 0.3713 |

Across eligible frames, Spearman correlations of full-system potential with
global and pocket RMSD were +0.017 and +0.013 for Apo to Holo, −0.034 and
−0.037 for Holo to Apo. Lower potential was a poor predictor of agreement
with these crystals. This comparison does not establish equilibrium populations
or accuracy on proteins with large conformational changes.

## A2A receptor in a POPC membrane

For Holo to Apo we used the OPM orientation of
[5MZJ](https://www.rcsb.org/structure/5MZJ). We removed theophylline (TEP
A:2401), kept Na A:2400 and added 484 POPC molecules. The system contained
196,721 atoms. All five replicas reached 100 ns. All 50,000 frames were
eligible. We verified the pooled energy ranking and the aligned protein
coordinates against the trajectories.

| Rank | Replica / frame | Time in ns | Cα RMSD to input in nm |
|---|---|---:|---:|
| 1 | 4 / 3354 | 33.54 | 0.2190 |
| 2 | 4 / 8566 | 85.66 | 0.2125 |
| 3 | 0 / 4029 | 40.29 | 0.2050 |
| 4 | 2 / 2376 | 23.76 | 0.1961 |
| 5 | 1 / 9449 | 94.49 | 0.2187 |

Mean Cα RMSD over the five exports was 0.2103 nm using 296 pairs.
The reference is the input Holo receptor. No independent Apo accuracy
measurement is available for this example.

## Separate analysis

We also tested [five representative structures with metadynamics
reweighting](selection.md) on the same trajectories. The original rankings
and the default export rule are unchanged.
