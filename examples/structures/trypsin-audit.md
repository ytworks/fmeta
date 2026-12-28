# Replaying the trypsin windows on CPU

The [9e1e31f comparison](ensemble-windows.md) can be checked with the
current WT and crossWT selectors. Use the archived `validated-cpu-replay.zip`
(SHA-256 `ab4369486209fb9734f1430ccf6e1c1aa6e429d53cf19e16cb6ee7d495c2a4ab`).
The archive is a local run artifact and is excluded from Git.

```sh
scripts/in_docker.sh --offline env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python examples/structures/audit_trypsin.py \
  runs/structures/9e1e31f/study/windows/stable/validated-cpu-replay.zip
```

The script reads the original eligible frames and log weights, checks all
four ordered ten-frame shortlists and recomputes pass decisions from 78
distinct 100 ps validation traces. One reverse candidate appears in both
windows. These observations retain the historical pose-drift definition.
Both sets of five are fixed before reading the crystal coordinates.

Each RMSD pair below is the mean over five structures, in Å, for all 223
Cα atoms and for the 13 residues within 4.5 Å of BEN in 3PTB. The site
uses the same global fit. JSON output includes ordered pool IDs.

| Target | Window (ns) | Eligible | Passed | ESS | WT global / site | crossWT global / site |
|---|---|---:|---:|---:|---:|---:|
| Holo 3PTB | (50, 100] | 138 | 6/10 | 9.70 | 0.835 / 0.766 | 0.835 / 0.766 |
| Holo 3PTB | (0, 100] | 953 | 10/10 | 59.17 | 0.730 / 0.601 | 0.735 / 0.602 |
| Apo 2PTN | (50, 100] | 2,500 | 10/10 | 302.89 | 0.959 / 1.322 | 0.859 / 1.061 |
| Apo 2PTN | (0, 100] | 5,000 | 10/10 | 436.88 | 0.882 / 1.149 | 0.835 / 0.971 |

The five forward trajectories contributed 0, 90, 1, 10 and 37 eligible
late frames. Equal mixing assigned 25% of the weight to the single frame
in trajectory 2. Mixing in proportion to within-trajectory ESS would
assign it 5.07%. This is a weight diagnostic only. Both selectors in
the table use equal mixing.

The full window reduced mean WT errors here, with 87.06% of total forward
weight and 36.76% of reverse weight in the first 10 ns. This replay uses
one protein and existing trajectories. It cannot establish improvement
over both Boltz-2 and matched unbiased MD across proteins.
