# Retrospective check of ligand drift in three forward ensembles

On 2026-12-28 we applied the new pose diagnostic to the 30 published
[full-window WT and crossWT selections](bidirectional.md) from `9e1e31f`.
They represent 21 distinct frames. **All three poses farther than 2 Å from
the experimental ligand were also farther than 2 Å from every Boltz-2
start.** The other 27 ranks were within 2 Å by both measures.

| GMPK selection | Time (ns) | Nearest Boltz-2 pose (Å) | Experimental pose (Å) |
|---|---:|---:|---:|
| WT 4 | 73.1 | 2.287 | 2.125 |
| WT 5 | 53.3 | 6.459 | 6.230 |
| crossWT 5 | 18.5 | 2.844 | 3.006 |

The diagnostic places the ligand in the image nearest the original pocket,
fits the protein to the Apo input by all common Cα positions, then measures
the minimum heavy-atom RMSD over the five starting poses and their symmetry
mappings. Only after freezing all flags does the audit open the Holo
structures and repeat the global protein fit against each experimental
target. Neither comparison refits the ligand. All 30 experimental RMSDs
matched the prior measurements within 0.001 Å.

The three misses all came from GMPK. RbsB and LAO had no misses. The
[original study](bidirectional.md) found that all 15 initial predictions
were within 2 Å. If the initial predictions share an error, a good pose
could be flagged or an inaccurate pose could go undetected. The synthetic
wrong-start case in `tests/test_structure_accuracy.py` demonstrates both.
The diagnostic does not affect ranking. This replay cannot establish
accuracy on a new protein or replace fresh stability checks.

## Reproduction

Use the original separately stored `cpu-replay.zip` with the
[SHA-256 recorded for the window audit](window-audit.md). The script
checks member hashes, frame IDs and ligand images, then writes one JSON
record per rank grouped by protein.

```bash
scripts/in_docker.sh --offline python examples/structures/audit_poses.py \
  runs/structures/bidir3/cpu-replay.zip
```
