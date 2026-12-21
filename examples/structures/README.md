# Short structure generation checks

Run from the repository root. All three examples request one 1 ns replica with a
production snapshot every 10 ps. The normal equilibration stages are retained.
Omit the `run` block for five 100 ns replicas, saved every 100 ps. Start a fresh
work directory when changing the inputs or the sampling protocol.

See [production results at 5 × 100 ns](production.md) for the comparison
of the five selected trypsin structures with the experimental targets.

## Trypsin with benzamidine, Apo to Holo

Copy the [configuration](trypsin/apo-to-holo.yaml) to `runs/structures/trypsin/`.
Place the Apo structure `2ptn.pdb`, its mature sequence `trypsin.fasta` and a
local alignment `trypsin.a3m` beside it. The first row is the query, followed
by aligned sequences. Verify that the protonation state in the template is the
one you intend to simulate. Leave 3PTB out of the inputs for later comparison.

```bash
cache="$HOME/.cache/fmeta/boltz2"
scripts/in_docker.sh --prepare-boltz "$cache"
scripts/in_docker.sh --boltz "$cache" --gpus 0 fmeta auto \
    runs/structures/trypsin/apo-to-holo.yaml -o runs/structures/trypsin/work
```

The separate model preparation step needs internet access. The inference
container mounts the cache read-only, has networking disabled and reads the
local alignment. Its `work/boltz/` directory holds the prediction manifest and
models. The aligned complex is in `work/inputs/protein.cif` and `ligand.sdf`.
The initial binding site is defined by the selected prediction.

For a cached image built before the Triton compiler was included, rebuild once
and verify the runtime toolchain without inference or a GPU.

```bash
scripts/in_docker.sh --build --boltz "$cache" /opt/boltz/bin/python docker/check_boltz.py
```

## Trypsin without benzamidine, Holo to Apo

Place the original [3PTB complex](https://files.rcsb.org/download/3PTB.pdb)
in `runs/structures/reverse/3ptb.pdb`. The [configuration](trypsin/holo-to-apo.yaml)
selects BEN on chain A, residue 1. The workflow identifies its contact residues
before removing it. No ligand force field, Apo reference or MSA is needed.

```bash
cp examples/structures/trypsin/holo-to-apo.yaml runs/structures/reverse/
scripts/in_docker.sh --offline --gpus 0 fmeta auto \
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
scripts/in_docker.sh --offline --gpus 0 fmeta auto \
    runs/structures/a2a/holo-to-apo.yaml -o runs/structures/a2a/work
```

Inspect the removed residue and its contacts in `work/prepared/report.json`.
The site Cα pairs and initial widths are in `work/prepared/meta.json`.
If the site is too small or symmetric, choose two pairs of opposing Cα groups
with [input.pocket_groups](../../docs/configuration.md#structure-generation).

## Inspect the five candidates

Both tasks write `work/structures/rank_01.pdb` through `rank_05.pdb`,
`ranking.csv` and `summary.json`. The rank is based on the full system
potential before removing the environment for export. The PDB contains
the protein alone. Each row points to the replica, walker, one-based frame
and step in the saved production trajectory. For a short run, check the
selection, alignment and resume behaviour. Assess conformational sampling
against held-out structures with independent runs and an unbiased control.

## GPU observations on 2026-12-21

The tests below used a single 1 ns production trajectory per system, saved every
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
