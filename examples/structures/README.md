# Short structure generation checks

Run from the repository root. Both files request one 1 ns replica with a
production snapshot every 10 ps. The normal equilibration stages are retained.
Omit the `run` block for five 100 ns replicas, saved every 100 ps. Start a fresh
work directory when changing the inputs or the sampling protocol.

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
