# Progress

Cross-session memory. Rules: `.claude/rules/progress-log.md`.
Older Change Log entries: `docs/progress/archive/change-log.md`.

## Product

**Goal** (2026-12-21, R12): five aligned protein structures from Apo or Holo.
Use offline Boltz-2 and funnel metadynamics for Apo to Holo. Remove the selected
ligand and bias the site for Holo to Apo. Keep binding free energy as a compatible task.

- Forward inputs are an Apo reference, FASTA, local MSA and SMILES. Reverse inputs are
  a Holo complex and an unambiguous ligand selection. Binding still accepts PDB + SDF.
- Soluble proteins in water, OPM-oriented membrane proteins in a bilayer built by
  `Modeller.addMembrane` after alignment. Keep the ligand in the forward simulation only.
- Select five reweighted representatives with independent stability checks. Keep original-site
  contacts for forward candidates and provide full-system energy ranking as an option.
- The compatible binding task retains its estimates, diagnostics and restart contract.
- OpenMM only: no input from other MD programs.
- Owner request 2026-11-17 (roadmap R11): the runs use NVIDIA's cuPotential plugin for OpenMM by
  default (`run.backend: auto`); OpenMM's own forces and integrator stay a complete, gated path.
- Owner request 2026-11-25: no limit of 40 ns, `run.length_ns` is 100 by default; the TYK2 and
  A2A examples run 5 × 100 ns with cuPotential for its speed and accuracy. Development in one
  session, the 8-GPU machine only runs (another session, on the branch of the PR).
- Hardware: an 8-GPU machine (since 2026-11-15). Everything except CI runs in the official
  Docker image (FM-D13).

## Current Status

R12 merged in PR #6 (421f9bc). FM-D19 amended for #7–#11 in PR #12. Both backends
passed the CUDA gates on a56530d. Long controls and independent accuracy remain pending.
In exploratory trials on 9e1e31f, neither trypsin direction beat the input, and no
forward system beat the initial predictions. See examples/structures/.
Earlier GPU checks covered single-system energy ranking. Offline Boltz-2
produced five 2PTN complexes. Both trypsin tasks and
OPM 5MZJ with 484 POPC completed 5 × 100 ns with cuPotential. All 15 exports
passed independent checks. The trypsin exports were farther from the target
than the starting models. After BEN removal the pocket opened substantially.
Reweighted representatives were sensitive to the replica and the time window.
Decisions: `docs/design/engine.md` (FM-D1..D18 Accepted; FM-D2, D4,
D5, D6, D7 and D9 to D18 amended since, see the Change Log). Merged: PR #1 (d4041f9; plan
`docs/plans/2026-11-15-gpu-validation-modes-benchmarks.md`) and PR #3 (c163eb2, `src/` as
80d7dc7 with the three review fixes; cuPotential as the default back end, owner request
2026-11-17, plan `docs/plans/2026-11-17-cupotential-backend.md`, roadmap R11; both examples ran
with it on 1c09775, before the fixes) and PR #5 (plan
`docs/plans/2026-11-25-cupotential-100ns-examples.md`): default length 100 ns (FM-D16, fourth
amendment); on its code b3a4a26 the GPU gates passed with both back ends and both examples ran
5 × 100 ns with the default back end (rows M5 and M6, the example READMEs).

| Milestone | Status |
|---|---|
| M0 Scaffold | Complete |
| M1 CVs and funnel walls | Complete; equal to numpy references and finite differences |
| M2 Bias engine, HILLS / COLVAR, restart | Complete; table equal to `openmm.app.Metadynamics`, restart byte-identical |
| M3 Analysis and the solvable toy system | Complete; toy dG0 within 0.5 kJ/mol of exact (4 × 40 ns, plateau mean). Headline since 2026-11-16 (FM-D9, third amendment): the mean over the second half of the run of dG0(t) from the bias, with a block error; on the toy mean error +0.32 ± 0.15 and +0.41 ± 0.15 kJ/mol (wells of 20 and 40 kJ/mol, 8 × 20 ns each; cross-check from the samples after the first 2 ns: −0.03 ± 0.15 and −0.11 ± 0.08), no well: 8 of 8 reported as no binding |
| M4 Automatic funnel, validation | Complete on synthetic pockets (direction ≤ 10°) |
| M5 System building, equilibration, workflow, CLI | Complete; PDB + SDF alone, with automatic clean-up |
| M6 Membrane | Complete on CPU: real `addMembrane` build (POPC, 108 lipids) and a short run; membrane-plane fit on synthetic helix bundles only |
| M7 Replicas, walkers, figures, `fmeta check` | Complete on CPU |
| Harness: CPU CI + GPU gates | Introduced 2026-11-15 (PR #1) |
| Official image, Docker-only execution (FM-D13) | In use on the GPU machine. The image built from 783ecff runs without the mounted source: `fmeta check --quick` on CUDA passed (17 items) and the 232 files and directories it wrote belong to the calling user (a check, not evidence; the same on 47e84f7). The same on 384538e (the code of c59ec99): 17 passed, 232 entries of the calling user, `fmeta` imported from the image. The same on 4f976cb, the final code with the review fixes: 17 passed, 234 entries of the calling user, `fmeta` imported from the image. The same on 7c731c5 (second review round) and on d4041f9, the final code with the fix of the third review round: 17 passed, 234 entries of the calling user each time; only documents and evidence changed after d4041f9. The CI job `docker` passed on 4f976cb, 5e03c02, 97bcd70 and d30d1e6; the publish workflow has never run |
| cuPotential plan M0: the image with the plugin (FM-D13, three amendments of 2026-11-17) | On the branch, not on `main`. Image 648480d3… of lock ee32ef34…: OpenMM 8.4.0, CUDA 13.4, `nv-openmm-plugin` 0.3.5, the MPS programs of driver 615.71.10; on this host (driver 595.99.02) a container loads the compatibility `libcuda` 615.71.10 and takes the MPS programs of the image. In it: `ruff check .` passes, `pytest` 193 passed; NVIDIA MPS works: 4 replicas at once on one GPU as clients of the daemon of `scripts/mps.sh`, with each back end (0.5 ns, exit 0); an MPS client has no OpenCL platform. The daemon runs with MPS protocol 3 (third amendment: with the default protocol it stopped answering at about 50 client starts): 120 replica processes on one daemon, up to 64 at once, every call of `fmeta run` with exit 0. In the image of the former lock 0b6c344f… (the same packages, without the MPS programs): `pytest -m slow` (7 passed), `openmm.testInstallation` (4 platforms); directories of OpenMM 8.6.1 load and run; a Context with the plugin steps on the rhombic dodecahedron and on a membrane box with the funnel forces and the bias; the parameters of the TYK2 ligand are identical to the old image (OpenFF and GAFF); GPU gates with stock OpenMM: all 18 passed on abd4548. In the image of the new lock: `pytest -m slow` 7 passed, and the GPU gates with stock OpenMM: all 18 passed on 565b359 |
| cuPotential plan M1: the back end as an option (FM-D18) | On the branch. `run.backend` (`openmm` by default, `cupotential`, `auto`), `src/fmeta/engine/backend.py`; a run keeps its back end, recorded in `run.yaml` and `device.json`; one gate record per back end, the one of cuPotential without speeds. With `run.backend: cupotential` (force and integrator of the plugin) the soluble test system (24062 atoms, 2 replicas on 2 GPUs) and the membrane test system (37401 atoms, built in the old image) ran, went on, were stopped by `docker stop` and went on to 1.5 ns (1503 lines in every HILLS); `--backend openmm` on them is refused (exit 1, no file changed). `ruff check .` passes, `pytest` 193 passed (the plugin is not used by the default tests). M2 (done): measured on the TYK2 and A2A examples built in the new image (88479 and 221068 atoms; the speeds of the plugin are in no tracked file); the plugin provides force, integrator and barostat for a soluble system, force and integrator for a membrane system (`CONFIGURATION`), and its integrator removes centre-of-mass motion only where the System asked for it. The GPU gates passed with these parts on the final code (row M4) |
| cuPotential plan M3: the check items of the back end (FM-D18) | On the branch. `fmeta check` has 19 items: new `backend` and `membrane_backend` (`auto` gives cuPotential where the plugin can take part; nonbonded energy ≤ 1e-4 and force ≤ 2e-3 against PME at a tolerance of 1e-6 in double precision, also with molecules moved by lattice vectors; CVs, walls and bias equal in the two back ends); `platform` makes 100 plugin steps of a PME system; the toy items run with the integrator of the back end; `toy_restart` and `production` require the binary checkpoint (`restored_from` in `device.json`); every test run is verified to have the back end asked for. On GPUs, item by item with `--backend openmm`, `cupotential` and `auto` (the code of that commit before it was committed; not a gate record): `platform`, the toy items, `prepare`, `equilibrate`, `backend`, `periodic_images`, `production`, `walkers`, `membrane_build`, `membrane_run`, `membrane_backend` all passed; forces of OpenMM within 3.1e-5 (energy) and 8.0e-4 (force), of cuPotential within 2.8e-6 and 4.5e-4; toy with the plugin's integrator −4.36 (samples) and −3.78 (bias) against −4.95 kJ/mol. NPT (8 × 1 ns per set, not a gate item): density within 0.6 and potential energy within 2.0 standard errors of stock; the kinetic temperature of the soluble system is 0.13 K higher with the plugin's integrator, origin not known. `ruff check .` passes, `pytest` 196 passed. Every item ran in the gates of the final code (row M4) |
| cuPotential plan M4: `auto` as the default (FM-D18) | On the branch; final code 80d7dc7 (1c09775 until the review of PR #3). `run.backend` is `auto` in the code, the presets and `docs/configuration.md`, and so for `fmeta check` and the GPU gates without `--backend`; a run in progress and the replicas of its work directory keep their back end. Benchmark sets: a work directory prepared for OpenMM is refused by a set that names no back end, with the way to go on (`run: {backend: openmm}` in `set.yaml`); a report names the back end of every replica and has a line for them (a mix is a diagnostic, every replica counts). On 1c09775: the GPU gates passed with both back ends (the records of that commit); `ruff check .` passes, `pytest` 197 passed (CPU, where `auto` gives OpenMM with its reason); `pytest -m slow` of `tests/test_system.py` and `tests/test_membrane.py` (the pipeline and the real `addMembrane` build, CPU): 3 passed, the other slow tests not rerun. The TYK2 example by the steps of its README with the default (88476 atoms, 5 replicas of 1 ns on 5 GPUs, `--mode parallel`): every `device.json` names cuPotential with force, integrator and barostat; `schedule.jsonl` has return code 0 for the five replicas; `fmeta status` and `fmeta analyze` ended with 0 (a value of 1 ns means nothing). The A2A example the same way (fetch to analyze; membrane, 221152 atoms, 5 replicas of 1 ns on 4 GPUs, four side by side and the fifth after them): every `device.json` names cuPotential with force and integrator; return code 0 for the five replicas in `schedule.jsonl`; every step from fetch to equilibrate, `fmeta status` and `fmeta analyze` ended with 0. The exit status of the `fmeta run` call itself was kept for neither example (the driver script overwrote its log). Review of PR #3 (three findings, read after the plan was called complete), each fixed in its own commit: `auto` gives OpenMM, with the reason, for a System whose constraints the plugin's integrator does not solve (39bf887; FM-D18, amendment; the rule held to the plugin on the GPU over 13 small systems); a new walker takes the back end of the walkers of its replica that hold hills, and another one by name is refused before a file is touched (1331049; FM-D18, second amendment; on the records, no walker added on the GPU); the build process of a benchmark ligand reads a `config.yaml` from before the key `run.backend` as the set does, as `openmm` (80d7dc7; it read the default and wrote it back, and the set then refused its own work directory; the test runs the real build). Each test failed on the code before its fix. On 80d7dc7: `ruff check .` passes, `pytest` 212 passed, the GPU gates passed with both back ends (bullet below; `auto` still gives cuPotential on both test systems), CI is green. Not run again on 80d7dc7: the two examples, `pytest -m slow` |
| GPU plan M0: first gate record (R1) | Complete: all 16 gates on 2c4ad4e; the fmeta inside the image runs without the mounted source (quick check on CUDA, not evidence) |
| GPU plan M1: run modes and the scheduler (R7, FM-D14) | Complete: all 18 gates on 8d1f10a; `docker stop` and continuation checked on the trypsin run |
| GPU plan M3: official presets and the configuration reference (R9, FM-D16) | Merged: `fmeta init --preset`, `preset:` in a configuration, `docs/configuration.md`. GPU gates passed on 47e84f7 |
| GPU plan M2: real inputs (R8, FM-D15) | Merged, both parts. Membrane part: `fmeta split --drop`, kept components are receptor, orientation warning, membrane box 8% above the box rule. Protein part: chain gaps capped (NME / ACE), caps and protonation states of the input kept, kept hetero in their own chain, `info.protein_input` in `prepared/report.json`. `pytest` 128 passed. GPU gates passed on 47e84f7; the real `addMembrane` test (`-m slow`) not rerun. On real files (GPU, 200 ps of free equilibration, zero wall energy): 3PTB, 4GIH, the prepared TYK2 protein of the Schrödinger set; protein model alone on both A2A files |
| GPU plan M5 infrastructure: `fmeta benchmark` (R10, FM-D17) | Merged: `fmeta benchmark prepare`, `run`, `status`, `report`; sets `examples/benchmarks/tyk2` (10 ligands) and `a2a` (8 ligands) with experimental and FEP+ values; reports to `bench/reports/` without a verdict, checked by `scripts/verify_bench_results.py`. Tested on a synthetic set with a local source. On the merged code both real sets download and build: TYK2 pilot 86–91k atoms (eeb5302), caps and histidine states of the FEP+ input kept; A2A pilot 116–117k atoms (c41c08b; 228 POPC, box 12.74 × 6.69 × 13.9–14.1 nm), superposed at 0.112 nm, HIS 264 / 278 doubly protonated as in the file, gap capped, sodium kept (set READMEs). The pilot runs and the whole sets are under M7. GPU gates passed on 47e84f7 |
| GPU plan M4: trypsin-benzamidine (R2), the run length and the scan of the bias | Defaults from the scan by its rule (FM-D16): the setting `sig2` (`metad.sigma_s` 0.05 and `sigma_rho` 0.1 nm; bias factor 10 and height 1.5 kJ/mol stay) and `run.length_ns` 40, with 2 of 5 replicas passing the convergence check of that time; the length is 100 ns since 2026-11-25 (owner, no limit of 40 ns; FM-D16, fourth amendment). Read without a verdict, with the headline of the third amendment of FM-D9: dG0 −28.3 kJ/mol, 95% interval −66.9 to 10.4, replicas −78.2 to −4.6 (experiment −26.8 to −30.5, not used). The six settings of the scan give −14.9 to −29.1 kJ/mol at 40 ns with this headline; with the estimate from the samples, the headline when the scan was read, −2.9 to −28.0: the value depends on the bias setting, and two mean-force estimators over the pooled replicas did not reduce that (spread 25.1 kJ/mol against 32.8 and 42.0; FM-D16, third amendment). R2 is reworded: the value with its interval. The example ran again by its README steps with the defaults, one replica after another on one GPU (47e84f7, 5 × 40 ns, exit 0, `docker stop` and the same command twice): dG0 −44.04 kJ/mol, 95% interval −80.51 to −7.57, replicas −85.3 to −10.9; the ten replicas of both runs −36.16 (95% −57.42 to −14.90). R2 is closed as reworded |
| GPU plan M5: kinase example (R10) | TYK2 with ejm_46 from PDB entry 4GIH (`examples/tyk2_ejm46`, 88476 atoms). Run from its README with the defaults (5 × 40 ns, 47e84f7, the five replicas on one GPU with MPS), headline of the third amendment of FM-D9: dG0 −14.85 kJ/mol (−3.55 kcal/mol), 95% interval −26.60 to −3.11, replicas −29.00 to −3.97, rebinding events 5, 0, 1, 1, 1; experiment −47.3 kJ/mol, outside the interval. Reported as measured in the README. At 100 ns with the default back end (PR #5, b3a4a26, 88488 atoms, the five replicas on three GPUs with MPS 2/2/1, every replica cuPotential with force, integrator and barostat, 100 000 hills, return code 0): dG0 −25.63 kJ/mol (−6.12 kcal/mol), 95% interval −47.12 to −4.13, replicas −47.51 to −1.09; experiment 0.2 kJ/mol below the interval; the same runs cut at 40 ns −28.52 (−13.67 ± 7.04 from the OpenMM run of 40 ns) |
| GPU plan M6: GPCR example (R3) | `examples/a2a_theophylline` (OPM file of 5MZJ): builds without a workaround (221110 atoms, gap LEU208–GLU219 capped, sodium ion kept, 4 disulfide bonds, funnel into the extracellular water, no error in the validation); equilibrated with the 2 ns free stage; membrane production works (5 replicas on one GPU with MPS, about 506 ns/day in total). That run (former default bias) was stopped at about 11 ns when the defaults changed. Run again from its README with the defaults (5 × 40 ns, 47e84f7, 221101 atoms, the five replicas on one GPU with MPS at 106–107 ns/day each, exit 0, one `docker stop` and the same command): dG0 −18.64 kJ/mol (−4.45 kcal/mol), 95% interval −33.31 to −3.97, replicas −33.60 to −4.60, rebinding events 2, 7, 1, 3, 9; the measurement on the simulated construct is −33.0 kJ/mol, all measurements −33.0 to −27.0, inside the interval at its lower end. The site is closed for a 0.3 nm probe in the crystal structure; theophylline left and came back in every replica. R3 is closed. Reported as measured in the README. At 100 ns with the default back end (PR #5, b3a4a26, 221122 atoms, one replica per GPU on five GPUs, every replica cuPotential with force and integrator, 100 000 hills, return code 0): dG0 −17.99 kJ/mol (−4.30 kcal/mol), 95% interval −38.91 to 2.92, replicas −41.95 to 1.68; all measurements inside the interval; the same runs cut at 40 ns −9.72 (+8.92 ± 5.91 from the OpenMM run of 40 ns) |
| GPU plan M7: benchmark runs (R10) | Pilots (3 ligands per set, 5 × 20 ns, former default bias, commits eeb5302 and f2ea653): the TYK2 pilot is complete (15 runs) and its report is committed as a pilot (`bench/reports/2026-11-16-45055cc99-tyk2`: dG0 −18.96, −11.14 and −23.71 kJ/mol for ejm_44, ejm_31 and ejm_46 against −31.05, −39.92 and −47.32 from experiment; 95% intervals 19 to 62 kJ/mol wide); the A2A pilot is complete (15 runs) and its report is committed as a pilot (`bench/reports/2026-11-16-80bf2209b-a2a`: dG0 −52.81, −65.99 and −90.40 kJ/mol for 4q, 4d and 4e D against −37.18, −43.95 and −50.52 from experiment; 95% intervals 29 to 76 kJ/mol wide; 9 of the 15 replicas left the site once in the 20 ns, 1 of them came back, 6 never left). Both pilot reports hold the headline of the first amendment of FM-D9 (from the samples; `bench/reports/README.md`). The whole sets ran with the defaults from 47e84f7 in fresh work directories (TYK2 10 ligands, A2A 8 ligands, 5 × 40 ns, 90 replicas, every one to its end, both exit 0); reports by the code of 7386d28: `bench/reports/2026-11-16-7386d2881-tyk2` and `-a2a`. Agreement with experiment in kcal/mol, fmeta / FEP+. TYK2: MUE 3.60 / 0.37, offset removed 1.81 / 0.35, Pearson r 0.15 / 0.96; every ligand above experiment (+1.0 to +6.9); experiment inside the 95% interval for 5 of 10; 47 of 50 replicas with a return to the site. A2A: MUE 4.34 / 0.74, offset removed 3.49 / 0.79, Pearson r 0.57 / 0.79; 6 of 8 below experiment (4d −12.0, 4e D −9.3); experiment inside the interval for 7 of 8; 25 of 40 replicas without a return. Intervals 4.3 to 16.4 (TYK2) and 7.0 to 28.9 kcal/mol (A2A) wide against experimental spans of 4.3 and 3.2. R10 is closed. Reported as measured (set READMEs, `README.md`) |

- All 20 GPU gates passed on each back end on clean a56530d, including 27 GPU tests
  and the 19 individual items of `fmeta check`. Both records used the official MD
  image on two GPUs, driver 595.112.07, compatibility `libcuda` 615.71.10.
  - `bench/results/2026-12-28-a56530dba-cupotential-gpu-gates.json` (default `auto`)
  - `bench/results/2026-12-28-a56530dba-gpu-gates.json` (explicit `openmm`)
- Review of PR #1: three rounds, 9 findings, each fixed in its own commit (FM-D5, FM-D9, FM-D10,
  FM-D11, FM-D15); all 9 threads answered and resolved.
- Function checks on real systems (783ecff, GPU, short runs): every function of PR #1 that the
  gates do not reach has run once (table in `README.md`); one defect, fixed in c59ec99.
- Other checks on `main`, in its image (lock d061e45a…): `ruff check .` and `pytest` (175
  passed) on d4041f9. Operation on a CPU platform is not guaranteed (owner, 2026-11-16, FM-D12):
  `fmeta check --platform CPU` last ran on the source of 2c4ad4e.
- [PR #12 checks](https://github.com/ytworks/fmeta/pull/12/checks) cover Python 3.10 and 3.12, the official image and the offline Boltz-2 image.
- Not verified yet:
  - a binding free energy of a real system with a narrow interval (95% intervals in kJ/mol:
    trypsin −66.9 to 10.4 and −80.5 to −7.6 in two runs, and the value depends on the bias
    setting; TYK2 with ejm_46 −26.6 to −3.1 at 40 ns with OpenMM, −47.1 to −4.1 at 100 ns with
    cuPotential; A2A with theophylline −33.3 to −4.0 and −38.9 to 2.9; the 18 ligands of the
    benchmark sets: intervals 18 to 121 wide);
  - the benchmark sets with the cuPotential back end or at 100 ns: every report is from OpenMM's
    own forces at 40 ns;
  - settings chosen for accuracy (walkers in the defaults, bias): deferred by the
    owner; reading HILLS with PLUMED itself; the publish workflow; a walker added on the GPU.
- Known gaps: ligand protonation is taken from the SDF as drawn (R5); unresolved loops are not
  modelled; non-protein components are removed unless listed in `system.keep_hetero`; a
  directory prepared before 2026-11-16 keeps periodic funnel walls and must be prepared again;
  the scatter over seeds of the gate `toy_free_energy` (10 ns, estimate from the samples) is
  not measured: the gate's seed gives 0.19 kJ/mol with OpenMM and 0.59 with cuPotential (FM-D12).
- The 8-GPU host runs the official image with its compatibility libraries.
  WSL2 with Windows driver 610.88 remains outside the supported configuration
  for CUDA 13.4 (FM-D13, fifth amendment).

## Change Log

### 2026-12-28 — [progress] Both CUDA backends passed the formal gates on a56530d
- What: All 20 gates passed for cuPotential and OpenMM on two idle RTX PRO 6000 GPUs
  in the official image. Each run passed 27 GPU tests without skips and all 19 check
  items. The same source passed 346 default CPU tests and 7 slow structure tests.
- Why: Cover the reviewed implementation, including two-GPU recovery of one missing
  validation repeat. These checks do not establish structure accuracy.
- Refs: #11, PR #12, FM-D19, bench/results/index.json (a56530d), docs/gpu-runbook.md.

### 2026-12-28 — [amendment] Separate selection experiments from the product
- What: Keep automatic TP, equal trajectory shares and WT representatives in fmeta.
  Move alternative windows, MBAR, ESS, opening, crossWT and re-selection to examples.
  Solve only the chosen MBAR window with the production spline. Resolve devices per call
  and require an explicit target for each experiment. Two CUDA tests cover missing repeats.
- Why: Unverified methods need a separate publication directory. Unused windows, the
  original device schedule and obsolete target files must not block a comparison.
- Refs: #11 findings 2–3, FM-D19, examples/structures/selection_experiment.py.

### 2026-12-28 — [amendment] Select a complete noncovalent ligand
- What: Accept detached amino acids and connected peptides. Explicitly selected Holo
  evaluation residues share one template and are excluded from the protein fit.
- Why: Polymer membership cannot be inferred from a chain ID alone. Incomplete bond
  lists can be resolved from geometry when the original edges and ligand template agree.
- Refs: #11 review findings 4–5, FM-D19, tests/test_structure_inputs.py and test_structure_accuracy.py.

### 2026-12-28 — [amendment] Match the two metal control compositions
- What: Selection v3 records the requested metals and other retained groups. Screen both
  compositions before preparation and keep identical, validated prediction slots. Track
  specific direct donors and flag ions without direct protein coordination.
- Why: A composition-blind cache could select an invalid control. A backbone atom could
  mask a displaced side chain, while an outer-sphere ion always failed.
- Refs: #11 review finding 1, FM-D19, tests/test_boltz.py.

### 2026-12-28 — [progress] Shared GPU checks for the directional workflows
- What: On efc6c76 in the official Docker image, all 25 GPU tests and all 19 items of
  `fmeta check` per backend passed on CUDA with no skips. On two RTX PRO 6000 GPUs,
  cuPotential and OpenMM each restored one missing repeat in a synthetic re-selection,
  preserving the other 19 repeats and both production checkpoints.
- Why: Verify parallel execution and recovery without measuring structure accuracy.
  All eight GPUs had other jobs. The formal records require two idle GPUs and remain pending.
- Refs: #11, FM-D19, tests/test_directional_dynamics.py, docs/gpu-runbook.md.

### 2026-12-28 — [progress] CPU checks and historical accuracy
- What: official Docker CPU suite passed (325), including paired re-selection with a missing
  repeat. Scoped slow checks covered water and POPC, fixed Boltz predictions and MD controls.
  Replayed 78 trypsin traces, 60 large-motion candidates, 120 repeat decisions and 30 poses.
- Why: WT missed the closest reverse frame and lost to uniform sampling on all three pairs.
  Late candidate means improved on RbsB and LAO but worsened on GMPK. New stability checks,
  long controls, the independent case and both GPU gates remain pending.
- Refs: #7–#11, examples/structures/{trypsin,window,pose}-audit.md, compare_accuracy.py.

### 2026-12-28 — [amendment] R12 structure accuracy and repeatable comparisons
- What: bounded Boltz batches, local metal placement, connected ligands, seeded dynamics,
  chain imaging, height control, multi-device scheduling, symmetric pose and contact checks,
  explicit re-selection, experimental MBAR, ESS, opening and crossWT, matched control reports.
- Why: the old forward selections lost accuracy and reverse selections missed open frames.
  Require forward gains over both Boltz and MD. Keep the default selector pending evidence.
- Verified: offline CPU replay of trypsin and three protein pairs. GPU tests not run here.
- Refs: #7–#11, FM-D19, docs/plans/2026-12-28-apo-holo-corrections.md, examples/structures/*-audit.md.

### 2026-12-22 — [progress] R12, three production ensembles
- What: Ran 15 independent 100 ns replicas on 9e1e31f. All 15 exports passed stability checks and independent replay. Matched-site trypsin RMSDs decreased versus earlier exports, but none beat the input.
- Why: Distinguish stability and small absolute deviations from movement toward the opposite crystal. Replica disagreement makes all three outputs exploratory.
- Refs: PR #6, FM-D19, examples/structures/ensemble-production.md.

### 2026-12-21 — [progress] R12, GPU gates and short directional checks
- What: All 20 gates passed with each back end on clean 9e1e31f. Real offline prediction and both trypsin directions ran on cuPotential, including 12 unbiased candidate checks each and matched ordinary MD.
- Why: Confirm GPU operation and measure movement relative to the input. The mean of five was farther from the target in both 1 ns trials.
- Refs: PR #6, FM-D19, bench/results/index.json (9e1e31f), examples/structures/README.md.
