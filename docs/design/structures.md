# Structure generation

New `fmeta apo-to-holo` and `fmeta holo-to-apo` runs use the
[ensemble amendment](#fm-d19-amendment--independent-starting-models-and-local-pocket-observables).
The original design below applies to earlier single-system directories and
explicit `ensemble: false` runs. See the [commands and settings](../configuration.md#structure-generation).

### FM-D19 — Generate protein conformations in the input coordinate frame

Status: Accepted (owner request, 2026-12-21). The [trypsin comparison](../../examples/structures/production.md)
shows substantial pocket distortion after ligand removal. Broader validation remains open.

The task selects the experiment. Older configurations continue to mean binding
free energy. The two new tasks keep the same production defaults of five independent
100 ns replicas and cuPotential where available. A membrane reference is already
oriented by OPM. Align the predicted protein and ligand together before adding lipid.
Keep the original reference for the final Cα fit.

- Apo to Holo uses local MSAs and SMILES in Boltz-2. The Apo coordinates define the reference frame and retained components.
  Pool frames with heavy-atom contact to the original site inside the funnel pocket.
- Holo to Apo removes the specified ligand before parameterisation. Its contacts
  define a fixed site. Divide the site's Cα atoms at the mean along each of the first
  two principal axes. Bias the resulting two distances between geometric centres.
  This allows the existing GPU centroid force and two-dimensional spline to be reused
  without requiring a reference Apo conformation. Keep the nonperiodic CV convention.
  No funnel walls or radial hill reflection apply to these distances.
- Both paths rank saved production frames across replicas and walkers by the physical
  potential of the same system including solvent, ions, lipids and any ligand.
  Exclude the sampling potential and walls using force groups. Export the five lowest
  eligible samples without clustering. Solvent fluctuations can dominate this ranking.
  The output is a set of candidates and carries no equilibrium population estimate.

### Choosing ligand-free coordinates

[EDES](https://doi.org/10.1021/acs.jcim.8b00730) partitions a pocket with inertia
planes and biases its shape through contacts and size. Its original application
starts from Apo. We borrow the partition idea for sampling after ligand removal.
For this use case, a contact sum across two halves would evaluate many atom
pairs. Each of our two distances needs two equal-weight centroid sums and one
distance. Group assignment happens once. Unlike a fit to a target Apo structure,
this construction needs only the starting complex. The lower operation count
is a design rationale. The [short GPU runs](../../examples/structures/README.md#gpu-observations-on-2026-12-21)
exercise the implementation. Relative performance and conformational coverage
across different proteins remain open questions.

An automatically selected width can miss a side-chain rearrangement or movement
of an entire domain. The [adenylate kinase comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC13707528/)
also found excessive opening with some distance coordinates. Compare with
held-out structures and unbiased trajectories at matched lengths. Assess pocket
and global Cα RMSD after fitting, and check the distributions of both widths for
excess opening. Record results separately for all frames and the five exports.
An energy rank alone does not establish that a sampled conformation is native.

### Reproducibility

The [Boltz-2 input contract](https://github.com/jwohlwend/boltz/blob/v2.2.1/docs/prediction.md)
uses an explicit local alignment for every chain. The optional Docker target
isolates its interpreter from MD. Regenerate the inference dependency lock after
changing `docker/boltz.in` with
`docker build --target boltz-lock --output type=local,dest=docker .`.
The model downloader checks the weights and molecule archive before extraction.
The prediction manifest covers the sequence, alignment and model hashes, SMILES,
seed and output files. Changing these inputs invalidates cached predictions.

The prepared identity covers the input hashes, reference coordinates,
site definition, force field, atom order, bias settings and trajectory layout.
The per-frame energy, CVs and DCD are checkpointed together. Export checks
the replica and walker set, frame counts, step times and measured CVs against
the coordinates before replacing any prior results.

### FM-D19 amendment — Independent starting models and local pocket observables

Status: Accepted. [Short GPU checks](../../examples/structures/README.md#gpu-checks-of-the-ensemble-workflow) exercised the default workflows. The [5 × 100 ns trials](../../examples/structures/ensemble-production.md) reduced mean deviations relative to earlier exports. Neither trypsin direction improved on the input. General accuracy remains open.

The direction determines the command, inputs and model requirements. For forward
ensembles, prepare the selected Boltz-2 models separately in batch order,
then by confidence within each batch. Each model has its own identity, topology, box,
solvent, contact list and equilibration. Absolute potential energies across such
systems cannot be pooled. During heating and release a weak flat-bottom distance
restraint protects the closest predicted contact to each contacting residue.
It scales with the positional restraints and vanishes before the free stage.
Keep supported monatomic structural metals from the input in the simulation.
Other cofactors still require explicit names and supported parameters.

For reverse ensembles the two original widths remain available. The default
combines mean smooth non-neighbour pocket contacts with water coordination
per pocket residue. The alternative combines side-chain χ1 changes with Cα
radius of gyration. Both use the existing bias grid and spline. Protein CVs
remain nonperiodic. Only the local water observable uses periodic nonbonded
distances, switched to zero by 0.5 nm within half the cell widths. A molecule
crossing a box face must still contribute to the hydration shell, without bonding
all water to the protein. This narrow exception does not affect the funnel.
The test cases use explicit analytical references and finite differences.
The short checks exercised contacts and hydration. The alternative torsion and radius pair still needs real-system GPU validation.

### Pilot and production

Allocate the requested replica count across at most five confidence-ranked
forward starts, with a separate bias for each replica. A reverse run has one
start. Save full solvated periodic frames so a selected configuration can
restart with its original water, ions, lipids and ligand. Shared-bias walkers
are outside this estimator's scope.

Run an independent unrestrained NPT pilot from each equilibrated state.
Production starts from that same state with fresh velocities. By default the
pilot sets each hill width to the sample standard deviation of the corresponding
CV, bounded between half and twice its configured width. Cap the initial
height at 0.2 RT and multiply by the smaller ratio of observed spread to
configured width, clipped to [0.25, 1]. These bounds limit the initial forcing
on little-used coordinates. A short pilot cannot establish the full range of a CV.
Inspect `equil/pilot.json` and the counts of samples outside the grid.

### Conditional weights and representatives

Replay each replica's HILLS on its actual grid, including the reflection setting
and the conversion from stored heights to deposited heights. At each saved
frame use the COLVAR bias immediately **before** depositing the contemporaneous
hill. Include the remaining hills when checking against the final checkpoint.
The [Tiwary–Parrinello estimator](https://doi.org/10.1021/jp504920s) gives
the approximate log weight `(V − c(t)) / RT`. With `z = V / ((γ − 1) RT)`,
compute `c(t) / RT = log(∫ exp(γ z) / ∫ exp(z))` by trapezoidal integration
over both grid axes. The CV density already incorporates radial degeneracy.
The recorded physical potential is retained for provenance.

For the forward task require `lower ≤ s ≤ inflection`, a heavy-atom contact
under 0.45 nm to the original site, zero wall energy and the configured minimum
fraction of initially contacting residues with a heavy-atom contact within 0.5 nm. The zero-wall condition limits the
claim to that subset. Reverse runs have no ligand or wall. Use the latter half
of each trajectory unless fewer than five eligible frames remain across all
runs. In that case report the fallback to the whole trajectory. Normalise
within each represented replica and mix these distributions equally. This is a
coverage convention across separately prepared systems. It gives no relative
thermodynamic probabilities for the starting models.

Use the union of initial pocket positions in sequence order. The distance
between frames combines global fitted Cα displacements, changes in pairwise
pocket Cα distances and changes in side-chain heavy-atom centroid vectors
relative to their Cα atoms. Each available block contributes equally to the
squared distance after normalisation by its number of sites or pairs.
Weighted k-medoids selects actual production snapshots. On large inputs,
restrict candidate centres to weighted quantiles and score them against all
positive-weight observations. The deterministic search is approximate.

### Independent stability checks and interpretation

Restart each candidate with fresh velocities in unbiased NPT, removing the
sampling bias, funnel and temporary restraints. By default both 100 ps repeats
must have mean pocket Cα RMSD at most 0.25 nm after a global fit to the
candidate. Forward runs also require at least 70% of snapshots in each repeat
to retain at least 30% of initially contacting residues and show ligand pose RMSD at most
0.3 nm. Prioritise passing candidates when minimising the mean distance to
the nearest of five representatives. Flag any supplements needed to reach five.
Order by pass status and then by assigned weight. The exported coordinates
come from the original trajectory. The checks are short local stability probes.

Compare assignments at fixed representatives across replicas and time halves.
Report total variation, replica support and Kish effective sample size. The
latter measures weight concentration and ignores time correlation. A shift
above 0.25 in total variation triggers a warning. Early transients, poor grid
coverage and slow motions orthogonal to the bias can all affect the result.
Even `checks_passed` gives no guarantee of equilibrium or experimental accuracy.

The optional evaluation opens its held-out target only after publication.
Compare the input, each prepared and equilibrated start and each ranked PDB
on common unambiguous Cα positions. The global fit also applies to the pocket.
Internal pocket distance errors complement that measurement when at least two
sites match. Report absolute RMSD improvement over the input and omit percentage
changes below 0.01 nm baseline RMSD.

The optional ordinary MD control starts from the same equilibrated state with
fresh velocities. Compare raw, unfiltered frame averages at matched production
length and frame count. Record any step offset caused by rounding. Here a
retained residue means any heavy-atom contact under 0.45 nm. A metal comparison repeats
both arms with the other composition and newly equilibrated solvent. These
comparisons describe sampled behaviour and do not enter the ranking.

### FM-D19 amendment — Accuracy and reproducible selection (2026-12-28)

Status: Accepted. Both backends passed the [formal CUDA gates](../../bench/results/index.json)
on a56530d. Independent structure accuracy remains unverified.
Issues #7–#11. See the [evaluation protocol](../plans/2026-12-28-apo-holo-corrections.md).

The primary objective is accuracy against the original experimental endpoint.
No forward selection change is promoted without improvement over both raw
Boltz-2 predictions and matched ordinary MD. The historical tests failed to
show that improvement. The default remains TP, equal contributions from
represented trajectories, automatic window and WT medoids. Excluding invalid
frames and correcting chemical equivalences apply to every method.

#### Inputs, state identity and execution

- Predict in bounded offline batches. Accept the first distinct models with
  valid connectivity, stereochemistry and placement, breaking ties by the
  recorded model order. Keep one stereoisomer across starts. Log every attempted
  prediction and reuse verified batches. Limit seed changes to prediction
  retries. Store the normalised retention settings and any paired composition
  in selection v3. Screen both arms together before preparing either one.
  Recheck frozen predictions without changing their order or replacing them.
- Move each retained component using a fit to at least three noncollinear
  matched backbone atoms within 0.6 nm. Reject heavy-atom distances under
  0.17 nm for supported monatomic ions or 0.20 nm otherwise. Match donors
  within 0.32 nm by residue, atom name and element. Use the nearest oxygen
  for interchangeable Asp OD1/OD2 or Glu OE1/OE2 pairs. Reject a missing
  donor or a distance change above 0.06 nm. Without direct donors, require
  the same local anchors and clearance and record a coordination warning.
  These are geometric input screens with no energy model.
- Reverse ligand selection accepts a free amino acid or a whole connected
  peptide. Distinguish explicit links from inferred peptide bonds across
  a chain gap. Reject ambiguous or disconnected groups and external covalent
  links. Exclude all selected residues from protein alignment in both directions.
  Forward evaluation can fill missing bonds only when the resulting graph
  agrees with recorded edges and the stereochemical ligand template.
- Reassemble disconnected protein chains using the initial short-contact tree
  for nonperiodic pocket geometry, including the equilibrated state and
  trajectory readback. On the tested OpenMM version the outer context already
  groups the chains linked by the inner CV forces. Test this explicitly, with
  water separate. Keep the existing periodic local water term.
- Derive independent streams from the configured seeds and start or replica
  indices. Zero retains automatic MD seeding. Preserve the requested height
  with `adapt_height: false` while adapting widths. Record the requested and
  applied bias, interval and pilot seed. Compare heights on separate runs.
- Use the existing job scheduler for independent starts, candidate challenges
  and ordinary MD replicas. The parent verifies identities and publishes the
  combined result. An interrupted candidate can reuse individual complete
  repeats. A validation key covers the actual frame, box, start system, seed,
  pocket, duration and recorded backend. Old forward scalar traces cannot
  provide symmetry-aware displacements and are ineligible for reuse.

#### Numerical controls

Replay the entire bias history even when a frame falls outside its grid.
Exclude such snapshots from estimation and selection. Count excursions
among both hills and saved frames. Truncating an integral to visited bins
would make it depend on the observed path. The full-grid TP approximation
remains sensitive to the size of low-bias regions at finite times. It does
not establish a stationary density there. Do not add an extra wall factor
to a free-energy estimate that already samples the restrained system.

The [offline comparison script](../../examples/structures/selection_experiment.py)
owns the experimental estimators, shortlists and selectors. The product
always uses TP with equal trajectory contributions and WT medoids.
Resolve the window from eligible frames before fitting MBAR. Fit each
trajectory only in the requested window, using all its in-grid snapshots.
Use occupied slices from a uniform partition of about 250 ps, capped at 300.
Evaluate midpoint biases with the engine's natural bicubic spline and all
earlier deposits, including those before the window. Fail on non-convergence
in the requested window. Report full and split diagnostics using TP.
MBAR assumes overlap and a slowly varying bias. Condition on the same wall, pocket
and contact criteria, then normalise. In the ESS arm mix each contributing
trajectory in proportion to `1 / sum(p_i²)` for its conditional frame weights.
This limits the effect of a singleton when other replicas have support, but
can concentrate mass in one trajectory. Report the actual shares. Neither
ESS nor relative model populations are corrected for time correlation.

#### Experimental selection and scoring

The experimental reverse opening shortlist keeps five WT medoids. Split
the input-matched protein Cα atoms at the mean along their first principal axis.
Rank frames by increasing separation of those groups, decreasing contacts
and increasing hydration. In the highest combined quartile take up to one
weighted medoid per trajectory, visiting the best ranks first. Fill vacant
slots from the ten WT medoids. Lobe separation is a proxy for domain opening
and can miss a hinge motion transverse to the main axis. Record separation,
contacts and hydration for all ten candidates. Validate all new candidates.

CrossWT exhaustively compares five-member subsets of passing candidates
from a pool of at most ten. Minimise weighted nearest-representative distance
excluding representatives from the frame's own trajectory. Charge the
maximum pair distance plus 0.1 nm for a missing alternative. Report the WT
and crossWT frame IDs, times and overlap. CrossWT requires at least two
contributing trajectories among passing candidates.

Use the nearest periodic ligand image and minimise pose error over allowed
heavy-atom graph symmetries, retaining stereochemistry and terminal resonance
equivalence. Apply the protein's rigid transform to both partners. Only the
auxiliary pocket-fit statistic changes the alignment. Report the nearest
starting pose and cross-trajectory residue agreement as diagnostic data.
An initially incorrect pose may attract every replica.

Publish the five protein PDBs with paired ligand SDFs before reading the
evaluation target. Use the common Cα set for fitting. For forward evaluation
with an observed ligand define the site by its 0.45 nm experimental contacts.
For reverse evaluation retain the site of the removed ligand. Score every
stage and both endpoints on the same matched residues. The expected mean
of a uniform five-member subset equals the mean of all passing candidates,
and is undefined with fewer than five passes.
