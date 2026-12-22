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

- Apo to Holo uses local MSAs and SMILES in Boltz-2. Only the fit uses Apo coordinates.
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
ensembles, prepare the selected Boltz-2 models separately in confidence order
after one offline prediction. Each model has its own identity, topology, box,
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
fraction of predicted pairs within 0.5 nm. The zero-wall condition limits the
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
to retain at least 30% of predicted pairs and show ligand pose RMSD at most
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
retained residue means any heavy-atom contact under 0.45 nm, a broader test
than preserving a particular predicted atom pair. A metal comparison repeats
both arms with the other composition and newly equilibrated solvent. These
comparisons describe sampled behaviour and do not enter the ranking.
