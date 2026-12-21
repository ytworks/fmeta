# Structure generation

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

Status: Accepted for CPU testing, pending GPU validation.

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
Sampling accuracy and GPU performance of the new pairs remain unverified.
