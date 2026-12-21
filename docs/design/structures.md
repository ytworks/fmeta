# Structure generation

### FM-D19 — Generate protein conformations in the input coordinate frame

Status: Accepted (owner request, 2026-12-21). Sampling quality awaits validation.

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

The site partition is inspired by [EDES](https://doi.org/10.1021/acs.jcim.8b00730).
The [adenylate kinase comparison](https://doi.org/10.3390/molecules31203686)
motivates testing for excess opening as well as coverage. The automatic distance
construction is a hypothesis to test against held-out structures.
