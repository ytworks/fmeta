# Five trypsin structures from the full 100 ns

Using all 100 ns lowered the mean pocket Cα RMSD in both directions on
these trajectories. Most of the selected frames came from the first 10 ns.
The mean pocket Cα RMSD to the target MD endpoints remained higher than
at the matched equilibrated starts. This is a retrospective sensitivity
analysis of the [same production runs](ensemble-production.md) at
`9e1e31f`. The default and the published predictions are unchanged.

## Comparison after the stability checks

We completed the missing checks on the original solvated frames, keeping
the two ten-candidate lists per window fixed. One reverse candidate
(trajectory 3, frame 911) already had two matching records. The other
19 full-window candidates each received two new independent 100 ps
unbiased NPT checks with cuPotential. We removed the sampling bias and
funnel force for these checks. The exports retain the original frame
coordinates aligned to the input protein.

Both repeats had to keep mean pocket Cα drift within 2.5 Å of the
candidate. For Holo, at least 14 of 20 observations in **each** repeat
also had to retain at least 30% of the predicted pairs and keep the BEN
pose within 3 Å of its candidate pose. These checks use the production
site and candidate pose. Target accuracy uses the common 13-residue site
and crystal pose described below.

Recomputing all decisions from the 78 distinct raw traces reproduced the
production decisions for the late window and the new decisions for the
full window. Both full-window lists passed in their entirety. The largest
repeat-mean site drift was 0.641 Å forward and 0.646 Å in reverse. All
400 forward observations in the full window met both ligand conditions.
The four failed late Holo candidates missed the ligand retention threshold.

We reselected five frames from each list with the same stability rules.
The WT sets in the full window were unchanged. All five-member subsets
of passing candidates were also enumerated. The ordinary WT optima matched
the production selector for both directions and windows. Means are in Å.

| Target | Window (ns) | Passed | Crystal global Cα | Crystal site Cα | MD global Cα | MD site Cα | MD site side chains | BEN to crystal |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Holo, 3PTB | 50–100 | 6/10 | 0.835 | 0.766 | 0.987 | 0.753 | 1.339 | 3.911 |
| Holo, 3PTB | 0–100 | 10/10 | 0.730 | 0.601 | 0.814 | 0.617 | 1.204 | 0.736 |
| Apo, 2PTN | 50–100 | 10/10 | 0.959 | 1.322 | 1.014 | 1.287 | 2.173 | — |
| Apo, 2PTN | 0–100 | 10/10 | 0.882 | 1.149 | 0.957 | 1.102 | 2.051 | — |

Relative to the validated late sets, mean site Cα RMSD to the target MD
endpoints fell 18.0% forward and 14.3% in reverse. It fell for every
individual reference endpoint in each direction. Neither mean beat the
equilibrated start. Short-term stability is compatible with memory of
the initial structure and with a pose that differs from the crystal.

Full-window WT trajectory/frame IDs in rank order (zero-based trajectory,
one-based frame) are 3/14, 1/102, 4/25, 2/19 and 3/21 for Holo and
1/86, 2/83, 2/19, 4/78 and 3/911 for Apo.

Using the [other-trajectory coverage rule](ensemble-selection.md) on
the passing lists gave late → full MD site RMSDs of 0.753 → 0.614 Å
for Holo and 0.998 → 0.922 Å for Apo. The full-window Holo set included
two frames at 0.3 and 0.5 ns. All five Apo frames were at or before
8.6 ns. Generalisation to new targets remains untested.

## Initial comparison without stability checks

We applied the [same eligibility and WT correction](ensemble-selection.md)
to every saved frame, changing the selection window from (50, 100] to
(0, 100] ns. We normalised weights within each represented trajectory in
each window and mixed trajectories equally. We used the production
weighted medoid search to generate ten candidates and the production
five-frame selection **without using stability results for either window**.
The held-out experimental targets and endpoint scores did not enter the
ranking. All frame IDs were frozen before scoring. Replaying the later
window with the original validation decisions also reproduced the two
published sets in order.

Values are arithmetic means over five frames in Å. Fit all 223 Cα atoms
once and apply that fit to the common 13-residue site. The target MD
columns use the four existing 1.5 ns endpoints from the opposite crystal
with its ligand state preserved. BEN uses nine heavy atoms with symmetry
correction and no separate ligand fit. The initial comparison used CPU replay.

| Target | Window (ns) | Eligible | Crystal global Cα | Crystal site Cα | MD site Cα | MD site side chains | BEN to crystal |
|---|---|---:|---:|---:|---:|---:|---:|
| Holo, 3PTB | 50–100 | 138 | 0.946 | 0.994 | 1.016 | 1.438 | 4.624 |
| Holo, 3PTB | 0–100 | 953 | 0.730 | 0.601 | 0.617 | 1.204 | 0.736 |
| Apo, 2PTN | 50–100 | 2,500 | 0.959 | 1.322 | 1.287 | 2.173 | — |
| Apo, 2PTN | 0–100 | 5,000 | 0.882 | 1.149 | 1.102 | 2.051 | — |

In the late forward selection, two of the five had failed the original
stability tests. Applying the tests gives the published forward values of
0.766 Å to the crystal site, 0.753 Å to the MD site and 3.911 Å for BEN.
All ten late reverse candidates passed. The subsequent full-window checks
are reported above.

### What changed relative to the actual starting structures?

For full-window WT the forward matched starts had a mean MD site Cα error
of 0.584 Å. Two of five selected frames improved, while the mean rose to
0.617 Å. In reverse, three improved from the common 0.748 Å baseline, but
the other two reached 1.676 and 1.703 Å, bringing the mean to 1.102 Å.
Neither late-window set contained a frame improving on its own start by
this measure. Using each of the four target endpoints individually, the
mean for the full window was lower than the late window in both directions.

The full forward ten-candidate list contained four frames closer to the
MD site than their own equilibrated starts. The reverse list contained
five. Both late lists contained zero. All ten full-window forward poses
were within 2 Å of crystal BEN. The late shortlist minimum was 2.700 Å.
The pose cutoff was applied only for reporting.

## Dependence on early frames

| Target | Selected times in ns (WT order) | Weight in first 10 ns | Weight in first 50 ns | Kish ESS, late → full |
|---|---|---:|---:|---:|
| Holo | 1.4, 10.2, 2.5, 1.9, 2.1 | 87.06% | 99.974% | 9.70 → 59.17 |
| Apo | 8.6, 8.3, 1.9, 7.8, 91.1 | 36.76% | 73.84% | 302.89 → 436.88 |

ESS measures concentration and ignores temporal correlation. All ten
forward candidates were at or before 10.2 ns. We repeated WT selection
while progressively excluding early frames, always ending at 100 ns.

| First ns excluded | Holo MD site Cα | BEN to crystal | Apo MD site Cα |
|---:|---:|---:|---:|
| 0 | 0.617 | 0.736 | 1.102 |
| 2 | 0.604 | 0.701 | 1.029 |
| 10 | 0.981 | 3.857 | 1.311 |
| 20 | 1.016 | 4.624 | 1.384 |
| 50 | 1.016 | 4.624 | 1.287 |

The data cannot separate memory of the starting structures from a
well-sampled bound state. Choosing a discard time by these target RMSDs
would use the answers to tune the method.

## Other selection objectives before the stability checks

Keeping the ten WT candidates of each window fixed, we enumerated all
252 subsets of five. The ordinary WT optimum reproduced both five-frame
sets for both windows. The [other-trajectory coverage rule](ensemble-selection.md)
reduced the MD site error from 0.794 to 0.614 Å forward and from 0.998 to
0.922 Å in reverse when the window was expanded. It selected two forward
frames at 0.3 and 0.5 ns. The full-window reverse set contained only
frames from the first 8.6 ns.

We also rebuilt the ten candidates and selected five from scratch with
one trajectory omitted at a time. We scored the same omitted late data
for both training windows. Mean nearest WT-weighted descriptor distance
went from 0.793 to 0.836 Å forward (four test trajectories) and from
0.898 to 0.837 Å in reverse (five). This measures coverage of unseen late
frames. Its direction differs from the crystal comparison in forward
trypsin. No stability results were reused across these held-out folds.
