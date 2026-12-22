# Choosing five structures from the same 100 ns trajectories

This retrospective study reuses the [three runs at 9e1e31f](ensemble-production.md).
It changes no production settings. All comparisons used CPU replay of saved data.
Replaying the bias history, eligibility tests and cached validation decisions
reproduced all 15 original frame IDs in order.
The [full-trajectory comparison](ensemble-windows.md) also tests opening
the candidate window to all 100 ns in both trypsin directions.

**The evidence supports keeping the short stability checks. It does not
establish a universally better ranking.** On reverse trypsin, requiring
representatives to cover other trajectories improved agreement with the Apo
references. The same rule lost accuracy at covering an unseen trajectory
when the candidate list was limited to ten.

## Conditions

We used frames from (50, 100] ns at 100 ps intervals. The forward bound,
zero-wall and predicted-contact tests were identical across methods. There
were 0, 90, 1, 10 and 37 eligible frames per forward trajectory and 500 per
trajectory for both reverse cases. Each forward trajectory started from a
different Boltz model. All five reverse trajectories per protein shared an
equilibrated starting structure.

The [production descriptor](../../src/fmeta/analysis/conformations.py) gives
equal weight to fitted global Cα coordinates, internal pocket Cα distances
and side-chain centroid displacements from Cα. The site is defined by the
input models. The loss is the weighted mean distance to the closest of five
observed frames. We compared the following rules.

- **WT** uses the [time-dependent bias correction](https://doi.org/10.1021/jp504920s)
  from the recorded pre-deposition bias and offset, normalised within each
  eligible trajectory, then mixed equally. One forward frame consequently
  carries 25% of the weight.
- **Uniform** gives equal weights within each trajectory and mixes them equally.
- **Block WT** normalises WT weights inside each nonempty trajectory × 10 ns
  block and mixes the blocks equally. A trajectory with more occupied blocks
  gets more total weight. This tests sensitivity to concentrated weights.
- **Cross-trajectory WT** uses WT weights and only allows a frame to be
  represented by a centre from another trajectory when computing the training
  loss. A missing alternative costs the largest training distance plus 1 Å.
  The rule favours recurring shapes. It can miss a rare real state.
- **Energy** ranks by full-system physical potential within the same system.
  Forward systems range from 68,298 to 70,246 atoms. Take one lowest frame
  per represented system, then another from the one with the most eligible
  frames. Each reverse case uses one common system.

Only the WT correction attempts to undo the history-dependent bias. Equal
mixing, time blocks and cross-trajectory coverage are modelling choices.
None determines the relative equilibrium populations of distinct starting
models. A single potential energy also ignores the number of configurations
available to a conformation.

## Selecting from the ten previously tested candidates

Each case had ten WT candidates, each already tested in two independent
100 ps unbiased simulations. Six forward and all ten reverse candidates
passed. We enumerated all five-member subsets of the passing candidates
(6 forward and 252 per reverse case). The ordinary WT minimum reproduced
the production set in all three cases. We also tried choosing the smallest
mean of each candidate's worse repeat-mean pocket drift. All these sets
use the same ten original candidates. The target scores were computed
after freezing the frame sets.

Fit all 223 Cα positions once. Report the mean Cα RMSD in Å for the same
13-residue site defined by 3PTB BEN, without local refitting. Each MD
column averages over four separate endpoints from the target crystal and
the five chosen frames. Each endpoint follows 100 ps heating, 400 ps
restraint release and 1 ns free NPT. Calcium was retained throughout and
BEN was present in the four Holo endpoints. These reference simulations
used no metadynamics or funnel force. Holo used a funnel-sized solvent box.
The endpoints are short-run references. The 20 pairings reuse coordinates.

| Rule | Holo crystal | Holo MD | Apo crystal | Apo MD |
|---|---:|---:|---:|---:|
| Production WT | 0.766 | 0.753 | 1.322 | 1.287 |
| Uniform | 0.759 | 0.746 | 1.206 | 1.122 |
| Block WT | 0.766 | 0.753 | 1.091 | 1.120 |
| Cross-trajectory WT | 0.766 | 0.753 | 1.061 | 0.998 |
| Smallest drift | 0.759 | 0.746 | 1.055 | 1.026 |

Removing the stability test on the same ten candidates raised forward WT
errors from 0.766 to 0.994 Å against the crystal and from 0.753 to 1.016 Å
against the MD endpoints. Two of those five failed the short checks.
All reverse candidates passed, so this comparison cannot tell whether
the checks help in reverse.

Cross-trajectory WT chose the same forward five as production. For reverse
trypsin it chose trajectory/frame pairs 0/750, 1/520, 1/536, 2/505 and
1/647 (zero-based trajectory, one-based frame). Global Cα RMSD to 2PTN
decreased from 0.959 to 0.859 Å. Pocket side-chain heavy-atom RMSD to
the Apo MD endpoints decreased from 2.173 to 1.772 Å. Three of five came
from one trajectory. The common starting structure was still closer on
both MD pocket measures, at 0.748 Å for Cα and 1.519 Å for side chains.
The forward production starts, matched to the five chosen frames, were
at 0.568 Å for pocket Cα. The forward set depends on which starts contributed.

## What the available frames permit

In a post-selection check, 1/138 forward and 37/2,500 reverse eligible
late frames beat their own equilibrated starts on mean pocket Cα RMSD
to the four target MD endpoints. **None of the ten candidates in either
direction did so.** Even selecting by the target itself from the passing
sets would only reach 0.715 Å forward and 0.831 Å in reverse. These bounds
use target information and cannot serve as selection rules.

We also measured the nine BEN heavy atoms after the protein fit, minimising
over ring reflection and equivalent nitrogens with no ligand refit. Among
eligible frames, 432/815 in the first half and 0/138 in the second half
were within 2 Å of the crystal pose. The best late value was 2.035 Å.
Production's five averaged 3.911 Å, compared with 0.767 Å for their matched
equilibrated starts. This diagnostic cutoff was never used to choose frames.
The early frames retain memory of initial placement.

## Coverage on omitted trajectories

For each nonempty trajectory we trained again without its frames and
measured the nearest distance on the omitted trajectory, using its own
WT weights. The table averages the resulting four or five means in Å
of composite descriptor distance. **These values are not pocket RMSDs.**
No cached stability decision was reused across folds. Previously untested
centres would require new simulations for that comparison.

| Search over all eligible training frames | Holo | Apo | A2A |
|---|---:|---:|---:|
| Energy | 0.807 | 0.984 | 1.456 |
| Uniform | 0.748 | 0.872 | 1.325 |
| WT | 0.793 | 0.878 | 1.229 |
| Block WT | 0.808 | 0.881 | 1.276 |
| Cross-trajectory WT | 0.746 | 0.852 | 1.252 |

The common search used greedy addition and single swaps over all training
frames. Removing the one-frame trajectory completely reversed the small
forward advantage of cross-trajectory WT over uniform (0.656 vs 0.643 Å).
When trained on 50–75 ns and scored on 75–100 ns, uniform beat
cross-trajectory WT in both trypsin directions (0.799 vs 0.817 Å and
0.790 vs 0.896 Å).

As a separate sensitivity check we rebuilt the production ten-candidate
list inside every training fold and enumerated all 252 subsets before any
stability tests. With this restriction WT scored 0.793, 0.898 and 1.229 Å,
respectively. Cross-trajectory WT scored 0.808, 0.918 and 1.256 Å.
No independent Apo structure was supplied for A2A, so it tests coverage
only. The two trypsin crystals differ by just 0.096 Å globally and 0.184 Å
at the site. More discriminating paired targets and matched ordinary MD
controls would be needed to test a change in defaults.
