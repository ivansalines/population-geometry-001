# Population Geometry v38 — Scientific report
Scope: smoke; classification: NUMERICAL_DIAGNOSTIC_ONLY

## Sampled challenge counts
Matched-cell rows: 333; with control: 0.
Challenge rows: 666; ridge detections: 49; bracket detections: 132.
Exact root replays: 64. Static return checks: 3 (all identical).
Zero valid matched pairs means that a preferential susceptibility comparison is unavailable, not that no reopening occurred. Unpaired hit counts are separately retained in challenge_summary.csv.

## Paired challenge summaries
| Alpha | h/r | t | Witness | Sign | Pairs | Recent hits | Control hits |
|---|---|---|---|---|---:|---:|---:|
| 1 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | -1 | 0 | 0 | 0 |
| 1 | 1/1 | 0.65 | root_boundary_locked__interior_redistribution_strong | 1 | 0 | 0 | 0 |
| 1 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | -1 | 0 | 0 | 0 |
| 1 | 1/1 | 0.675 | root_boundary_locked__interior_redistribution_strong | 1 | 0 | 0 | 0 |
| 1 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | -1 | 0 | 0 | 0 |
| 1 | 1/1 | 0.7 | root_boundary_locked__interior_redistribution_strong | 1 | 0 | 0 | 0 |

## Limitations
- Population calculations are static; t is not time. Recent means a prior sampled ridge loss along a prescribed homotopy. Never means not observed as ridge at sampled t up to the test. Neither is material history.
- At fixed alpha and t energy perturbations alter the induced graph metric; no fixed-geometry or kinetic interpretation.
- First hit is a sampled amplitude, not a continuous critical threshold. No hit is censored at the largest tested amplitude, not infinite resistance. Invalid support is distinct from no hit.
- Matching uses W, Q proximity and current clearance; residual confounding including perturbation support and spectral posture remains. No scar inference.
- Synthetic two-exponential responses and challenge law are assumed controls, not fitted population or Q550 dynamics. No physical relaxation time inferred.
- Root and original h1 boundary constraints are algebraic; no solver admissibility.
