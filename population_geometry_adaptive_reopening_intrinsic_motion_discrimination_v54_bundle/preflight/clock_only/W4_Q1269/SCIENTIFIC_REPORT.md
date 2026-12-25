# Population Geometry v54 — Scientific Report
CLOCK_SURROGATE_ATTRIBUTION_ONLY
W4 Q1269; terminal residence begins after accepted state 115054.

## Observed opening attribution
| Update | dt | Observed openings | Previous-dt one-step openings |
|---:|---:|---:|---:|
| 115201 | 0.001056284811 | 33 | 0 |
| 115251 | 0.001267541773 | 81 | 0 |

Field replay not executed.

## Limitations
- Frozen sampled diffusion debt is a deterministic clock functional, not a measured physical mode amplitude.
- The replay fixes accepted dt from the reference; rejected trials leave rho unchanged. No counterfactual adaptive feedback is inferred.
- Field displacement is measured for the constrained numerical gradient flow, not physical time evolution.
- The original energy diagnostic uses centered gradients, unlike the conservative functional derivative. Energy monotonicity is diagnostic, not an exact variational identity.
- Floors and renormalization are applied at every substep. Forks are prescribed-clock trajectories, not the original adaptive solver.
- Common macro endpoints match elapsed numerical time, not accepted-update counts. Finer substeps are a sensitivity test, not a certified continuum solution.
- No time beyond reference stop is claimed; exhaustion is not established by finite persistence or a small residual.
