# Population Geometry v54 — Scientific Report
AUTHENTICATED_CONSTRAINED_NUMERICAL_FLOW_FORKS_ONLY
W4 Q216; terminal residence begins after accepted state 176028.

## Observed opening attribution
| Update | dt | Observed openings | Previous-dt one-step openings |
|---:|---:|---:|---:|
No opening in this terminal residence.

## Same-state equal-duration field forks
| Start state | Policy | Path | Final force | Difference to observed | Openings |
|---:|---|---:|---:|---:|---:|
| 176028 | observed | 1.44482e-10 | 4.991205e-08 | 0 | 0 |
| 176028 | hold_previous_cap | 1.44482e-10 | 4.991205e-08 | 0 | 0 |
| 176028 | safe_sampled_cap | 1.38239e-10 | 4.9909159e-08 | 2.63e-13 | 0 |
| 176028 | subdivide_2 | 1.38239e-10 | 4.9909159e-08 | 2.63e-13 | 0 |
| 176028 | subdivide_4 | 1.37139e-10 | 4.9909204e-08 | 2.33e-13 | 0 |
| 176028 | subdivide_8 | 1.36736e-10 | 4.9909326e-08 | 2.03e-13 | 0 |

## Limitations
- Frozen sampled diffusion debt is a deterministic clock functional, not a measured physical mode amplitude.
- The replay fixes accepted dt from the reference; rejected trials leave rho unchanged. No counterfactual adaptive feedback is inferred.
- Field displacement is measured for the constrained numerical gradient flow, not physical time evolution.
- The original energy diagnostic uses centered gradients, unlike the conservative functional derivative. Energy monotonicity is diagnostic, not an exact variational identity.
- Floors and renormalization are applied at every substep. Forks are prescribed-clock trajectories, not the original adaptive solver.
- Common macro endpoints match elapsed numerical time, not accepted-update counts. Finer substeps are a sensitivity test, not a certified continuum solution.
- No time beyond reference stop is claimed; exhaustion is not established by finite persistence or a small residual.
