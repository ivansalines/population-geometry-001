# Population Geometry v54 — Scientific Report
AUTHENTICATED_CONSTRAINED_NUMERICAL_FLOW_FORKS_ONLY
W4 Q1269; terminal residence begins after accepted state 115054.

## Observed opening attribution
| Update | dt | Observed openings | Previous-dt one-step openings |
|---:|---:|---:|---:|
| 115201 | 0.001056284811 | 33 | 0 |
| 115251 | 0.001267541773 | 81 | 0 |

## Same-state equal-duration field forks
| Start state | Policy | Path | Final force | Difference to observed | Openings |
|---:|---|---:|---:|---:|---:|
| 115054 | observed | 8.901818e-09 | 4.9980076e-08 | 0 | 114 |
| 115054 | hold_previous_cap | 8.901388e-09 | 4.9976368e-08 | 5.26e-13 | 0 |
| 115054 | safe_sampled_cap | 8.898636e-09 | 4.9976394e-08 | 6.16e-13 | 0 |
| 115054 | subdivide_2 | 8.898707e-09 | 4.9976376e-08 | 5.55e-13 | 0 |
| 115054 | subdivide_4 | 8.897911e-09 | 4.9976432e-08 | 7.59e-13 | 0 |
| 115054 | subdivide_8 | 8.897583e-09 | 4.9976459e-08 | 8.66e-13 | 0 |
| 115065 | observed | 8.545735e-09 | 4.9980076e-08 | 0 | 114 |
| 115065 | hold_previous_cap | 8.545305e-09 | 4.9976368e-08 | 5.26e-13 | 0 |
| 115065 | safe_sampled_cap | 8.54521e-09 | 4.9976391e-08 | 6.05e-13 | 0 |
| 115065 | subdivide_2 | 8.545282e-09 | 4.9976373e-08 | 5.45e-13 | 0 |
| 115065 | subdivide_4 | 8.545057e-09 | 4.9976427e-08 | 7.42e-13 | 0 |
| 115065 | subdivide_8 | 8.544944e-09 | 4.9976454e-08 | 8.46e-13 | 0 |
| 115200 | observed | 3.299142e-09 | 4.9980076e-08 | 0 | 114 |
| 115200 | hold_previous_cap | 3.298924e-09 | 4.9976317e-08 | 3.75e-13 | 0 |
| 115200 | safe_sampled_cap | 3.298852e-09 | 4.9976334e-08 | 4.2e-13 | 0 |
| 115200 | subdivide_2 | 3.298924e-09 | 4.9976317e-08 | 3.75e-13 | 0 |
| 115200 | subdivide_4 | 3.298817e-09 | 4.9976343e-08 | 4.45e-13 | 0 |
| 115200 | subdivide_8 | 3.298763e-09 | 4.9976356e-08 | 4.85e-13 | 0 |
| 115250 | observed | 6.34531e-10 | 4.9980076e-08 | 0 | 81 |
| 115250 | hold_previous_cap | 6.3448e-10 | 4.9976277e-08 | 3.11e-13 | 0 |
| 115250 | safe_sampled_cap | 6.34464e-10 | 4.9976281e-08 | 3.13e-13 | 0 |
| 115250 | subdivide_2 | 6.3448e-10 | 4.9976277e-08 | 3.11e-13 | 0 |
| 115250 | subdivide_4 | 6.34456e-10 | 4.9976283e-08 | 3.15e-13 | 0 |
| 115250 | subdivide_8 | 6.34444e-10 | 4.9976286e-08 | 3.18e-13 | 0 |

## Limitations
- Frozen sampled diffusion debt is a deterministic clock functional, not a measured physical mode amplitude.
- The replay fixes accepted dt from the reference; rejected trials leave rho unchanged. No counterfactual adaptive feedback is inferred.
- Field displacement is measured for the constrained numerical gradient flow, not physical time evolution.
- The original energy diagnostic uses centered gradients, unlike the conservative functional derivative. Energy monotonicity is diagnostic, not an exact variational identity.
- Floors and renormalization are applied at every substep. Forks are prescribed-clock trajectories, not the original adaptive solver.
- Common macro endpoints match elapsed numerical time, not accepted-update counts. Finer substeps are a sensitivity test, not a certified continuum solution.
- No time beyond reference stop is claimed; exhaustion is not established by finite persistence or a small residual.
