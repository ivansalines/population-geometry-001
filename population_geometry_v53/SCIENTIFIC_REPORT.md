# Population Geometry v53 — Scientific Report

OBSERVED_SCALAR_RESIDENCE_AND_LINEAR_SURROGATE_ACTIVITY_ONLY

## Strict endpoint terminal residence

| Q | Force multiplier | Steps | Adaptive duration | Debt variation | Openings | Closures | Force proxy rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 216 | 1 | 1 | 0.000661020798 | 40.5432755 | 0 | 4 | 4.99381881e-08 |
| 216 | 2 | 4 | 0.00264408319 | 195.018736 | 0 | 16 | 5.46436378e-08 |
| 216 | 5 | 5 | 0.00330510399 | 258.82169 | 0 | 20 | 7.19574932e-08 |
| 216 | 10 | 6 | 0.00396612479 | 331.686492 | 0 | 29 | 1.26750822e-07 |
| 216 | 100 | 8 | 0.00528816639 | 543.007898 | 0 | 56 | 6.95648391e-07 |
| 1269 | 1 | 1 | 0.00126754177 | 27.2876394 | 0 | 0 | 4.99930128e-08 |
| 1269 | 2 | 206 | 0.174296774 | 707.904405 | 114 | 48 | 5.10727662e-08 |
| 1269 | 5 | 207 | 0.17490805 | 800.201414 | 114 | 56 | 5.14130185e-08 |
| 1269 | 10 | 207 | 0.17490805 | 800.201414 | 114 | 56 | 5.14130185e-08 |
| 1269 | 100 | 209 | 0.176130602 | 1042.22348 | 114 | 73 | 6.20581391e-08 |

## Interpretation
A positive debt variation or opening count inside a residence episode demonstrates activity of the sampled surrogate inside the tolerance region. It does not demonstrate physical motion of the field. Force proxy and relative-energy variation characterize observed numerical relaxation; neither proves field exhaustion. Zero debt snapshots are not equivalent to persistent zero debt. Inspect window_comparison.csv for historical support and terminal rate contrasts. Empty support is not evidence of exhaustion.

## Limitations
- Residence is a force/relative-energy tolerance region, not a proven geometric basin in field space.
- Force times dt is a scalar constrained-flow activity proxy, not a measured displacement; Q renormalization and field geometry are not recovered.
- Debt turnover is frozen linear diffusion surrogate activity, not field motion or physical energy. Adaptive time is numerical relaxation time.
- Both-endpoint tests use pre/post force and post-update relE; no substep crossing or rejected-trial activity is measured.
- All terminal episodes are right-censored by the solver stop. Historical controls are descriptive, dependent, and rank-sampled when more than 256 candidates per stratum; no causal or physical exhaustion certificate.
- Time windows overshoot target by at most one accepted update; actual duration reported. No extrapolation beyond termination.
