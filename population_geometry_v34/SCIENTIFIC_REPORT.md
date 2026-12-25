# Population Geometry v34 — scientific results

Scope: full. Classification: NUMERICAL_DIAGNOSTIC_ONLY.

## Nominal covariant ridges

| Energy scale | Normal stencil | Hessian radius | Field | Segments | Tracks | Longest |
|---:|---:|---:|---|---:|---:|---:|
| 0.5 | 1 | 1 | abs_holonomy | 580 | 57 | 434 |
| 0.5 | 1 | 1 | abs_gaussian_proxy | 994 | 59 | 843 |
| 0.5 | 1 | 2 | abs_holonomy | 358 | 1 | 358 |
| 0.5 | 1 | 2 | abs_gaussian_proxy | 699 | 18 | 661 |
| 0.5 | 2 | 1 | abs_holonomy | 368 | 1 | 368 |
| 0.5 | 2 | 1 | abs_gaussian_proxy | 702 | 34 | 648 |
| 0.5 | 2 | 2 | abs_holonomy | 202 | 2 | 200 |
| 0.5 | 2 | 2 | abs_gaussian_proxy | 482 | 1 | 482 |
| 1.0 | 1 | 1 | abs_holonomy | 10 | 3 | 4 |
| 1.0 | 1 | 1 | abs_gaussian_proxy | 863 | 17 | 770 |
| 1.0 | 1 | 2 | abs_holonomy | 0 | 0 | 0 |
| 1.0 | 1 | 2 | abs_gaussian_proxy | 561 | 4 | 513 |
| 1.0 | 2 | 1 | abs_holonomy | 0 | 0 | 0 |
| 1.0 | 2 | 1 | abs_gaussian_proxy | 601 | 6 | 525 |
| 1.0 | 2 | 2 | abs_holonomy | 9 | 1 | 9 |
| 1.0 | 2 | 2 | abs_gaussian_proxy | 227 | 4 | 195 |
| 2.0 | 1 | 1 | abs_holonomy | 1 | 1 | 1 |
| 2.0 | 1 | 1 | abs_gaussian_proxy | 0 | 0 | 0 |
| 2.0 | 1 | 2 | abs_holonomy | 28 | 4 | 15 |
| 2.0 | 1 | 2 | abs_gaussian_proxy | 24 | 3 | 15 |
| 2.0 | 2 | 1 | abs_holonomy | 6 | 2 | 5 |
| 2.0 | 2 | 1 | abs_gaussian_proxy | 1 | 1 | 1 |
| 2.0 | 2 | 2 | abs_holonomy | 28 | 4 | 15 |
| 2.0 | 2 | 2 | abs_gaussian_proxy | 28 | 4 | 15 |

## Interpretation limits

- Covariant continuum formula approximated on a discrete W,Q chart; no nonlinear reparametrization convergence certificate.
- Normal stencil and Hessian radius are separate resolution controls, not physical length scales. Energy scaling changes the graph metric.
- Absolute curvature fields can be nonsmooth at zero; inherited nominal negative holonomy region is not a universal guarantee.
- Ridge extraction uses conservative local eigenline sign alignment and linear edge crossings, rejects ambiguous squares; no exhaustive topology certificate.
- Mutual-nearest segment matches are geometric proxies, not feature identities or dynamical transport.
- Frontier lock applies to original h=1 nodes; h=2 has distinct boundary.
- No solver-admissibility or relocated equilibrium; Q not time.

Exact root replays: 384 / 384.
See persistence_summary.csv and matched_segments.csv for common-support comparisons. No absence of a match proves a physical disappearance.

## Common-support persistence

| Comparison | Matched pairs / A segments / B segments |
|---|---|
| energy_scale (sum over comparisons, not independent samples) | 103 / 11041 / 2503 |
| hessian_radius (sum over comparisons, not independent samples) | 2466 / 2773 / 2646 |
| metric (sum over comparisons, not independent samples) | 4380 / 6772 / 10080 |
| normal_stencil (sum over comparisons, not independent samples) | 2516 / 2678 / 2654 |
| perturbation (sum over comparisons, not independent samples) | 160324 / 162528 / 163868 |
| threshold (sum over comparisons, not independent samples) | 13544 / 13544 / 13544 |
