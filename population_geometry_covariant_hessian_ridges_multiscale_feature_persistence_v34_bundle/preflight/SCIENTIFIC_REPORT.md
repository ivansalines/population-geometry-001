# Population Geometry v34 — scientific results

Scope: smoke. Classification: NUMERICAL_DIAGNOSTIC_ONLY.

## Nominal covariant ridges

| Energy scale | Normal stencil | Hessian radius | Field | Segments | Tracks | Longest |
|---:|---:|---:|---|---:|---:|---:|
| 1.0 | 1 | 1 | abs_holonomy | 10 | 3 | 4 |
| 1.0 | 2 | 1 | abs_holonomy | 0 | 0 | 0 |

## Interpretation limits

- Covariant continuum formula approximated on a discrete W,Q chart; no nonlinear reparametrization convergence certificate.
- Normal stencil and Hessian radius are separate resolution controls, not physical length scales. Energy scaling changes the graph metric.
- Absolute curvature fields can be nonsmooth at zero; inherited nominal negative holonomy region is not a universal guarantee.
- Ridge extraction uses conservative local eigenline sign alignment and linear edge crossings, rejects ambiguous squares; no exhaustive topology certificate.
- Mutual-nearest segment matches are geometric proxies, not feature identities or dynamical transport.
- Frontier lock applies to original h=1 nodes; h=2 has distinct boundary.
- No solver-admissibility or relocated equilibrium; Q not time.

Exact root replays: 32 / 32.
See persistence_summary.csv and matched_segments.csv for common-support comparisons. No absence of a match proves a physical disappearance.

## Common-support persistence

| Comparison | Matched pairs / A segments / B segments |
|---|---|
| metric (sum over comparisons, not independent samples) | 0 / 10 / 830 |
| normal_stencil (sum over comparisons, not independent samples) | 0 / 5 / 0 |
| perturbation (sum over comparisons, not independent samples) | 20 / 20 / 78 |
| threshold (sum over comparisons, not independent samples) | 20 / 20 / 20 |
