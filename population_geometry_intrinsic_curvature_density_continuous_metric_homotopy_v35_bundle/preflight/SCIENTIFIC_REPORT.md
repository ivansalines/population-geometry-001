# Population Geometry v35 — scientific results

Scope: smoke. Classification: NUMERICAL_DIAGNOSTIC_ONLY.

## Density comparison

| Alpha | h | Cells | Median relative density–K difference | Median area ratio |
|---:|---:|---:|---:|---:|
| 0.875 | 1 | 11412 | 0.00034572910728691245 | 1.3102787489047172 |
| 1.0 | 1 | 11412 | 0.00035649403866233555 | 1.39149857246974 |
| 1.125 | 1 | 11412 | 0.0003527162098940672 | 1.4781625547106914 |

## Ridge persistence (aggregate counts, repeated comparisons)

| Comparison | Matched / A / B |
|---|---|
| adjacent_alpha | 2712 / 2925 / 3729 |
| adjacent_area_weight | 2309 / 3470 / 2618 |
| area_endpoint_control | 10 / 10 / 10 |
| area_quadrature | 862 / 862 / 862 |
| observable | 2430 / 2495 / 7343 |
| perturbation | 3312 / 3470 / 3418 |

## Fixed-metric area weighting

| Alpha | h | r | Weight t | Segments | Tracks | Longest |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 1 | 1 | 0.0 | 862 | 17 | 574 |
| 1.0 | 1 | 1 | 0.125 | 838 | 24 | 574 |
| 1.0 | 1 | 1 | 0.25 | 747 | 60 | 381 |
| 1.0 | 1 | 1 | 0.375 | 589 | 71 | 389 |
| 1.0 | 1 | 1 | 0.5 | 279 | 15 | 238 |
| 1.0 | 1 | 1 | 0.625 | 145 | 16 | 95 |
| 1.0 | 1 | 1 | 0.75 | 4 | 1 | 4 |
| 1.0 | 1 | 1 | 0.875 | 6 | 2 | 4 |
| 1.0 | 1 | 1 | 1.0 | 10 | 3 | 4 |

## Exact root replays
32 / 32

## Interpretation limits
- Alpha scales graph height; not a physical time or proof of a smooth population manifold.
- Area is midpoint quadrature from averaged corner slopes; triangulated area is an independent quadrature control, not exact smooth area.
- Omega/A is a cell-average density proxy, K is a discrete center approximation; agreement is not assumed.
- Absolute values may be nonsmooth at zero; log tests require positive complete stencil.
- Area-weight homotopy holds graph metric fixed; its endpoints are algebraically equivalent up to a constant chart area.
- Adjacent nearest segment matches are proxies, not certified track identity, births or bifurcations; no topology certificate.
- Resolution changes domain; h=2 boundary is not exactly locked by h=1 constraints.
- No solver-admissibility or relocated equilibrium; Q not time.
