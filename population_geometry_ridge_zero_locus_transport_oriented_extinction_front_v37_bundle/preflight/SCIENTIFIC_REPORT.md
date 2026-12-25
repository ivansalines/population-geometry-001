# Population Geometry v37 — Scientific report

Scope: smoke; classification: NUMERICAL_DIAGNOSTIC_ONLY

## Zero-locus diagnostics

| Alpha | h/r | t | Ridge | Lost | Gained | Boundary ends |
|---:|---|---:|---:|---:|---:|---:|
| 1.0 | 1/1 | 0.6000 | 194 | 0 | 0 | 40 |
| 1.0 | 1/1 | 0.6250 | 145 | 49 | 0 | 30 |
| 1.0 | 1/1 | 0.6500 | 91 | 54 | 0 | 26 |
| 1.0 | 1/1 | 0.6750 | 20 | 71 | 0 | 14 |
| 1.0 | 1/1 | 0.7000 | 4 | 16 | 0 | 0 |
| 1.0 | 1/1 | 0.7250 | 4 | 0 | 0 | 0 |
| 1.0 | 1/1 | 0.7500 | 4 | 0 | 0 | 0 |

## Reverse controls
Maximum status changes: 0
Exact root replays: 32 / 32

## Limitations
- Static F_t has no history variable; reverse controls cannot establish a physical scar.
- Zero segments use linear edge crossings; midpoint bilinear residual is retained. Velocity is local interpolation, not an exact continuum transport law.
- Track overlap/adjacency is a proxy, not certified identity or extinction. Boundary endpoints identify derivative-support boundary, not a physical boundary.
- Clearance and backward corner-zero estimate are geometric diagnostics, not an actual opening width or perturbation threshold.
- No global line-field orientation assumed; velocity vector is gauge invariant, S and its partial terms have local sign gauge.
- W discrete; Q and t not physical time. No solver-admissibility. Original h1 boundary lock only.

## Supplementary fixed cohort (smoke only)

49 squares first lost at t=.625; source reopening_probe.csv, nominal h1/r1 alpha=1. Positive clearance measures lack of a corner bracket, not physical aperture.

| t | Count | Median clearance | Median backward corner-zero estimate |
|---:|---:|---:|---:|
| 0.625 | 49 | 0.0423308 | 0.0108723 |
| 0.650 | 49 | 0.12612 | 0.0351639 |
| 0.675 | 49 | 0.193119 | 0.0587398 |
| 0.700 | 49 | 0.250136 | 0.0816395 |
| 0.725 | 49 | 0.300271 | 0.1039 |
| 0.750 | 49 | 0.345828 | 0.125554 |
