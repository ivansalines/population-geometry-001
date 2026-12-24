# Population Geometry v14 — Extended Profile Symmetry & Moment Compensation Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Purpose and inputs

Analyze the complete nominal overlap profile of every valid closed lobe in v13, separating edge slope asymmetry, extended reflection defect, area concentration and odd moment compensation. This is parameter-space geometry, not time evolution, energy density, physical activation or a new solver result. The authenticated v13 output directory (or full sendback ZIP) is the only required input. All nine manifest entries are verified. The parent v13 manifest and its upstream genealogy are preserved in the report. Kappa postselection is copied byte-for-byte, with no favored anchor.

## Run

From the directory containing the parent output and extracted bundle:

```bash
B=population_geometry_extended_profile_symmetry_moment_compensation_v14_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
  --parent-v13 population_geometry_v13 --out-dir population_geometry_v14 \
  2>&1 | tee population_geometry_v14.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v14 population_geometry_v14.log "$B"
```

A fresh output directory is recommended. `--parent-v13` may also point to a complete v13 sendback ZIP. Run `python scripts/inspect_population_geometry_v14.py --self-test` for synthetic triangle tests. Requirements: Python 3.10+ recommended, NumPy and pandas; preflight used Python 3.13.5, NumPy 2.3.5, pandas 2.2.3. No plotly dependency or internet connection is required. No heavy simulations are run.

## Method

The parent stores only active subcells in `active_subcells.csv.gz`; verify that count against `segment_summary.csv`, not the total subdivided cells. Use only `valid_moment` closed lobes (1155 of 1395). Recover both endpoints from the midpoint and affine slope. Check continuity, closure and nonnegativity before setting numerical endpoint residues to zero and clipping tiny negative roundoff. Check all slope jumps against the v13 event table; a missing event is treated as zero only if the independent slope-jump replay agrees. The three v13 jump contributions are retained under the same symmetric attribution convention. No reconstruction is performed across gaps.

Let x=(Q-A)/(B-A), y=Omega(x), A0=int y dx. Edge defect is abs(b-a)/(a+b). Profile defect is int |y(x)-y(1-x)| dx / (2 A0). The common refinement includes original and reflected knots and all piecewise-linear zero crossings of the odd difference. Integrals use affine cells, not the 101-point presentation grid. Odd moments M_k=int (2x-1)^k y dx / A0, k=1,3,5, use four-point Gauss-Legendre quadrature, exact for these polynomial integrands in exact arithmetic. Centroid is (1+M_1)/2. Area quantiles use the exact affine area primitive and a 50-step bisection. The central 50% area interval is the interquartile interval, not the shortest possible half-area interval. Effective width A0^2/int y^2 dx is normalized by total lobe extent. Central half mass is area fraction in [0.25,0.75]. Peak locations report first and last exact nominal maxima; near ties may move under stencil or roundoff.

### Moment and odd-profile attribution

For slope jumps J at normalized t, using x derivatives (multiply parent Q derivatives by B-A), reconstruct the Dirichlet profile as

    y(x) = sum J [max(x-t,0) - x(1-t)].

Each jump family (endpoint handover, channel birth/death, primitive slope change) defines its own signed profile, with zero endpoints. Their sum recovers the full nominal profile. The split is a convention, not a causal intervention. For odd k the Dirichlet second antiderivative of (2x-1)^k is K_k=((2x-1)^(k+2)-(2x-1))/(4(k+1)(k+2)); thus M_k=sum J K_k(t)/A0. The odd part of each reconstructed family is (y_c(x)-y_c(1-x))/2. Integrate its absolute value and its signed projection against sign of the total odd part. The projected contributions add to the total L1 defect. The cancellation fraction is 1 - total odd L1 / sum of family odd L1 norms. Tiny negative or unstable fractions near vanishing activity may reflect numerical roundoff; they are not certified physical measures. Odd mass fractions measure the distribution of |odd| in the central half and two outer quarters; symmetry makes the two outer fractions equal in exact arithmetic.

### Matched stencil comparison

Group by window and exchange indices, then sort valid lobes by opening Q in each of 8 configurations (h=1,2,4,8; three/five point). Match only if all eight counts are equal and nonzero and each ordinal lobe has a positive common intersection of all eight Q intervals. If any lobe fails, the whole group is excluded from matched statistics. `match_status.csv` records the groups with at least one valid lobe; all-invalid groups are not included. `matched_stencil_moments.csv` records all matched IDs, reference bounds and extrema/ranges of measures. This is a conservative ordinal correspondence diagnostic, not an independent experiment or physical continuation. It compares normalized lobes, whose Q bounds may differ. No solver error bound or subgrid certification is supplied.

## Outputs

- `profile_moments.csv`: one row per valid lobe, stable parent row ID, contact coordinates, edge/profile defects, area, peak, centroid, quantiles, effective width, odd moments and signed contributions, reconstruction checks.
- `profile_samples.csv.gz`: 101 normalized presentation samples per lobe (original/even/odd). All integration is performed using actual affine nodes, not these samples.
- `matched_stencil_moments.csv`, `match_status.csv`: matching and persistence ranges.
- `population_quantiles.csv`: descriptive quantiles over correlated observations.
- `extended_profile_symmetry.html`: self-contained interactive selector for all profiles, reflected profiles and even/odd parts. Visual normalization by profile maximum. The HTML has no external assets; visual inspection in a browser is recommended.
- `kappa_postselection.csv`: unchanged parent data.
- `run_report.json`, `output_sha256.txt`: genealogy, counts, errors, versions and hashes.

## Local preflight

Full real-data execution succeeded, including compressed samples and HTML generation. Source manifest includes all preflight outputs and log. The initial validation incorrectly compared active-only subcells to all subcells; fixed by checking against the authenticated segment summary. The full run then passed. No Python 3.6 compatibility test. The browser rendering of the self-contained HTML was not tested interactively. All inputs are inherited correlated numerical data. The solver uncertainty is unknown. All quantitative results are conditional on the parent nominal interpolation. No physical law or universal invariance is claimed.
