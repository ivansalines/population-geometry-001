# Population Geometry v18 — Local Balance Ordering Inversion & Contraction Geometry Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Purpose
Reconstruct isolated sign-changing zeros of P=L+R directly from v8 pair fields on the 400 root-bearing segments. Preserve pair identity by radius and physical winding-pair labels. Compare complete unique-root segment geometry with complete v17 eligible-lobe geometry. No new solver run, physical time, or physical curvature is involved.

## Inputs and run
Requires authenticated v8, v16 and v17 output directories (or their server sendback ZIPs). The parent helper checks all listed output hashes and the v8/v13/v16 lineage references. Parent manifests are recorded in the report. The output directory must be empty or absent. On the server, from `/nfs-mount`:

```bash
B=population_geometry_local_balance_ordering_inversion_contraction_geometry_v18_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v8 population_geometry_v8 \
  --parent-v16 population_geometry_v16 \
  --parent-v17 population_geometry_v17 \
  --out-dir population_geometry_v18 2>&1 | tee population_geometry_v18.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v18 population_geometry_v18.log "$B"
```

Dependencies: see requirements.txt. Synthetic checks can be run with `python scripts/inspect_population_geometry_v18.py --self-test`. The included preflight was run against the actual authenticated server sendbacks, not synthetic population data. The launcher checks the source manifest (including preflight files).

## Method and definitions
- `segment`: one isolated sign-changing zero per pair over the root-bearing contiguous segment. All candidate zeros and counts are retained; zero intervals and tangencies are not sign-changing zeros. Q nodes are unit spaced even when derivative stencil stride differs.
- `selected`: exactly one eligible v17 lobe per exchange and shared roots consistent within 1e-8 Q. Recover Qi,Qj from first_pair, check against v16 and the primitive crossings. No nearest-root imputation.
- Delta_ij = Qj-Qi for radius-index i<j; order is the list of pair indices sorted by Q. A tie within 1e-8 Q is screened, not declared physically degenerate.
- Span, population RMS about the mean, mean absolute pairwise gap; check sum_{i<j}(Qj-Qi)^2 = n^2 RMS^2. The span differs from the median individual inter-balance distance used in v17.
- Compare adjacent discrete centers only at fixed width and stencil; the same index is a relative radius role, not the same physical pair. Opposite order is observed at the two centers; optional secant zero is a descriptive estimate under linear interpolation, not a measured continuous crossing. No extrapolation.
- Compare nested windows at fixed center/stencil using exact physical pair labels. Shared values are inherited from the same primitives; exact agreement is a consistency check, not independent evidence.
- Preserve v17 peak endpoint identity, interval state, area median, and compensation for each eligible lobe. Peak coincidence does not imply a unique peak. No causal inference from rank association.
- All kappa postselection bytes copied unchanged. No kappa used for selection.

## Outputs
`root_inventory.csv`: one row per physical-pair occurrence in each root segment, candidate roots and counts.
`window_order_geometry.csv`: all 400 configurations, coverage flags, span/RMS/mean gap and permutation in both modes.
`signed_pair_gaps.csv`: oriented gaps per exchange for complete configurations, including gap per index separation.
`eligible_lobe_order_tilt.csv`: all 624 v17 eligible lobes with pair identity, signed gap, tilt, peak identity and Q50.
`adjacent_order_brackets.csv`: consecutive sampled centers and sign-change brackets, secant estimate only when signs oppose.
`nested_pair_consistency.csv`: common physical-pair consistency in nested windows.
`fixed_width_minima.csv`: observed span minima across available centers, by width/stencil/mode.
`center_width_summary.csv`: descriptive aggregate medians and ordering counts.
`stencil_order_persistence.csv`: family coverage and permutation persistence across stencils.
`kappa_postselection.csv`: unchanged v17 file.
`run_report.json`, `output_sha256.txt`: diagnostic summary and output hashes.

## Scope and limitations
All windows/stencils are correlated. The inventory is limited to v8 root-bearing segments; it is not a census of all solver branches. Interpolation is nominal piecewise affine in Q. The selected mode is conditional on v17 eligibility. No continuous center parameter, physical trajectory, stability certificate, or independent prediction is claimed. Numerical screens do not represent physical uncertainties. Stencil persistence is descriptive, not a probability.
