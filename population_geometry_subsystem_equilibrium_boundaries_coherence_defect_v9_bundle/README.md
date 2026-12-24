# Population Geometry v9 — Subsystem Equilibrium Boundaries & Coherence Defect Audit

## Scope

Numerical diagnostic on the authenticated v8 windows and v3 primitive unit-pair fields. No new solver calculation, continuous winding, physical metric, solver error bound or dynamic stability claim. The output is classified `NUMERICAL_DIAGNOSTIC_ONLY`.

## Run

From the working directory containing the parent output directories (or substitute their complete sendback ZIP paths):

```bash
B=population_geometry_subsystem_equilibrium_boundaries_coherence_defect_v9_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v3 population_geometry_v3 \
  --parent-v8 population_geometry_v8 \
  --out-dir population_geometry_v9 2>&1 | tee population_geometry_v9.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v9 population_geometry_v9.log "$B"
```

Output directory must be empty or absent. `--self-test` runs analytic checks only; `--summary-only` skips the large pointwise export and plotting; `--no-plots` skips plotting but retains pointwise export. Python 3.13 used in local preflight; Python 3.6 not tested. Dependencies in requirements.txt. The launcher checks the source manifest. Parent output manifests and their genealogy are verified; ZIP discovery excludes nested preflight copies.

## Definitions and tests

For each specular pair let P=L+R, D=R-L. Let SL and SR be the sums of the left and right terms, and Z the singleton for odd widths (zero for even widths). The singleton is fetched directly from v3, not obtained by subtraction of aggregate fields. Define CP=sum|P|-|SL+SR| and CD=sum|D|-|SR-SL|, nonnegative in exact arithmetic. The exact sampled identity is

```
G_half = |SR-SL| - |SR+SL|
G_coarse = G_half - |Z|
G = G_coarse + CD - CP
```

The full G is independently calculated from the paired channels; the equality is an algebraic replay. The empirical questions are the distribution of CP, CD, the resolved changes in the boundaries, and the influence of Z. Tiny negative CP/CD from roundoff are retained, not clipped. All primitive pair values and screens are checked against v3. The aggregate and every v8 G event and collective root are replayed. Each contiguous segment is treated separately. No bridging missing Q samples. The inherited root method may bridge arithmetically unresolved samples inside a contiguous segment; the resulting interpolation is descriptive.

Let F be the sum of the inherited primitive arithmetic screens. Use 2F for full and coarse G, 4F for CD-CP (conservative triangle bound for the inherited screens). These are not solver error bounds. Half-sum roots also use their own primitive screens, so their interpolation may differ from that of the common-screen coarse margin; report both. Order-match events only when crossing counts and directions agree over the same segment; this is a descriptive matching, not a homotopy or uniqueness certificate. For the odd singleton effect compare G_half and G_coarse; for the coherence defect compare G_coarse and G. Unmatched topologies are retained without forcing a shift. `nearest_half_distance` is a proximity diagnostic, not an ordered match. Kappa comparisons are postselection only, retaining the constant and both autonomous rules at all three anchors, without fitting or selecting any anchor.

The local shift prediction uses the nominal sampled G at the coarse root and its one-unit segment slope, rather than silently assuming the sampled coarse margin is exactly zero in that segment when a bracket spans unresolved values. For roots on the same unit interval the linearization is an algebraic consequence; cases crossing intervals are reported separately. It is not a prediction using independent data. In addition, compare interpolation of sampled G with G reconstructed from interpolated primitive terms: absolute values need not commute with interpolation. Split each bracket into linear pieces at zeros of P, D and Z; the reported candidate count is for the same crossing direction, not a uniqueness certificate. Exact zeros at knots are candidate locations. No continuous physical root asserted.

## Outputs

- `boundary_defects.csv`: every G boundary, half/coarse matches, signed shifts, CP/CD/Z, local shift estimate, arithmetic resolution, and primitive interpolation diagnostics.
- `subsystem_events.csv`: separate left/right, half-margin and coarse-margin events.
- `collective_root_defects.csv`: defects and margins at collective roots, both sampled-field and primitive-interpolated reconstructions.
- `parent_event_replay.csv`: v8 event replay.
- `kappa_postselection.csv`: all historical kappa rules and anchors after geometric selection.
- `coherence_fields.csv.gz`: complete sampled fields (unless summary-only).
- `boundary_defects.html`: boundary map (unless no-plots or summary-only).
- `run_report.json`, `output_sha256.txt`: results, limitations, and output hashes.

## Real-data preflight

The included preflight was run against the actual v3 and full v8 sendbacks using `--summary-only`. Both parents passed all 24 output hashes. 308479 aggregate and 818662 paired rows checked; 687 G boundaries and 400 collective roots replayed. The common-screen coarse margin matches 391/399 even boundaries and 256/288 odd boundaries to 1e-7 Q. All 40 resolved coherence defects are negative at the observed boundaries. The remaining even cases are W4–W12 lower boundaries. Odd singleton inclusion also shifts boundaries before coherence defects are introduced. 286/288 odd events can be matched to the half-only margin by ordered topology; two cannot. The 35 non-same-unit-segment local shift predictions have median error 0.070828 Q and max error 1.544328 Q. The largest observed difference between sampled-margin and primitive-interpolated candidate locations is 0.719134 Q. No new solver runs. Full pointwise export and HTML generation are left for the server run.

Sources: `scripts/inspect_population_geometry_v9.py` and the retained `scripts/parent_reference.py` (copied from the v8 bundle, itself the v7 reference implementation). All generated preflight files and the execution log are retained.
