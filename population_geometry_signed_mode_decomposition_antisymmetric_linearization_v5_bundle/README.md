# Population Geometry v5 — Signed Mode Decomposition & Antisymmetric Linearization Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Purpose and genealogy
Use the authenticated v3 unit-pair third-order fields and v4 collective root contributions. Verify all parent output hashes and the v4 reference to the v3 manifest, report and fields. Replay every v4 root contribution at its original interpolation coordinate. No source simulation is rerun. Parent folders or complete sendback ZIPs are accepted. The original population and parent files are read-only.

## Run
From the directory containing the parent outputs:

```bash
B=population_geometry_signed_mode_decomposition_antisymmetric_linearization_v5_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v3 population_geometry_v3 \
  --parent-v4 population_geometry_v4 \
  --out-dir population_geometry_v5 2>&1 | tee population_geometry_v5.log
```

The output directory must be empty. Use `--no-plots` to omit the HTML, or `--self-test` for synthetic checks. Tested locally with Python 3.13.5, NumPy 2.3.5, pandas 2.2.3; Python 3.6 compatibility has not been tested. Install dependencies using `python3.13 -m pip install -r "$B/requirements.txt"` if needed.

## Method
* Widths 2 through 8, every available integer lower winding, Q strides 1, 2, 4, 8, three- and five-point parent estimators. Wider windows are sums of complete unit-pair fields; no gaps are filled. All are parameter-space diagnostics.
* For each width m, Gram-Schmidt on equally spaced coordinates in [-1,1] produces orthonormal discrete polynomial modes, with positive final coefficient of each basis vector. The degree-0 mode is the constant; degree-1 is the centered linear direction. For m=4 it is proportional to (-3,-1,1,3). Degree-2 is the first nonconstant even mode. Degree-3 is the first higher odd mode. The full basis is retained. The centered nonlinear L2 defect is sqrt(sum(c_k^2, k>=2))/sqrt(sum(c_k^2, k>=1)). The linear fraction is c_1^2/sum(c_k^2,k>=1). Width 2 is tautological after centering. The signs of the linear modes are retained; best_linear_windows ranks only positive-oriented cases, and root_modes contains all orientations. All normalized coefficients are divided by the L1 activity, not energy.
* Root extraction uses the sum of the inherited per-unit arithmetic screens (4x for five-point). Opposite significant signs in a contiguous integer Q segment define a descriptive interpolated root; this need not equal the direct collective screen used in v4. The v4 replay uses its exact original brackets. A quadratic sign is resolved if |c2| exceeds sum(|u2_j|*floor_j). Conditional lower/upper bounds for centered nonlinear defect use the L2 norm of the component screens and triangle inequalities, at the interpolated coordinate only. They are not solver error bounds and do not account for uncertainty in root location. Adjacent-window quadratic sign crossings are recorded with their resolution status; they are descriptive interpolations in window-center coordinates, not physical fractional windings. In particular a tiny negative coefficient may be unresolved.
* Common support compares every eligible window of a given width lying inside W3..W17, at exactly the same Q values within each stride/method. This comparison does not condition on a cancellation. The constant mode is removed only for the shape diagnostic; the constant/L1 coefficient is reported, so a linear profile away from a cancellation is not misidentified as balanced.
* Blocked prediction: deterministic Q blocks [32k,32(k+1)] (assign root to left-closed, right-open block). Fit degrees 1,2,3 independently to each unit contribution using 32 samples on each flank; leave a guard of 2h (three-point) or 4h (five-point) on each side so the parent energy stencil footprints of training and holdout are disjoint. No root coordinate enters the fit or block selection. Sum the predicted contributions and detect roots on the held-out integer grid. Score counts, directions, position error and term/sum RMSE; include all eligible empty and mismatched blocks and report root-containing blocks with insufficient support separately. Polynomial fitting is linear in the data, so summing termwise fits is equivalent to fitting the sum with the same design; it is not independent physical validation. All three degrees are reported, not selected by the observed roots. Roots at block boundaries are assigned once; numerical roots are not certified continuous zeros.
* Kappa: postselection only. Compare constant 1/6 with 10 C n/Q for C=11/12 and C=(4pi-1)/(4pi), at lower, midpoint and upper anchors. The implied anchor Q/(60 C) and its fraction through the span are reported for both, with no chosen anchor or fitted kappa. Inclusion of an implied anchor in a span is a geometric observation, not a significance test or a physically admissible fractional winding. Neither historic kappa construction is invalidated or validated dynamically here.

## Output files
- `root_modes.csv`: all root-level shape, resolution, sign and screen diagnostics.
- `mode_coefficients.csv`: each polynomial coefficient and arithmetic projection screen.
- `root_contributions.csv`: unit terms and signed shares at each interpolated root.
- `quadratic_sign_crossings.csv`: adjacent-window sign changes of degree 2, with both-resolved flag.
- `best_linear_windows.csv`: best positive-oriented linearity by width/stride/method (exploratory ranking).
- `common_support_modes.csv.gz`: matched-Q mode diagnostics including the constant component.
- `blocked_predictions.csv`: all eligible blocked predictions, failures, empty blocks and root-bearing unsupported blocks.
- `support.csv`: stencil support and gaps; `v4_replay.csv`: exact parent replay.
- `kappa_postselection.csv`: all postselection references and anchor sensitivities.
- `root_mode_defect.html`, `blocked_prediction.html`: standalone interactive plots.
- `run_report.json`, `output_sha256.txt`: provenance, counts, limitations and output integrity.

The included preflight contains the report, replay, best windows, all root mode diagnostics, parity crossings, and a compact prediction summary from the actual parent sendbacks; the full generated outputs are reproduced on the server. No independent solver error, time dynamics, physical mode interpretation, continuous-winding proof or universal cancellation law is asserted. Shared parent data and overlapping windows imply correlation. The observed center-12 alignment is exploratory, not a prior prediction.
