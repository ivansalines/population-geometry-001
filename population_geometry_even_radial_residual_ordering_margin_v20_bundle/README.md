# Population Geometry v20 — Even-Radial Residual & Ordering Margin Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Purpose and genealogy

Authenticate every output in v8, v18 and v19 manifests and check their manifest linkage. Use v18 root inventories for 400 root-bearing configurations (1,080 roots); the detailed primitive and leave-one-pair-out tests are restricted to the 64 width-8 configurations. The source population is unchanged. No solver run, physical time, or privileged kappa. Kappa postselection is copied byte-for-byte from v19.

At fixed centre c, P(r,Q)=L+R is even under exchanging the two mirror positions. Their actual primitive positions are W_pair_left+1/2 and W_pair_right+1/2. Parity is structural, not a polynomial smoothness claim. For t=r^2, barycentric divided-difference weights normalized to last weight 1 annihilate polynomials of degree less than n-1. At width 8 the weights are (-5,9,-5,1) and D=w.Q. For any one root withheld, quadratic interpolation in t gives error -D/w_i. Use centered coordinates to avoid common-Q cancellation. Orders and ties use 1e-8 Q as a numerical screen, not an uncertainty estimate. For each directed comparison with signed truth gap d, predicted gap = d+e, and the opposing ratio is -e/d; strict reversal corresponds to ratio >1 in the absence of the numerical tie screen.

## Distinct tests

1. Root-only even quadratic interpolation, replayed against v19.
2. Primitive even quadratic and ordinary radial quadratic interpolation: hold out the entire target primitive; interpolate the other three P profiles at every Q on the inherited segment and locate isolated sign crossings of the resulting piecewise affine profile. Only one isolated crossing is accepted; a profile with no or several isolated crossings is not silently resolved. This does not certify absence of tangencies or zero intervals. Target roots enter only scoring, and segment selection is inherited from the collective root. Interpolation/extrapolation in radius is labelled. No extrapolation beyond inherited Q segment.
3. Two-sample secant diagnostic: unlike test 2, this uses the target primitive at two predetermined integer Q samples around median of the three retained roots (floor(anchor)-offset, ceil(anchor)+offset; offsets 2,4,8,16). No target root or target bracket is used to choose the samples. May extrapolate from the two samples but must remain in the segment. Bracketing the truth is recorded for diagnosis only. A single smaller median error does not imply better order recovery.
4. Adjacent-centre residual holdout: D estimate from arithmetic mean of D at centres c-1 and c+1, fixed width and stencil; combine with three roots at c to estimate the fourth. This omits the target zero but uses correlated neighbouring rank roles, not identical physical winding pairs or independent data.
5. Diagnostic slope split: at anchor A=mean of all four observed roots, s_i=P_i(A)/(A-Q_i), with nonzero denominators and slopes. Then D=-sum(w_i P_i(A)/s_i). Using mean sbar as reference, split into -sum(w_i P_i(A))/sbar and -sum(w_i P_i(A)(1/s_i-1/sbar)). This is exact for effective secants and depends on reference convention; not causal or predictive. It is not necessarily a local derivative. Cases with undefined secants omitted from this output.

## Usage

Requires Python 3 and numpy/pandas (requirements.txt). Parent directories or original sendback ZIPs are accepted. Use an empty output directory. Launcher verifies source/preflight manifest. Example from /nfs-mount:

```bash
B=population_geometry_even_radial_residual_ordering_margin_v20_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v8 population_geometry_v8 --parent-v18 population_geometry_v18 \
 --parent-v19 population_geometry_v19 --out-dir population_geometry_v20 \
 2>&1 | tee population_geometry_v20.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v20 population_geometry_v20.log "$B"
```

Self test: `bash "$B/scripts/run_on_server.sh" --self-test`.

## Outputs

- even_radial_residuals.csv: highest available divided difference for every window; order varies with number of roots, do not pool across widths as same observable.
- directed_order_margins.csv: full directed root comparison inventory for width 8.
- primitive_holdout.csv and primitive_holdout_summary.csv: root and primitive surrogates, candidate count and prediction, scoring against truth, no forced choice among multiple roots.
- target_sample_secants.csv and target_sample_summary.csv: two-sample predictions and scores.
- adjacent_center_residual_holdout.csv and center_residual_summary.csv: residual interpolation from adjacent centres.
- primitive_root_secant_budget.csv and primitive_slope_split.csv: diagnostic attribution using observed roots and effective secants.
- kappa_postselection.csv: unchanged v19 file.
- run_report.json, output_sha256.txt: genealogy, limitations, replay errors and output hashes.

Preflight contains full local output on authentic server sendbacks, including smoke.log. Numerical results are nominal and correlated. No physical interpretation, no uncertainty estimate, no independent solver validation. Model choices and sample offsets are diagnostic; they are not fitted to minimize errors. Output summary error medians exclude unavailable predictions, while correct-order counts use all attempted tests as denominator.
