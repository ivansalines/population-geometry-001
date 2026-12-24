# Population Geometry v19 — Radial Mode Contraction & Residual Geometry Persistence Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Purpose

Remove the common Q translation from each v18 inventory of isolated local balance roots. Measure the signed orthonormal radial polynomial coefficients, the contraction of their magnitudes across adjacent discrete centres, and the relative persistence of the higher-order geometry. Test whether deleting a mode or a root preserves the ordering, and whether interpolation between neighbouring centre configurations predicts the held-out centred geometry. These are different tests, not interchangeable evidence.

## Inputs and run

Requires the authenticated `population_geometry_v18` output directory, or its original server sendback ZIP. All entries of its `output_sha256.txt` are verified before using the root inventory, window geometry, signed pair gaps, run report and unchanged kappa postselection. The v18 root inventory is the input, not a fresh extraction of v8 primitive crossings. For the supplied preflight the parent manifest SHA256 is `67c9483e88dbbf2a28fa2db20ae2d78ef1d7b7e193ebc57f76ed4abb45fb8a99`.

```bash
cd /nfs-mount
B=population_geometry_radial_mode_contraction_residual_geometry_persistence_v19_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v18 population_geometry_v18 \
  --out-dir population_geometry_v19 2>&1 | tee population_geometry_v19.log
zip -r "${B%_bundle}_sendback.zip" population_geometry_v19 population_geometry_v19.log "$B"
```

The output directory must be empty or absent. `--self-test` runs synthetic checks without a parent. Python dependencies are listed in `requirements.txt`. The launcher verifies the bundled source and preflight manifest before execution. The preflight contains the actual local replay against the authenticated server sendback; no new solver runs are required.

## Definitions and tests

* For roots `x_i` ordered by increasing pair radius, define `u=x-mean(x)`. Build a discrete Euclidean orthonormal polynomial basis by QR of the Vandermonde matrix on centered and scaled radius, oriented by positive projection onto the corresponding monomial. Coefficients `a_k=<e_k,u>` are signed; `a_k^2/||u||^2` is the relative squared-norm fraction. The constant term is removed. Full-basis reconstruction is an identity. The reported `max_basis_replay_error` is the maximum of absolute coordinate reconstruction and absolute squared-norm closure errors (two different numerical checks combined as a diagnostic maximum, not a physical error bound).
* Partial reconstruction keeps degrees 1 through k after removing the common translation, using ALL roots for the coefficients. Test all pairwise signs with a numerical tie screen of 1e-8 Q. It is an in-sample truncation test, not a forecast.
* Adjacent-mode changes compare fixed width, stencil and rank role at adjacent centres separated by one unit. Ratios of absolute coefficients are omitted if the initial magnitude is <=1e-8 Q. Secant estimates are descriptive, only for opposite resolved signs; no continuous crossing or time derivative is established.
* Cluster geometry omits each root in turn (n>=3) and measures the remaining span divided by the original span, as well as the distance of the omitted root from the remaining interval. This avoids selecting only the outer omission after seeing the geometry.
* Leave-one-root-out: fit on the other n-1 roots only, then predict the omitted root. Fixed models: constant in r, linear in r, quadratic in r, linear in r^2, quadratic in r^2 (only when degree <= n-2). The last is A+B*r^2+C*r^4, not a quadratic in r. Equal-degree models have identical parameter counts. No fit or model selection uses the held-out root. Compare its ordering with every retained root (ties screened at 1e-8 Q). Inner and outer omissions are extrapolations in radial coordinate, explicitly flagged; interior omissions are interpolation. These are local held-out tests, not independent solver predictions. Relative error uses the observed full span only for evaluation, never for fitting.
* Leave-one-centre-out: at fixed width and stencil, predict the centred vector at a discrete centre using the arithmetic mean of centred vectors at the two immediate neighbours (both must exist). The central truth is independently centered for evaluation. This predicts shape only, not the common Q position. No extrapolation across centres.
* Kappa is copied byte-for-byte, postselection only. No kappa enters the fits, selection or comparisons.

## Outputs

- `radial_modes.csv`: coefficient, magnitude, fraction, norm and span per mode/window.
- `mode_truncation.csv`: in-sample reconstruction and order scores for every truncation.
- `leave_one_root_out.csv`: each held-out prediction and error, order scores and radial interpolation/extrapolation flags.
- `cluster_geometry.csv`: all single omissions, remaining span fraction, side and separation.
- `adjacent_mode_changes.csv`: signed differences, magnitude ratios and sign-change brackets with descriptive secants.
- `leave_one_center_out.csv`: held-out centred geometry error, order scores and predicted/observed span.
- `center_mode_summary.csv`, `holdout_summary.csv`, `cluster_summary.csv`: descriptive group summaries.
- `kappa_postselection.csv`: unchanged parent bytes.
- `run_report.json`, `output_sha256.txt`: genealogy, counts, replay checks, runtime versions and output checksums.

## Interpretation limits

The nominal affine roots, segments and support are inherited from v18; the audit does not sample the solver again. Adjacent centres compare rank roles, not identical physical winding pairs or trajectories. Overlapping windows, stencils, and holdouts are correlated. The radial model family is a diagnostic design choice, not a physical radial law; an even polynomial in r is motivated by the mirror-pair coordinate and has no privileged status. Four roots yield three relative degrees of freedom, so full-basis recovery cannot certify a governing law. A three-parameter fit to three retained roots is exactly determined and may extrapolate poorly; ordering success does not imply small position error. Stencil agreement is not a physical uncertainty bound. No claim of dynamics, stability, time evolution, or continuous centre crossing follows.
