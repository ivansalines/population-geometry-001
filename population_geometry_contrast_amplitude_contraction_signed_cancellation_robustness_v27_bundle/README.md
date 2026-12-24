# Population Geometry v27 — Contrast Amplitude Contraction & Signed Cancellation Robustness Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Run

Python 3.10+ with NumPy and pandas (tested locally with Python 3.13.5, NumPy 2.3.5, pandas 2.2.3). No solver execution. Inputs can be the unpacked output directories or the corresponding sendback ZIPs.

```bash
B=population_geometry_contrast_amplitude_contraction_signed_cancellation_robustness_v27_bundle
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v1 population_geometry_v1 --parent-v26 population_geometry_v26 \
 --out-dir population_geometry_v27 2>&1 | tee population_geometry_v27.log
```

The output directory must be empty. `--self-test` runs only the synthetic checks. The launcher checks the bundle manifest. The audit checks all 11 v26 output hashes and the exact v1 points hash recorded by v26. It retains both kappa postselection files verbatim. Source code is in English. The supplied preflight is the actual run on the archived v1 and v26 sendbacks.

## Four-factor budget

Use the v26 contrasts z=(A,B,C), L=sum(abs(z)), eta=abs(sum(z))/L and f=9*S[1]/132 (zero-based indexing). The affine surrogate norm is |f| L eta ||m||. All 640 parent cases are exported; only the 80 retrospectively affine-compatible cases support identification of that surrogate with the actual error. Five matched scale comparisons per center/method/variant include 4→7 and both adjacent pairs around each minimum. No division by a population median is used for individual ratios.

## Exact archived-energy replay

The 80 affine-compatible cases (center 12, width 8) share a single original and projected affine cell. The program verifies local support using authenticated v26 fields, reconstructs the J stencils directly as rational linear combinations of archived energies and solves the original, collective, frozen and projected roots exactly in the inherited cell. It rejects any case that leaves the cell. The two exact inputs are (1) the decimal strings in v1 parsed as rational numbers, and (2) the binary64 numbers read with the historical pandas default parser mode and converted exactly to rational numbers. The latter is a replay of the parser mode, not a dump of the original server's in-memory floats. The difference between these two results is the representation/ingestion shift; the difference between the v26 float result and the exact binary-input replay is the remaining arithmetic/replay discrepancy. The latter can also include library/platform differences. Neither is a bound on original solver error. Rational arithmetic has no precision truncation in the local algebra; CSV output is rounded to binary64 except source coefficients, which are exact strings. No global root search or tangency certificate is claimed.

## Conditional sign margins

For the raw projector and fixed affine cell, N=w^T s is exactly a linear functional N=sum(c_k E_k). The absolute independent L-infinity radius to N=0 is |N|/sum(abs(c_k)). For relative energy perturbations it is |N|/sum(abs(c_k E_k)). The sign of beta also depends on the nonzero mean slope, so the exact linear margin is for N, not an unconditional beta certificate. Exact source coefficients and a worst-case direction are exported. At 101% of the absolute radius we construct a perturbation and replay the local roots and beta. A second witness uses independent half-last-written-decimal-place perturbation bounds, with the same 101% target. The last written decimal place is NOT a known measurement precision: the archived strings have heterogeneous lengths and the archive was produced from earlier floating-point data. This box is an illustrative uncertainty model only. The binary half-ULP box is a second hypothetical model, not an upstream solver bound. The two bounds are expressed in N units, and their ratios use |N|. The witness checks local cell preservation only, not global crossing uniqueness or physical admissibility.

For all 80 exact cases, independent relative perturbations of slopes at fixed scales give margin |P-N|/(P+N), where P and N are positive and negative term magnitudes of w_i*s_i/S_i. If slopes and scales may independently change by relative epsilon < 1, the ratio multipliers lie between (1-epsilon)/(1+epsilon) and its reciprocal, giving margin |sqrt(P)-sqrt(N)|/(sqrt(P)+sqrt(N)). This is an exact algebraic radius in the specified independent-factor model, not a normalized projection energy-space certificate. The scale normalization common factor cancels from the sign numerator. Contrast-space margins in the 640-row table use independent additive perturbations or independent relative perturbations of the three contrasts, not the underlying energies.

## Output

- `factor_budget.csv`, `matched_factor_ratios.csv`: four-factor budgets, individual ratios and conditional affine status.
- `exact_energy_replay.csv`, `precision_summary.csv`, `precision_failures.csv`: exact local reconstructions and comparisons (failures retained).
- `raw_energy_sign_margin.csv`, `raw_energy_coefficients.csv`: raw fixed-cell margins, local perturbation witnesses and exact rational coefficients.
- `kappa_postselection.csv`, `kappa_new_postselection.csv`: unchanged parent data.
- `run_report.json`, `output_sha256.txt`: classification, checks, versions, limitations, output hashes.

No new physical simulation, time interpretation, independence of correlated stencils, continuous scale interpolation or solver-admissible perturbation is implied. Normalized variants are different diagnostic projections, not just coordinate relabelings. The exact local replay is selected by the inherited affine screen, not independent prediction. The sign and amplitude of the original solver residual remain subject to unknown upstream numerical uncertainty.
