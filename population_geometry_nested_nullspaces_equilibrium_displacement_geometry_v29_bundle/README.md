# Population Geometry v29 — Nested Nullspaces & Equilibrium Displacement Geometry Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Run

Python 3.10+; NumPy and pandas. Run from the population workspace containing `population_geometry_v1` and `population_geometry_v28` (directories or sendback ZIPs). No solver run required. Output directory must be empty. Use `--self-test` for synthetic checks, or `--structure-only` with v28 to reproduce the exact ranks without loading the energy population.

```bash
B=population_geometry_nested_nullspaces_equilibrium_displacement_geometry_v29_bundle
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v1 population_geometry_v1 --parent-v28 population_geometry_v28 \
 --out-dir population_geometry_v29 2>&1 | tee population_geometry_v29.log
zip -qr population_geometry_nested_nullspaces_equilibrium_displacement_geometry_v29_sendback.zip \
 population_geometry_v29 population_geometry_v29.log "$B"
```

The launcher verifies the source manifest. All v28 output manifest entries are checked, and the original v1 point archive hash must match v28. The v27 exact replay and v28 source are retained unmodified. No v27 output is required. Kappa tables are copied verbatim.

## Nested nullspaces

Rebuild the 16 raw fixed-cell operators using the archived separable factors and independent inherited coefficients. On the common 272 nonzero numerator coordinates, define N as the stacked weighted slope numerators; S as the stacked four pair slopes per case; P as the stacked four left endpoint profiles and four slopes per case. Profiles outside the union enter the nominal energy replay but are never perturbed. Exact rational sparse elimination tests inclusion and computes ranks. Orthogonal Euclidean strata are row(S) minus row(N), row(P) minus row(S), and ker(P). Their expected dimensions are 36, 48, 176. This is a finite-dimensional energy perturbation space, not a physical state space.

## Root displacement

For each local affine profile y+t*s, compute the analytic derivative of the root t=-y/s, namely -(dy+t*ds)/s. Apply to collective, four original and four projected roots, using the inherited fixed raw projector I-ww^T/132. SVD of the stacked Jacobian restricted to each orthogonal stratum is a Euclidean L2 susceptibility, not an L-infinity optimum or a solver-admissible response. The relative singular values expose numerical floors. Select dominant root-response directions in the first two strata and, wherever nonzero, a centered mixed energy direction; the profile-null stratum uses a geometric probe. Rationalize free coordinates and solve the exact pivot equations to produce exact kernel witnesses, normalized to unit L-infinity amplitude. Verify every corresponding constraint exactly and report numerical stratum alignment. Replay all 16 cases at 1e-12, 1e-10, 1e-8 absolute energy amplitudes. Preserve cell failures; exact profile-null witnesses must leave all nine roots unchanged whenever replay succeeds. Report beta, ordering, exact root shifts, and linear prediction error. These are local roots, not global equilibria or certificates.

## Energy flag transport (additional independent diagnostic)

Ivan's observation: the energy flag in the convergence region displays transport torsion. This audit operationalizes a separate **graph-frame proxy**, not a claim that the historical flag was defined this way. For the authenticated eligible Converged component 4 / branch 0, embed (W,Q,E) using global coordinate ranges. At each eligible node, use centered Q and W graph tangents; orthogonalize the W tangent against the Q tangent. Along each consecutive Q edge at fixed W, minimally rotate the first Q tangent onto the second. Measure the signed angle of the transported transverse vector relative to the actual next transverse vector about the new Q tangent. Report ordinary tangent turn separately. This isolates roll relative to the minimal rotation, not physical torsion in time. All required neighboring points must exist in the same filtered population; no interpolation across gaps. Repeat with energy-scale denominators 0.5x, 1x, 2x; signed values depend on coordinates, orientation and metric. Recompute locally under each exact kernel witness, including the profile-null witnesses. Exact energy differences are formed before converting to float. Roll changes at the floating-point floor must not be interpreted as physical. This does not establish a causal or dynamical link between cancellation and transport.

## Outputs

- `nested_geometry.csv`: exact ranks, dimensions, orthogonal projector checks.
- `root_singular_values.csv`: response spectra and relative scale.
- `exact_witnesses.csv`: rational unit directions, exact constraint counts and numerical layer residual.
- `root_replay.csv`: exact shifts, affine cell/order and beta response.
- `energy_flag_transport.csv`, `energy_flag_by_winding.csv`: baseline signed roll, tangent turn, scale dependence.
- `energy_flag_perturbed_transport.csv`, `energy_flag_response_summary.csv`: local signed roll response by layer, witness and amplitude.
- `kappa_postselection.csv`, `kappa_new_postselection.csv`: unchanged.
- `run_report.json`, `output_sha256.txt`: provenance, limitations and output hashes.

## Local preflight

The archived v28 sendback was authenticated locally; the structure-only run confirmed ranks 12/48/96 and strata 36/48/176, with projector idempotence errors below 1e-13. Synthetic planar and mixed-energy graph checks passed, as did six exact-kernel direction tests on the real operator matrices. The full v1 energy replay and transport map are deliberately left to the server. No numerical results from those unexecuted stages are asserted here.
