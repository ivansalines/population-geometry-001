# Population Geometry v28 — Structured Energy Perturbation & Joint Cancellation Geometry Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Run

Python 3.10+; NumPy and pandas. The original source energies and the authenticated v27 output are required. Input paths can point to output directories or sendback ZIP files. Output must be empty. No solver run is required.

```bash
B=population_geometry_structured_energy_perturbation_joint_cancellation_geometry_v28_bundle
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v1 population_geometry_v1 --parent-v27 population_geometry_v27 \
 --out-dir population_geometry_v28 2>&1 | tee population_geometry_v28.log
```

The launcher verifies the source manifest. Use `--self-test` for synthetic checks only. The supplied preflight is an actual local run on the archived v1 and v27 sendbacks. The exact v27 reference source is included without modifications as `energy_reference_v27.py`. Both kappa postselection files are copied verbatim.

## Scope and linear algebra

For the 16 raw-projector cases at W8–W16, reconstruct the fixed-cell slope numerator N = sum(c_k E_k) from exact archived decimal energies. Authenticate all parent hashes, regenerate every coefficient independently through the inherited stencil definitions, and verify exact rank-one separability on W and Q. The common W factor is (1,-6,14,-14,0,14,-14,6,-1); its generating polynomial is (1-z)^7(1+z). All moments use centered coordinates. Exact rational Gaussian elimination gives the rank and nullity on the union of **nonzero** coefficient coordinates; W12 is absent, and the nullity is not a dimension of a physical state space. Four Richardson identities relate five-point h=1..4 to three-point h and 2h. No normalized-projector energy-space claim is made.

## Structured response

Test bounded rational polynomial and parity fields, normalized on the common finite union. Fields are set to zero outside that union. The `efficiency` is |c dot z|/||c||_1 for ||z||_inf=1; a zero exact response has no finite fixed-cell cancellation radius along that probe. The 33x33 plane-wave grid measures the modulus of the complex separable transfer divided by the unrestricted L-infinity dual bound. This is a deterministic spatial/parameter-grid diagnostic, not a physical frequency or stochastic uncertainty model. Exact polynomial and parity annihilation is separate from the floating-point Fourier grid. The rank and null tests concern the numerator alone. The six selected probes are also evaluated at three absolute energy amplitudes against all four focus cases, recomputing collective, original, frozen and projected roots exactly. A null numerator does not in general protect root locations or the normalized beta (mean slope may change).

## Joint geometry

For h=4 and h=7, separately for each method, form a two-row linear map A with zero-padded energy coordinates. The target is -N. The image of the unit L-infinity box under A is a two-dimensional zonotope. Its supporting facet normals are perpendicular to its nonzero generator columns. The exact equality radius is the maximum of |u dot N|/sum_k |u dot A_k| over these normals. Construct an exact attaining primal perturbation by saturating coefficients on the selected face and allocating the remaining tangential component among free generators. Verify both equalities and the achieved radius in rational arithmetic; the dual bound certifies optimality. A synthetic example verifies that equality and common crossing radii need not coincide. The sign-compatible common worst-direction witness, if it exists, proves the sharp weak crossing radius equals the maximum individual radius; 101% gives strict sign reversal. Check this separately for all four focus operators together. Exact simultaneous equality is certified for each two-row method only, not for all four together. Export each perturbation as exact rational strings. Evaluate exact local roots at equality and at 101% of the equality/crossing radii, including original/projected order and cell preservation. These are local tests, not global crossing uniqueness or tangency certificates. The probes and witnesses are not certified solver-admissible perturbations and do not estimate solver error.

## Outputs

- `separable_q_factors.csv`, `exact_moments.csv`: exact factorization and moment tests.
- `structured_response.csv`, `fourier_response.csv`: fixed-cell sensitivity of each operator to structured probes.
- `joint_geometry.csv`: individual radii, joint equality and crossing radii, exact equality radius and dual normals.
- `joint_witness_deltas.csv`, `joint_witness_replay.csv`: exact perturbations and local cell/order/sign verification.
- `structured_local_replay.csv`: local root effects of selected fields, including numerator-null fields.
- `kappa_postselection.csv`, `kappa_new_postselection.csv`: unchanged.
- `run_report.json`, `output_sha256.txt`: checks, limitations, versions and hashes.

All arithmetic certificates refer only to archived decimal data and the inherited affine cell. Floating CSV values are reporting approximations; exact coefficients, moments, numerator changes and witnesses are rational strings. No physical time, solver-admissibility, independent samples or upstream solver uncertainty is inferred.
