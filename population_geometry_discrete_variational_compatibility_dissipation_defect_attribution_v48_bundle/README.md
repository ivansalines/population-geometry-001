# Population Geometry v48 — Discrete Variational Compatibility & Dissipation Defect Attribution Audit

## Purpose and genealogy
The v47 complete W4 ledgers exposed a mismatch between integrated diagnostic energy loss and the nominal constrained-gradient dissipation. This audit asks whether the original discrete operators, a finite trial step, and high-frequency field components can generate a similar mismatch without integrating a trajectory. The complete v47 sendback is embedded, including its v46/v45 genealogy. The standalone original solver is checked byte-for-byte against the nested v45 source. Both v47 source and output manifests are checked on each run. No archived intermediate fields are available: this is a mechanism test, not historical attribution.

## Discrete reference
The original solver uses the weighted inner product `<a,b> = 2*pi*dR*dZ*sum(R*a*b)`. Its conservative flux Laplacian L is self-adjoint in that inner product. The exact conservative kinetic energy is `-<rho,L rho>/2`, equal to the sum of squared adjacent differences weighted by radial edge midpoint or node radius. The diagnostic kinetic energy is `(<D_R rho,D_R rho>+<D_Z rho,D_Z rho>)/2`, with the actual centered-difference zero boundary rows. Its gradient is `W^-1 (D_R^T W D_R + D_Z^T W D_Z) rho`. Both energies contain the identical angular and polynomial potential terms. Their gradients are g_c and g_d. Tests verify weighted self-adjointness, edge energy equality and independent central directional derivatives. The exact alternating axial vector is in the centered kinetic nullspace but not the conservative kinetic nullspace; it is not a null vector of the total energy.

## Signed defect identity
At each independent positive normalized test field r, the original code constructs F=-g_c+lambda*r. Set a=dt F, raw=r+a, un=normalize(raw), trial=normalize(floor(raw)), b=un-raw, c=trial-un, s=a+b+c. Define P=dt <F,F>. The exact quartic polynomial energy expansion gives

    E_d(trial)-E_d(r) + P = <g_d-g_c,a> + <g_d,b> + <g_d,c> + R_d(r,s).

R_d is the exact remainder after subtracting the first derivative, including quadratic kinetic and angular terms and polynomial potential terms of degrees 2,3,4 in s. The analogous conservative expansion is evaluated separately. All four signed defect terms are divided by P. Positive terms suppress diagnostic loss; negative terms enhance it; cancellation is allowed. The floor term includes its interaction with normalization by comparing normalized unclipped and normalized clipped trials. Nonlinear mixed terms belong to the remainder, so this decomposition is an explicitly chosen algebraic accounting, not unique causal attribution. Frequency is varied as a controlled input, not counted as an extra additive term. Direct original energy comparisons reproduce the solver's acceptance rule, but the code does not perform backtracking, adapt dt, update a trajectory, or call either relaxation or stability routines.

## Tests and protocols
Preflight: grids 100 and 400, W1 Q200 and W2 Q789; smooth original Gaussian ring and four multiplicative modulations (radial/axial checkerboard and two axial cosines), amplitudes 1e-4 and 1e-2, six isolated dt values. Full: grids 100,200,400; also W4 Q216 and Q1269; five perturbation amplitudes 1e-6 to 0.05; ten dt values 1e-7 to 0.005. Pure signed axial vectors independently test kinetic spectral response. Grid changes are synthetic resolution controls on the same domain; 400 reproduces original discretization. For each trial, verify exact polynomial energy differences against direct evaluation and additive closure to scaled floating tolerance. For each grid and winding check analytic directional derivatives using deterministic random tangent vectors. Signed mode vectors are not physical density states. All states are Gaussian initial fields, not converged solutions or observed bottleneck states.

## Outputs
- `single_trial_attribution.csv`: trial identifiers, pre-state force, nominal and measured losses, four signed defect terms, exact conservative loss, direct acceptance flags, closure residual, constraint and clipping diagnostics. Compare ratios only when nominal loss is nonzero.
- `mode_response.csv`: weighted kinetic ratios and Rayleigh values, including the exact checkerboard control. Cosine indices and checkerboard are distinct.
- `variational_checks.csv`: independent finite difference and weighted symmetry / edge energy controls.
- `variational_compatibility.png`: sampled mode response and trial dissipation ratios.
- `scientific_summary.json`, `run_report.json`, `SCIENTIFIC_REPORT.md`: counts, authentication, residuals and limitations.
- `csv_dictionary.json`: keys, signs, units and definitions; `output_sha256.txt`: output integrity.

## Reproduction
Python >=3.9 with NumPy and Matplotlib. From the directory containing the extracted bundle:

    B=population_geometry_discrete_variational_compatibility_dissipation_defect_attribution_v48_bundle
    set -o pipefail
    PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" --full --out-dir population_geometry_v48 2>&1 | tee population_geometry_v48.log

The included preflight was executed locally without --full. Full is a larger independent static scan, not a reproduction of historical trajectories. No NFS input is needed. Use a fresh output directory to avoid mixing unrelated files. No physical time, metastability, bifurcation or historical causal attribution is established. The original source is preserved, not modified. The test only imports functions from it with the main guard inactive, and overrides grid parameters in memory for synthetic resolution controls.
