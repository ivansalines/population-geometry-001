# Population Geometry v31 — Two-Path Frame Transport & Discrete Holonomy Geometry Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Run
Python 3.10+; NumPy and pandas. Run in the population workspace with v1, v28, v29 and v30 output directories, or corresponding sendback ZIPs. No new solver run is required. Use an empty output directory. `--self-test` and `--matrix-only` are optional; the latter performs authenticated matrix/geometry preflight but skips nonlinear witness replay.

```bash
B=population_geometry_two_path_frame_transport_discrete_holonomy_geometry_v31_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 bash "$B/scripts/run_on_server.sh" \
 --parent-v1 population_geometry_v1 --parent-v28 population_geometry_v28 \
 --parent-v29 population_geometry_v29 --parent-v30 population_geometry_v30 \
 --out-dir population_geometry_v31 2>&1 | tee population_geometry_v31.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v31 population_geometry_v31.log "$B"
```

## Genealogy and metric
Authenticate every output manifest entry from v28 (11), v29 (11), and v30 (15); verify parent manifest links and v1 SHA256. Use the same 15,117 eligible Converged points, component 4, branch 0, and exact 272 energy perturbation coordinates. Reconstruct the rational profile and root constraints, verify the archived v30 matrix arrays and compare the Euclidean kernel projectors (dimensions 176 and 184). The scripts v27–v30 are retained unmodified. Kappa references are copied unchanged in the full replay.

At each eligible central-stencil node use graph coordinates x=W/sw, y=Q/sq, z=E/(se*f), where f is 0.5, 1, or 2 and the denominators are inherited from v29. The upward unit normal is normalized (-sw*central_W(E)/(se*f), -sq*central_Q(E)/(se*f), 1). Subtract rational energies before converting to float. Require all neighbors at every vertex; no gaps are bridged. Neither W nor Q is physical time.

## Two-path connection
Use the minimal SO(3) rotation from one node normal to the next, transporting a tangent vector. For an elementary cell A=(W,Q), B=(W+1,Q), C=(W+1,Q+1), D=(W,Q+1), compare W-then-Q and Q-then-W at C by the signed angle from the latter vector to the former about the upward normal. This orientation corresponds to the A-B-C-D boundary. Reverse orientation reverses sign. An independent implementation evaluates spherical area of the normal polygon using 2 atan2(det(a,b,c),1+a.b+b.c+c.a) on two triangles. Check the alternate diagonal, initial tangent gauge, tangent residual, and a deliberately flat chart connection whose holonomy is zero. The spherical area is equivalent to this particular minimal-rotation connection, not an independent physical observable. A centered bilinear Hessian approximation provides a comparison against Gaussian curvature times graph area. Mixed energy differences alone do not measure Gaussian curvature: the separable curved synthetic graph is a counterexample.

Use all complete elementary cells and overlapping blocks of sizes 1x2, 2x2, 1x4 (W x Q). Block boundaries traverse unit edges and must agree with summed elementary holonomies modulo 2pi. Blocks must contain every elementary cell; no gap bridging. Overlapping blocks are not independent samples. This is a finite block aggregation check, not a continuum limit or solver refinement.

## Differential and nonlinear replay
Analytically differentiate the solid angle with respect to the normalized normals, then through the central gradient stencil to the 272 energies. Only store dense Jacobians for cells touched by the perturbation support (368 elementary cells). Test all three scales and block sizes on both exact constraint kernels; also test stacked elementary scales and central roll-plus-holonomy. Numerical rank thresholds are relative 1e-6 to 1e-12 with absolute floor 1e-15, referenced to the largest singular value of the given operator. Report singular spectra and minimum retained sensitivity; do not infer physical independence or global uniqueness. Compare strongest/weakest central elementary-holonomy witnesses for both kernels and strongest direction of the eight-dimensional root-only profile-active complement. Include three v30 witnesses for regression. Free coordinates are rationalized and pivot back-substituted exactly, with max-coordinate normalization; orthogonal alignment is approximate. Test signed amplitudes 1e-10, 1e-8, 1e-6, inherited from v30. Replay all 16 affine root cases, record validity, nine exact roots and beta. Compare centered finite response to analytic H, roll sensitivity from the archived v30 matrix, signed versus absolute holonomy change and even response. These are energy-coordinate perturbations, not solver-admissible state perturbations.

## Output files
- `connection_controls.csv`: baseline sign distribution, direct path vs spherical area, alternate diagonal, gauge, flat connection, and curvature-area agreement.
- `holonomy_by_winding.csv`, `block_geometry.csv`: local and aggregated nominal geometry; `cell_geometry_scale_*.csv.gz`: cell-level full replay geometry.
- `rank_sweep.csv`, `singular_values.csv`: sensitivity and rank controls on both kernels.
- `operators.npz`: coordinates, ordered cells, affected-cell indices, H_0/H_1/H_2 and orthonormal kernel bases. H rows follow affected-cell indices, not every cell.
- `exact_witnesses.csv`, `root_replay.csv`, `witness_holonomy_summary.csv`, `witness_cell_response.csv`: rational perturbations and nonlinear finite checks.
- `run_report.json`, `output_sha256.txt`, unchanged kappa references.

## Retained local preflight
`preflight/` contains the real-data matrix-only output and console log. Synthetic tests passed for a known spherical octant, plane, saddle, separable curved graph, flat connection, analytic derivative and block boundary. Actual data: 12,681 central-stencil normals, 11,412 complete elementary cells, 368 affected cells. All 11,412 cells have negative signed holonomy in each scale; direct path and spherical area agree to better than 3e-16 rad. The approximate curvature-area sign agrees everywhere, but this is not a continuous curvature certificate. All three scales, all four block shapes and both kernels have full numerical column rank throughout the tolerance sweep. Full nonlinear replay is delegated to the server.
