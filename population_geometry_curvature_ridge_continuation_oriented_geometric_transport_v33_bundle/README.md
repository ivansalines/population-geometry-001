# Population Geometry v33 — Curvature Ridge Continuation & Oriented Geometric Transport Audit

Classification: `NUMERICAL_DIAGNOSTIC_ONLY`.

## Run

Python 3.13 recommended; NumPy and pandas requirements are inherited. Parent directories or sendback ZIPs are accepted. All five parent manifests (v28–v32) and the original v1 point-table SHA256 are authenticated. All inherited Python sources are included. Output directory must be empty.

```bash
B=population_geometry_curvature_ridge_continuation_oriented_geometric_transport_v33_bundle
unzip -q "$B.zip"
set -o pipefail
PYTHON_BIN=python3.13 OPENBLAS_NUM_THREADS=1 \
  bash "$B/scripts/run_on_server.sh" \
  --parent-v1 population_geometry_v1 --parent-v28 population_geometry_v28 \
  --parent-v29 population_geometry_v29 --parent-v30 population_geometry_v30 \
  --parent-v31 population_geometry_v31 --parent-v32 population_geometry_v32 \
  --out-dir population_geometry_v33 2>&1 | tee population_geometry_v33.log
zip -qr "${B%_bundle}_sendback.zip" population_geometry_v33 population_geometry_v33.log "$B"
```

`--self-test`: synthetic tests only. `--baseline-only`: nominal geometry only. `--smoke`: one inherited strong locked witness, both signs at 1e-6; not production. Full run uses the strong and weak inherited witnesses plus four exactly restricted support controls where nonempty, both signs and 1e-8/1e-6. All sixteen inherited affine cases are replayed per sign/amplitude. No solver run.

## Geometry and tracking protocol

Use the same 15,117 eligible Converged points, component 4, branch 0, and v29 normalized energy graph. W is the discrete winding n; Q is not time. Evaluate absolute spherical normal holonomy and absolute Gaussian finite-difference proxy. Normal slopes use exact Fraction subtraction before float conversion; finite perturbations use a linear stencil update in float, exact rational constraints and root replay separately. Compare central differences at half-width h=1 and h=2; all intermediate neighbors must exist. Cells require four valid normals. h=2 changes the cell domain; comparisons use common cells including transverse anchors and exclude gaps. Three inherited E scales 0.5, 1, 2.

A directional crest is a strict transverse three-point maximum in a slice, refined by the vertex of a local quadratic; flat or unresolved peaks are excluded. Both traversal axes are measured (axis=0: increasing W, transverse Q; axis=1: increasing Q, transverse W). This is not a rotationally invariant Hessian ridge. A separate stricter nominal prominence threshold 1e-6 times the local field magnitude tests peak selection. Fixed-level contours are linearly interpolated crossings of the 25th, 50th, 75th percentiles of the h=1 field on the common cell support; levels are held fixed across h and finite perturbations at the same E scale, not across E scales. Crossing sense is retained. A contour is not a crest. Neither is a dynamical orbit.

Continuation uses mutual-nearest matching in adjacent integer slices, maximum two transverse grid units, same edge-connected component, same contour crossing sense, and all cells in the swept rectangle (including transverse anchors). Ties break tracks; gaps are never bridged. Track counts include singleton fragments; angular statistics pool segments of tracks containing at least three points. Positive chart angle is toward increasing W when oriented toward increasing Q; Q-constant chords are excluded from angle statistics. Report height changes in normalized E, both endpoint coordinates, signed and absolute projected turning at interior vertices, and signed/absolute tangent rotation relative to minimal normal transport along adjacent nodes. Cell-center normals and heights are interpolated, not exact continuum quantities. Local curvature proxies and angle are metric/scale dependent.

## Finite perturbations and shoulder discrimination

Reconstruct exact root L and h=1 boundary-gradient G constraints and confirm rank 156 on 272 coordinates. Inherited strong/weak locked witnesses and four localized support nullspaces are tested (Q<550, Q>550, W<=11, W>=13); directions maximize h=1 holonomy sensitivity within each restricted exact subspace and are rationalized back into it. These are restrictions of the inherited support, not moved equilibria or translated source stencils. All exact root constraints and h=1 boundary gradient constraints are checked. h=2 does NOT inherit that boundary lock; report measured boundary normal change and total signed holonomy variation separately. Inherited root validity requires nonzero slopes and valid original affine cells. Report all births/losses and matching shifts within Q=520–580, along-slice mutual nearest same component/sense, at most two transverse units. These are geometric feature correspondences, not unique material trajectories. Very small shifts may be dominated by floating point; compare signs and amplitudes. Recompute track statistics for finite perturbations. Shoulder controls use |delta holonomy| with centers 540, 550, 560, side windows 3–18 grid units and center +/-3; report sums and per-cell means to account for varying support. Changing diagnostic center is not changing physical equilibrium. A response crest is not assumed to be a nominal curvature crest. No claim of solver admissibility or physical torsion.

## Outputs

- `nominal_summary.csv`, `nominal_tracks.csv`, `nominal_points.csv`: full catalogues including chart angles, graph height, tangent transport, field and prominence; numeric axis coding above.
- `fixed_levels.csv`, `stencil_comparison.csv`: fixed reference levels and matched transverse positions; common support.
- `support_spaces.csv`, `exact_witnesses.csv`, `root_replay.csv`: exact support dimensions and rational perturbations, all nine affine roots and beta.
- `feature_response_summary.csv`, `feature_matched_shifts.csv`, `finite_track_summary.csv`: finite correspondence counts/shifts and continuation statistics. Matched-shift table stores changes exceeding 1e-12 grid units; summary includes all matched values.
- `shoulder_controls.csv`, `boundary_replay.csv`: amplitude, direction, scale, stencil and diagnostic center controls; boundary normal response and signed/absolute holonomy activity.
- `run_report.json`, `output_sha256.txt`: provenance, limitations and output integrity. Selected local smoke outputs and log in `preflight/` (not a full production replay).

Synthetic test checks ascending quadratic ridge interpolation, no crest for a monotone field, fixed-level crossings, and broken tracks across a missing slice. No inference of universal or dynamical law from the nominal catalogue. The full server run is the requested next audit.
