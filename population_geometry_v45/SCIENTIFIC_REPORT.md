# v45 — Residence localization audit

Scope: historical_logs_only. Authenticated 863/863 requested logs; 719 converged historical trajectories and 2 exact controls. Parent v44: 20 files verified.

## Parent coarse stage findings
- W1 Q200: 94.60722–94.63354% of accepted updates in p=0.9–0.99.
- W2 Q789: 98.04445–98.06537% of accepted updates in p=0.5–0.9.

## Fine-scale reference comparison
11/12 identical grid centers; maximum center error 0.0049999999999998; 12/12 exact centers within the conditional candidate range.

## Limitations
- Equal energy progress is not state-space distance.
- Sampled residence estimates assume linear interpolation; step bounds use monotonic energy and printed precision.
- Time bounds conditional on v44 adaptive rule; W4 calibration not validated for W1/W2.
- Last stage ends at numerical termination, not first equality of printed energy.
- Stiffness histories retained but excluded from equilibrium-normalized stages.
- Slow numerical passage is not proof of metastability or physical gates.
