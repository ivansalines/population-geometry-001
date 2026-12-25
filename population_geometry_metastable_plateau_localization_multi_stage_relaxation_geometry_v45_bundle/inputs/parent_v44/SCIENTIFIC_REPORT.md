# v44 historical clock reconstruction

Authenticated 13 v43a outputs and 1 required v42 population file; parsed 863 logs; matched 719; exact reference cases 2.
Conditional clock envelope checked over 586 reference intervals. Mean calibration scale 0.904919253; use leave-one-case-out rows for transfer error, not training residual.

Target logs available: 861 / 861. Unavailable target logs are not imputed. No integrations executed.

## Limitations
- Clock bounds conditional on growth only at specified accepted-step multiples, no unmodeled increase and printed rounding. Not statistical confidence intervals. Historical protocol may differ; exceeding source max_steps is flagged.
- Calibration uses only two W4 references; transfer to W1/W2 not validated. Calibrated point estimates are exploratory.
- Energy fraction is relative to each matched terminal energy, not equal absolute energy or state distance.
- Force observations are pre-update; sparse first and persistent crossings cannot certify true crossings or uninterrupted residence. Nonconverged clocks end at last observed sample.
- No physical time, gate dynamics or causal mechanism established.
