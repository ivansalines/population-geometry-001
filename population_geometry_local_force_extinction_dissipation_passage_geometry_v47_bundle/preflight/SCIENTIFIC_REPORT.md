# v47 — Local force extinction and dissipation–passage geometry

Authenticated v46 23 source / 14 output files; v45 159 source / 16 outputs. No solver executed.
## Edge results
- W1: Fmin falls 60.337x; 2*p10 energy span (5–95% sampled positions) 0.00344887 → 6.08561e-06; local nominal dissipation ratio (low-force samples) 0.83036 → 0.64911.
- W2: Fmin falls 15.963x; 2*p10 energy span (5–95% sampled positions) 0.000213352 → 2.3513e-06; local nominal dissipation ratio (low-force samples) 0.81516 → 0.55049.

## Exact W4 controls
- Q216: diagnostic energy drop / accepted-step sum of Q F_pre² dt = 0.206828.
- Q1269: diagnostic energy drop / accepted-step sum of Q F_pre² dt = 0.176495.

## Threshold sensitivity
- W1, threshold 1.5 × F_p10: width contraction 579.26x; sampled-pair step growth 8.1254x.
- W1, threshold 2 × F_p10: width contraction 566.72x; sampled-pair step growth 8.1148x.
- W1, threshold 4 × F_p10: width contraction 422.31x; sampled-pair step growth 9.0233x.
- W1, threshold 8 × F_p10: width contraction 249.69x; sampled-pair step growth 10.022x.
- W2, threshold 1.5 × F_p10: width contraction 94.862x; sampled-pair step growth 4.0682x.
- W2, threshold 2 × F_p10: width contraction 90.738x; sampled-pair step growth 4.0785x.
- W2, threshold 4 × F_p10: width contraction 81.996x; sampled-pair step growth 4.0705x.
- W2, threshold 8 × F_p10: width contraction 76.479x; sampled-pair step growth 4.0769x.

## Limits
- Energy diagnostic uses centered gradients; conservative Laplacian is not necessarily its discrete gradient. Local dissipation ratio need not equal one.
- Historical force is pre-update, energy post-update; relE reconstructs the local drop for positive monotone energy. Printed values and possible dt growth limit accuracy. Ratio endpoints use nominal printed values, not rigorous rounding bounds.
- Sparse F² quadrature is a diagnostic only, not a bound; spikes and unobserved between-sample variation can dominate. Exact W4 controls do not establish W1/W2 time accuracy.
- Low-force core is defined by sample p10 multiples within a selected band; sample spans and pair occupations are not continuous residence or connected state-space widths. Energy progress is not state-space distance.
- Final 15 points and fixed centers inherited retrospectively from v46. No physical time, metastability, bifurcation, gate or causal inference. Stiffness cases excluded from normalized equilibrium analysis.
