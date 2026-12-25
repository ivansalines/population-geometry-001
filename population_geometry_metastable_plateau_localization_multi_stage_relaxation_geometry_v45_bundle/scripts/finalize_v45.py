#!/usr/bin/env python3
"""Generate archival reports, figures, CSV dictionary and output manifest."""
import sys,json,hashlib,csv,gzip
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[1]);s=json.loads((out/'run_report.json').read_text());c=pd.read_csv(out/'parent_stage_bounds.csv');d=pd.read_csv(out/'dominant_windows.csv');r=pd.read_csv(out/'reference_localization.csv');h=d[d['mode']=='historical'];peaks=[]
for w,q in [(1,200),(2,789)]:
 g=c[(c.Winding==w)&(c.Numberline_Q==q)];x=g.loc[g.step_share_lo.idxmax()];peaks.append(dict(Winding=w,Q=q,p_start=float(x.p_start),p_end=float(x.p_end),step_share_lower=float(x.step_share_lo),step_share_upper=float(x.step_share_hi)))
s.update(parent_peak_stage_findings=peaks,reference_tests=len(r),reference_center_exact_matches=int((abs(r.center_error)<1e-10).sum()),reference_max_center_error=float(abs(r.center_error).max()) if len(r) else None,reference_center_inside_possible=int(r.exact_center_in_possible.sum()) if len(r) else 0)
for w,q in [(1,200),(2,789)]:
 g=h[(h.Winding==w)&(h.Numberline_Q==q)]
 if len(g):
  s.setdefault('fine_peak_findings',[]).extend(g[['Winding','Numberline_Q','width','criterion','p_center','share_total','dominates_disjoint_bounds']].to_dict('records'))
(out/'scientific_summary.json').write_text(json.dumps(s,indent=2)+'\n')
fig,axs=plt.subplots(2,1,figsize=(11,8),constrained_layout=True)
for w,ax in zip((1,2),axs):
 for (a,b),g in c[c.Winding==w].groupby(['p_start','p_end']):
  g=g.sort_values('Numberline_Q');xx=g.Numberline_Q.to_numpy(); yy=(g.step_share_lo+g.step_share_hi).to_numpy()/2; xx=xx.astype(float);xx[np.r_[False,np.diff(xx)>1]]=np.nan
  ax.plot(xx,yy,label=f'{100*a:g}–{100*b:g}%')
 ax.set(title=f'Winding {w}: parent stage occupancy (midpoint of step bounds)',xlabel='Q (independent cases)',ylabel='Fraction of accepted updates');ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2)
fig.savefig(out/'parent_stage_geometry.png',dpi=150);plt.close(fig)
fig,axs=plt.subplots(2,1,figsize=(11,8),constrained_layout=True)
for w,ax in zip((1,2),axs):
 for width,g in h[(h.Winding==w)&(h.criterion=='step')].groupby('width'):
  g=g.sort_values('Numberline_Q');ax.scatter(g.Numberline_Q,g.p_center,s=9,label=f'width {width:g}')
 ax.set(title=f'Winding {w}: fine dominant residence centers',xlabel='Q (independent cases)',ylabel='Normalized energy progress',ylim=(0,1.02));ax.grid(alpha=.2)
 if ax.collections:ax.legend()
fig.savefig(out/'fine_localization.png',dpi=150);plt.close(fig)
lines=['# v45 — Residence localization audit','',f"Scope: {s['scope']}. Authenticated {s['authenticated_logs']}/{s['requested']} requested logs; {s['converged_historical']} converged historical trajectories and {s['exact_controls']} exact controls. Parent v44: {s['parent_verified_files']} files verified.",'', '## Parent coarse stage findings']
for x in peaks:lines.append(f"- W{x['Winding']} Q{x['Q']}: {100*x['step_share_lower']:.5f}–{100*x['step_share_upper']:.5f}% of accepted updates in p={x['p_start']}–{x['p_end']}.")
lines+=['','## Fine-scale reference comparison',f"{s['reference_center_exact_matches']}/{s['reference_tests']} identical grid centers; maximum center error {s['reference_max_center_error']}; {s['reference_center_inside_possible']}/{s['reference_tests']} exact centers within the conditional candidate range.",'','## Limitations']+['- '+v for v in s['limitations']]
(out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n')
# Explicit field semantics, with suffix-specific conventions.
fields={'Winding':'Integer winding n.','Numberline_Q':'Integer charge Q, independent population coordinate.','mode':'historical = sparse printed samples; exact = accepted-state ledger.','width':'Window width in normalized energy progress p.','p_start':'Lower energy-progress endpoint.','p_end':'Upper energy-progress endpoint; 1 denotes termination for stages.','p_center':'Midpoint of energy-progress window.','criterion':'Selection metric: step or T; maximize residence.','tie_count':'Number of grid windows tied within 1e-10 relative tolerance; first maximum chosen.','possible_center_min':'Smallest center whose upper duration bound is not below winning lower bound.','possible_center_max':'Largest such center; range not a confidence interval.','dominates_disjoint_bounds':'Winning lower duration exceeds all nonoverlapping alternatives upper durations.','share_total':'Winning estimated duration divided by total duration in same selection metric.','sample_count_inside':'Count of sampled post-energy nodes within window; not time-weighted.','energy_drop_window':'Absolute diagnostic-energy change corresponding to window.','step_share_access':'Estimated updates in window / updates to p=.999.','T_share_access':'Estimated numerical time in window / time to p=.999.','step_share_lo':'Conservative lower stage fraction of total updates.','step_share_hi':'Conservative upper stage fraction of total updates.','T_share_est':'Estimated stage time / estimated total time.','Q_left':'Lower Q of adjacent pair.','Q_right':'Higher Q of adjacent pair, exactly Q_left+1.','delta_center':'Right minus left dominant center.','delta_share_total':'Right minus left estimated residence share.','possible_center_disjoint':'Candidate center intervals do not overlap.','center_span':'Max minus min winning center across widths.','common_window_intersection':'Length of intersection of winning windows across widths.','all_disjoint_dominance':'All widths satisfy disjoint dominance.','historical_center':'Winning center from sparse historical log.','exact_center':'Winning center from dense accepted ledger.','center_error':'Historical minus exact center.','historical_share':'Historical winning share of total in criterion units.','exact_share':'Exact winning share of total in criterion units.','exact_center_in_possible':'Exact center inside historical possible-center range.','sha256':'SHA256 of original log bytes.','path':'Source path, may be server-local.','status':'Parsed relaxation termination status.','archive_match':'v44 archive identity classification.','samples':'Number of printed samples, including initial and final when available.','last_step':'Last observed accepted-update count.','source_max_steps_exceeded':'Historical step count exceeds default supplied solver cap.','reason':'Missing or changed input reason.','k':'Printed accepted-step index, 0 initial.','E':'Original printed diagnostic energy token.','Q':'Original printed charge token.','dt':'Original printed next-proposal step token.','F':'Original printed pre-update normalized residual force token.','lam':'Original printed pre-update Lagrange multiplier token.','relE':'Original printed relative energy decrement token.'}
def meaning(k):
 if k in fields:return fields[k]
 for pre,unit in [('step_','accepted-update count'),('T_','numerical relaxation time')]:
  if k.startswith(pre):return {'est':f'Estimated interval duration in {unit}; historical linear interpolation, exact ledger node difference.', 'lo':f'Lower interval bound in {unit}.','hi':f'Upper interval bound in {unit}.'}[k[len(pre):]]
 if k.startswith(('before_speed_ratio','after_speed_ratio')):return 'Neighbor speed / winning-window speed for equal energy widths = winner duration / neighbor duration; _lo/_hi conservative bounds; empty if unavailable or denominator zero.'
 if k.startswith(('force_','lambda_')):return 'Unweighted sample statistic inside energy window; force is pre-update for historical mode, post-state for exact; lambda only historical. Suffix median/min/max.'
 raise KeyError(k)
keys={'parent_stage_bounds.csv':['Winding','Numberline_Q','p_start','p_end'],'window_residence.csv.gz':['Winding','Numberline_Q','mode','width','p_start'],'dominant_windows.csv':['Winding','Numberline_Q','mode','width','criterion'],'stage_residence.csv':['Winding','Numberline_Q','mode','p_start','p_end'],'reference_localization.csv':['Winding','Numberline_Q','width','criterion'],'adjacent_localization.csv':['Winding','mode','width','criterion','Q_left','Q_right'],'scale_persistence.csv':['Winding','Numberline_Q','mode','criterion'],'historical_samples.csv.gz':['Winding','Numberline_Q','k'],'log_inventory.csv':['Winding','Numberline_Q'],'missing_logs.csv':['Winding','Numberline_Q']}
D={}
for name,key in keys.items():
 p=out/name;op=gzip.open if name.endswith('.gz') else open
 with op(p,'rt') as f:header=next(csv.reader(f))
 D[name]={'key':key,'generator':'scripts/inspect_population_geometry_v45.py','missing':'Empty = unavailable/not applicable; no imputation.','filter':'All authenticated logs for inventory and samples; only archive-matched converged cases for normalized windows/stages; W4 exact controls separate; parent stage bounds directly from v44.','columns':{k:{'meaning':meaning(k),'units':'accepted updates' if k.startswith('step_') and 'share' not in k or k in ('k','last_step') else 'numerical time' if k.startswith('T_') and 'share' not in k else 'model energy' if k in ('E','energy_drop_window') else 'model-dependent' if k in ('F','lam','Q','dt') or k.startswith(('force_','lambda_')) else 'dimensionless or identifier'} for k in header}}
(out/'csv_dictionary.json').write_text(json.dumps(D,indent=2)+'\n')
with (out/'output_sha256.txt').open('w') as f:
 for p in sorted(out.iterdir()):
  if p.is_file() and p.name!='output_sha256.txt':f.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n')
