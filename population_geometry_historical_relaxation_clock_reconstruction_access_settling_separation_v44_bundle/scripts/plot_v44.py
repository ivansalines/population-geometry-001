#!/usr/bin/env python3
"""Data-derived figures; never runs the solver."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from inspect_population_geometry_v44 import sha
p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args();d=a.out_dir
c=pd.read_csv(d/'calibration_blocks.csv');fig,ax=plt.subplots(figsize=(8,5))
for q,g in c.groupby('Numberline_Q'):
    ax.scatter(g.T_exact,g.T_trapezoid,s=12,alpha=.5,label=f'W4 Q={q}')
mx=max(c.T_exact.max(),c.T_trapezoid.max());ax.plot([0,mx],[0,mx],'k--',lw=1,label='identity');ax.set(xlabel='Exact accepted-flow interval',ylabel='Historical trapezoid estimate',title='Local sampling error despite close total-clock calibration');ax.legend();fig.tight_layout();fig.savefig(d/'calibration_intervals.png',dpi=150);plt.close(fig)
e=pd.read_csv(d/'energy_crossings.csv');fig,ax=plt.subplots(figsize=(8,5))
for q,g in e[e.Winding==4].groupby('Numberline_Q'):
    x=np.arange(len(g));ax.plot(x,g.T_access_exact,'o-',label=f'Q={q} exact');ax.plot(x,g.T_access_est,'x--',label=f'Q={q} holdout estimate')
ax.set_xticks(np.arange(5),['50','90','99','99.9','99.99']);ax.set(xlabel='Fraction of own energy drop (%)',ylabel='Accepted-flow time',title='Access order reversal on the reference pair');ax.legend();fig.tight_layout();fig.savefig(d/'reference_access_crossings.png',dpi=150);plt.close(fig)
t=pd.read_csv(d/'population_feature_targets.csv');fig,axs=plt.subplots(2,1,figsize=(10,7),sharex=False)
for ax,(w,g) in zip(axs,t.groupby('Winding')):
    ax.plot(g.Numberline_Q,g.Step,lw=.8,color='0.5',label='all archived statuses');v=g[g.Type=='Converged'];ax.scatter(v.Numberline_Q,v.Step,s=7,label='Converged');v=g[g.priority==1];ax.scatter(v.Numberline_Q,v.Step,s=18,facecolors='none',edgecolors='k',label='priority logs');ax.set_yscale('log');ax.set(xlabel='Q (population coordinate, not time)',ylabel='Archived Step',title=f'Winding {w}: target window');ax.legend(loc='best',fontsize=8)
fig.tight_layout();fig.savefig(d/'peak_target_windows.png',dpi=150);plt.close(fig)
f=pd.read_csv(d/'feature_profiles.csv');g=f[(f.fraction==.999)&(f.coverage=='MATCHED_CONVERGED')]
if len(g):
    fig,axs=plt.subplots(2,1,figsize=(10,7))
    for ax,w in zip(axs,(1,2)):
        h=g[g.Winding==w].sort_values('Numberline_Q');ax.scatter(h.Numberline_Q,h.T_access_est,s=12,label='Access estimate');ax.scatter(h.Numberline_Q,h.T_settling_est,s=12,label='Settling estimate');ax.set(xlabel='Q',ylabel='Estimated flow time',title=f'W{w}: 99.9% energy-drop split; unmatched cases omitted');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(d/'feature_access_settling.png',dpi=150);plt.close(fig)
(d/'output_sha256.txt').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in sorted(d.iterdir()) if f.is_file() and f.name!='output_sha256.txt'))
