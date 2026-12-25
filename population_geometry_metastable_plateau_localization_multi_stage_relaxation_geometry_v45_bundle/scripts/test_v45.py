#!/usr/bin/env python3
"""Synthetic tests on known residence geometry; no solver."""
import numpy as np
from inspect_population_geometry_v45 import windows,landmarks
# Dense artificial monotone progress: 10,000 updates across a narrow mid-path interval.
p=np.r_[np.linspace(0,.70,701),np.linspace(.70,.72,10001)[1:],np.linspace(.72,1,281)[1:]]
k=np.arange(len(p));E=3-p;t=k*.001
w,pk,st=windows(k,E,t,t,t,E,E,(0,0),'exact')
for width in (.01,.02,.05):
 for crit in ('step','T'):
  x=next(r for r in pk if r['width']==width and r['criterion']==crit)
  assert x['p_start']<=.72 and x['p_end']>=.70
  assert x['share_total']>.4
assert abs(sum(r['step_est'] for r in st)-k[-1])<1e-8
assert abs(sum(r['T_est'] for r in st)-t[-1])<1e-10
# Downsample, quantize printed energy, then verify every fine crossing lies in sparse index bracket.
i=np.unique(np.r_[0,np.arange(7,len(k),17),len(k)-1]);e=np.round(E[i],7);levels=np.r_[np.linspace(.01,.99,99),.999,.9999,1.]
L=landmarks(k[i],e,t[i],t[i],t[i],e-5.01e-8,e+5.01e-8,levels)
D=landmarks(k,E,t,t,t,E,E,levels,True)
assert np.all(L['k_lo']<=D['k_est']) and np.all(D['k_est']<=L['k_hi'])
# Constant tail energy: endpoint 1 means termination, not first equality.
q=np.array([0.,.5,.9,1,1,1]);kk=np.arange(len(q));e=2-q;L=landmarks(kk,e,kk,kk,kk,e,e,[0.,.5,1.],True);assert L['k_est'][-1]==5
# Fail on energy increase and zero drop.
for e in [np.array([2.,1.,1.5]),np.array([2.,2.,2.])]:
 try:landmarks(np.arange(3),e,np.arange(3),np.arange(3),np.arange(3),e,e,[.5]);raise AssertionError('not rejected')
 except ValueError:pass
print('V45 SELF TEST PASS: localized residence, stage partition, rounding and sparse crossing bounds, terminal plateau convention, invalid energy rejection')
