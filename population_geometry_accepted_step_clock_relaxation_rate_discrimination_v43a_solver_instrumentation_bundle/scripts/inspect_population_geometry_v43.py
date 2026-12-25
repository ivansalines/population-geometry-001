#!/usr/bin/env python3
"""Authenticated v42 cohort selection and conditional accepted-step clock audit."""
import argparse, hashlib, json, math, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from inspect_population_geometry_v42 import Source, V1_SHA
PARENT='e2d0ad7d1e8073cdad555f4454487e43aa18112d2e265b5cbc606aca42bd5616'
KEY=['Winding','Numberline_Q']

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def select(m):
 # Prespecified stratification, selection independent of any newly measured clock.
 m=m[m.run_length>=100].copy(); rows=[]
 for w,g in m.groupby('Winding'):
  for label,mask in [('inversion',(g.step_ratio>1)&(g.product_ratio<1)),('concordant',(g.step_ratio>1)&(g.product_ratio>1)),('opposite_order',(g.step_ratio<1)&(g.product_ratio<1))]:
   x=g[mask].copy()
   if x.empty:continue
   # one representative nearest median log-product ratio, ties by distance and Q
   x['score']=(np.log(x.product_ratio)-np.log(x.product_ratio).median()).abs()
   v=x.sort_values(['score','distance','Q_low_side']).iloc[0].to_dict();v['stratum']=label;v['available_in_stratum']=len(x);rows.append(v)
 # Historical example, separately labeled, only if not already selected.
 x=m[(m.Winding==4)&(m.Q_low_side==216)&(m.Q_high_side==1269)]
 if len(x)==1 and not any(r['Winding']==4 and r['Q_low_side']==216 for r in rows):
  v=x.iloc[0].to_dict();v.update(stratum='historical_example',available_in_stratum=1,score=np.nan);rows.append(v)
 p=pd.DataFrame(rows).drop(columns='score');p.insert(0,'pair_id',['P%03d'%i for i in range(1,len(p)+1)]);return p

def inspect_ledger(frame,meta):
 # Initial state at attempt=0, accepted=0, dt_used=0. One row per subsequent attempt.
 cols=['attempt_index','accepted','dt_used','force_norm','energy']
 if not set(cols)<=set(frame):raise ValueError('missing ledger fields')
 if len(frame)<2:raise ValueError('no attempt records')
 a=frame[cols].to_numpy(float); idx,acc,dt,f,e=a.T
 if not np.isfinite(a).all() or not np.array_equal(idx,np.arange(len(a))) or not np.isin(acc,[0,1]).all() or acc[0]!=0 or dt[0]!=0 or np.any(dt[1:]<=0) or np.any(f<0):raise ValueError('invalid ledger sequence or values')
 if meta['attempt_count']!=len(a)-1 or meta['accepted_count']!=int(acc.sum()):raise ValueError('ledger not complete under declared counts')
 # Rejected trial values must not be written as accepted-state diagnostics.
 reject=(acc==0);reject[0]=False
 if np.any(f[1:][reject[1:]]!=f[:-1][reject[1:]]) or np.any(e[1:][reject[1:]]!=e[:-1][reject[1:]]):raise ValueError('rejected attempt changed retained diagnostics')
 use=np.r_[True,acc[1:]==1]; ds=dt[use]; F=f[use]; E=e[use]; T=np.cumsum(ds); total=math.fsum(ds)
 if len(T)<2 or not np.isfinite(T).all() or np.any(np.diff(T)<=0):raise ValueError('invalid accumulated clock')
 conv=meta['terminal_type']=='Converged'
 if meta['terminal_type'] not in ('Converged','Stiffness','Other'):raise ValueError('unknown terminal class')
 if meta['step_semantics'] not in ('attempt_count','accepted_count','other'):raise ValueError('unknown step semantics')
 if meta['step_semantics']!='other' and meta['terminal_step']!=meta[meta['step_semantics']]:raise ValueError('terminal Step inconsistent with declared counter semantics')
 if not np.isclose(F[-1],meta['terminal_force'],rtol=1e-12,atol=0) or not np.isclose(E[-1],meta['terminal_energy'],rtol=1e-12,atol=0):raise ValueError('terminal diagnostics mismatch')
 result={'attempts':len(a)-1,'accepted_steps':int(acc.sum()),'rejected_steps':int(len(a)-1-acc.sum()),'T_termination':total,'T_equilibrium':total if conv else np.nan,'mean_dt':total/acc.sum(),'min_dt':float(ds[1:].min()),'max_dt':float(ds[1:].max()),'force_initial':F[0],'force_final':F[-1],'energy_initial':E[0],'energy_final':E[-1],'force_increase_count':int(np.sum(np.diff(F)>0)),'energy_increase_count':int(np.sum(np.diff(E)>0))}
 levels=[]
 for label,thr in [('relative_0.1',F[0]*.1),('relative_0.01',F[0]*.01),('relative_0.001',F[0]*.001),('force_gate',meta['force_gate'])]:
  good=F<=thr; hit=np.flatnonzero(good);bad=np.flatnonzero(~good); sustained=int(bad[-1]+1) if len(bad) else 0
  first=float(T[hit[0]]) if len(hit) else np.nan; sustain=float(T[sustained]) if sustained<len(T) else np.nan
  levels.append(dict(level=label,threshold=thr,first_sampled_T=first,sustained_to_stop_T=sustain,first_sampled_lower_T=float(T[max(0,hit[0]-1)]) if len(hit) else np.nan,force_gate_not_full_admissibility=True))
  if label=='force_gate':result['force_gate_first_T']=first;result['force_gate_sustained_T']=sustain;result['post_force_gate_duration']=total-sustain if np.isfinite(sustain) else np.nan
 # Secant log slope across fixed clock fractions, uniform-clock interpolation, not per-iteration weighted.
 rates=[]
 for lo,hi in [(0,.25),(.25,.5),(.5,.75),(.75,1.),(.5,1.)]:
  ta,tb=lo*total,hi*total; left=max(0,np.searchsorted(T,ta,side='right')-1);right=min(len(T)-1,np.searchsorted(T,tb,side='left')); positive=np.all(F[left:right+1]>0); gamma=np.nan;fit=np.nan;r2=np.nan
  if positive and tb>ta:
   x=np.linspace(ta,tb,101); y=np.interp(x,T[left:right+1],np.log(F[left:right+1])); gamma=float(-(y[-1]-y[0])/(tb-ta)); slope,intercept=np.polyfit(x,y,1); fit=float(-slope); den=np.sum((y-y.mean())**2);r2=float(1-np.sum((y-slope*x-intercept)**2)/den) if den>0 else np.nan
  rates.append(dict(fraction_start=lo,fraction_end=hi,T_start=ta,T_end=tb,gamma_secant=gamma,gamma_fit=fit,fit_r2=r2,positive_force_interval=bool(positive)))
 return result,levels,rates

def selftest():
 def sample(n,dt,gamma):
  T=np.arange(n+1)*dt; a=pd.DataFrame(dict(attempt_index=np.arange(n+1),accepted=np.r_[0,np.ones(n)],dt_used=np.r_[0,np.full(n,dt)],force_norm=np.exp(-gamma*T),energy=np.exp(-gamma*T)))
  meta=dict(attempt_count=n,accepted_count=n,terminal_type='Converged',step_semantics='attempt_count',terminal_step=n,terminal_force=a.force_norm.iloc[-1],terminal_energy=a.energy.iloc[-1],force_gate=.2)
  return a,meta
 a,ma=sample(100,.01,2);b,mb=sample(50,.04,.5);x,l,r=inspect_ledger(a,ma);y,_,s=inspect_ledger(b,mb);assert x['T_equilibrium']<y['T_equilibrium'] and x['attempts']>y['attempts'];assert abs(r[0]['gamma_fit']-2)<1e-12 and abs(s[0]['gamma_fit']-.5)<1e-12
 # Rejected trial must not advance the clock.
 a,ma=sample(3,.1,1); rejected=a.iloc[[1]].copy();rejected['accepted']=0;rejected['dt_used']=99.;a=pd.concat([a.iloc[:2],rejected,a.iloc[2:]],ignore_index=True);a.attempt_index=np.arange(len(a));ma.update(attempt_count=4,terminal_step=4);x,_,_=inspect_ledger(a,ma);assert abs(x['T_termination']-.3)<1e-14
 for bad in [a.iloc[:-1],a.assign(attempt_index=0),a.assign(force_norm=[1,.9,.8,.7,.6])]:
  try:inspect_ledger(bad,ma)
  except ValueError:pass
  else:raise AssertionError('bad ledger accepted')
 ma['terminal_type']='Stiffness';x,_,_=inspect_ledger(a,ma);assert np.isnan(x['T_equilibrium'])
 print('V43 SELF TEST PASS: clock inversion, exact exponential rates, rejected steps, malformed ledger, stiffness separation')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent-v42',default='population_geometry_v42');p.add_argument('--out-dir',default='population_geometry_v43');p.add_argument('--ledger-dir');p.add_argument('--solver-source');p.add_argument('--self-test',action='store_true');args=p.parse_args();selftest()
 if args.self_test:return
 out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise ValueError('output directory must be empty')
 s=Source(args.parent_v42);manifest=s.read('output_sha256.txt');assert hashlib.sha256(manifest).hexdigest()==PARENT,'v42 manifest mismatch'
 verified=0
 for line in manifest.decode().splitlines():
  h,n=line.split(maxsplit=1);assert s.digest(n.strip().removeprefix('./'))==h,n;verified+=1
 report=json.loads(s.read('run_report.json'));assert report['source_points_sha256']==V1_SHA
 m=pd.read_csv(s.open('mirrored_flanks.csv')); pop=pd.read_csv(s.open('population_clock.csv.gz'),compression='gzip'); pairs=select(m);pairs.to_csv(out/'selected_pairs.csv',index=False)
 keys=set((int(v.Winding),int(q)) for v in pairs.itertuples() for q in (v.Q_low_side,v.Q_high_side));cases=pop[pop.apply(lambda v:(v.Winding,v.Numberline_Q) in keys,axis=1)][KEY+['Type','Step','dt','||F||','E','Q','geom_gaussian_curvature']].copy();assert len(cases)==len(keys);cases.to_csv(out/'selected_cases.csv',index=False)
 rows=[];levels=[];rates=[];rejected=[]
 if args.ledger_dir:
  if not args.solver_source:p.error('--ledger-dir requires --solver-source')
  source_hash=sha(args.solver_source)
  for v in cases.to_dict('records'):
   w,q=int(v['Winding']),int(v['Numberline_Q']);stem=f'W{w}_Q{q}'; root=Path(args.ledger_dir); mp=root/(stem+'.json');lp=root/(stem+'.csv.gz'); ident={'Winding':w,'Numberline_Q':q}
   if not mp.exists() or not lp.exists():rejected.append(dict(**ident,reason='missing_ledger_or_metadata'));continue
   try:
    meta=json.loads(mp.read_text());assert meta['Winding']==w and meta['Numberline_Q']==q;assert meta['solver_sha256']==source_hash and meta['ledger_sha256']==sha(lp);assert all(len(meta[k])==64 and all(c in '0123456789abcdef' for c in meta[k]) for k in ('protocol_sha256','initial_state_sha256'));assert meta['force_gate']>0;assert meta['dt_semantics']=='accepted_update_size'; assert meta['complete'] is True
    result,lev,rate=inspect_ledger(pd.read_csv(lp),meta)
    # Match the historical printed values conservatively; not proof of identical trajectory.
    match=meta['terminal_type']==v['Type'] and meta['terminal_step']==v['Step'] and all(np.isclose(meta[k],v[c],rtol=5e-6,atol=5e-12) for k,c in [('terminal_dt_reported','dt'),('terminal_force','||F||'),('terminal_energy','E')]); row=dict(**ident,**result,archive_terminal_match=bool(match),protocol_sha256=meta['protocol_sha256'],initial_state_sha256=meta['initial_state_sha256'],terminal_type=meta['terminal_type'],ledger_sha256=meta['ledger_sha256']);rows.append(row);levels.extend(dict(**ident,**x) for x in lev);rates.extend(dict(**ident,**x) for x in rate)
   except (ValueError,KeyError,AssertionError,TypeError) as e:rejected.append(dict(**ident,reason=str(e) or 'metadata/provenance validation failed'))
 lookup={(v['Winding'],v['Numberline_Q']):v for v in rows}; results=[]
 for p0 in pairs.itertuples():
  a=lookup.get((p0.Winding,p0.Q_low_side));b=lookup.get((p0.Winding,p0.Q_high_side));r={'pair_id':p0.pair_id,'stratum':p0.stratum,'status':'missing_or_invalid_ledger'}
  if a and b:
   r['status']='valid_ledger_but_unmatched_protocol_or_endpoint'
   if a['protocol_sha256']==b['protocol_sha256'] and a['archive_terminal_match'] and b['archive_terminal_match'] and a['terminal_type']==b['terminal_type']=='Converged':
    n=a['accepted_steps']/b['accepted_steps'];d=a['mean_dt']/b['mean_dt'];t=a['T_equilibrium']/b['T_equilibrium'];r.update(status='matched_terminal_same_protocol',accepted_ratio=n,mean_dt_ratio=d,time_ratio=t,identity_residual=abs(t-n*d),more_steps_less_time=bool(n>1 and t<1))
  results.append(r)
 for name,data,columns in [('ledger_clock',rows,KEY+['T_termination']),('force_crossings',levels,KEY+['level']),('relaxation_rates',rates,KEY+['gamma_fit']),('ledger_rejections',rejected,KEY+['reason']),('pair_clock_comparison',results,['pair_id','status'])]:pd.DataFrame(data if data else [],columns=None if data else columns).to_csv(out/(name+'.csv'),index=False)
 result=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='ledger_analysis' if args.ledger_dir else 'selection_only',parent_v42_manifest_sha256=PARENT,parent_verified_files=verified,selected_pairs=len(pairs),selected_cases=len(cases),selected_strata=pairs.stratum.value_counts().to_dict(),valid_ledgers=len(rows),comparable_pairs=sum(v['status']=='matched_terminal_same_protocol' for v in results),measured_inversions=sum(v.get('more_steps_less_time',False) for v in results),clock_status='NO_ACCEPTED_STEP_HISTORY' if not rows else 'CONDITIONAL_ON_INSTRUMENTATION',limitations=['Source of original solver not authenticated by this bundle; instrumentation integration requires review.','Ledger completeness and same-protocol metadata are declared by operator, not proof of historical identity.','Terminal agreement is a diagnostic only; printed rounding may reject otherwise valid replays.','Force-only gate is not full convergence; stiffness is time to termination only.','Clock is numerical flow time, not physical soliton time. No causal inference.'])
 for name in ('run_report.json','scientific_summary.json'):(out/name).write_text(json.dumps(result,indent=2)+'\n')
 (out/'SCIENTIFIC_REPORT.md').write_text('# Population Geometry v43\n\n'+json.dumps(result,indent=2)+'\n\nSynthetic self-tests are not population measurements.\n');shutil_dict=Path(__file__).resolve().parents[1]/'csv_dictionary.json';(out/'csv_dictionary.json').write_bytes(shutil_dict.read_bytes());(out/'output_sha256.txt').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in sorted(out.iterdir()) if f.name!='output_sha256.txt'));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
