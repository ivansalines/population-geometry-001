#!/usr/bin/env python3
"""Population clock audit: observed counters, conditional bounds, optional accepted-step ledger. No solver rerun."""
import argparse, hashlib, io, json, math, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
V1_SHA='cf54b1a1880289f570f975b52c67b2456f83eddaf35d2de7f519ae95f698212f'
V41_MANIFEST_SHA='b3d42d9b3103493af067441724fab7ce1871b0fe4dcb8f71c6f0e16ac49af383'
KEY=['Winding','Numberline_Q']
COLS=KEY+['Type','Step','dt','||F||','E','Q','geom_component','geom_branch','geom_status','geom_gaussian_curvature','geom_normal_turn_Q_deg','geom_normal_turn_W_deg']
def sha(b):return hashlib.sha256(b).hexdigest()
class Source:
 def __init__(self,path):
  self.path=Path(path);self.zip=zipfile.ZipFile(path) if self.path.is_file() else None
 def open(self,name):
  if self.zip:
   m=[n for n in self.zip.namelist() if n==name or n.endswith('/'+name)]
   # Archived preflight has duplicate names; prefer actual output root.
   m=[n for n in m if '/preflight/' not in n and not any(part.endswith('_bundle') for part in n.split('/')[:-1])]
   if len(m)!=1:raise ValueError((name,m))
   return self.zip.open(m[0])
  return (self.path/name).open('rb')
 def read(self,name):
  with self.open(name) as f:return f.read()
 def digest(self,name):
  h=hashlib.sha256()
  with self.open(name) as f:
   for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
  return h.hexdigest()
def corr(x,y):
 return float(x.corr(y,method='spearman')) if len(x)>1 and x.nunique()>1 and y.nunique()>1 else np.nan

def runs(d):
 c=d[d.Type.eq('Converged')].sort_values(KEY).copy()
 c['run_id']=(c.Winding.ne(c.Winding.shift())|c.Numberline_Q.diff().ne(1)).cumsum()
 g=c.groupby('run_id');c['Q_low']=g.Numberline_Q.transform('min');c['Q_high']=g.Numberline_Q.transform('max');c['run_length']=g.Step.transform('size');c['distance_low']=c.Numberline_Q-c.Q_low;c['distance_high']=c.Q_high-c.Numberline_Q
 return c

def ledger_times(path,d):
 # Schema contract: one row per attempt, index from 1, dt_used is the actual accepted update size.
 # User must explicitly attest that Step counts these attempts and initial index is 1.
 a=pd.read_csv(path);need=set(KEY+['attempt_index','accepted','dt_used'])
 if not need<=set(a):raise ValueError('Ledger columns missing: '+str(need-set(a)))
 if a[KEY].isna().any().any():raise ValueError('missing ledger keys')
 ref=d.set_index(KEY);rows=[]
 for key,g in a.groupby(KEY,sort=True):
  g=g.sort_values('attempt_index');reason='';N=len(g);acc=g.accepted;dt=g.dt_used
  if key not in ref.index:reason='unknown_case'
  elif not np.array_equal(g.attempt_index.to_numpy(),np.arange(1,N+1)) or N!=ref.loc[key,'Step']:reason='incomplete_or_misaligned_attempts'
  elif not acc.isin([0,1]).all() or not np.isfinite(dt).all() or (dt[acc==1]<=0).any():reason='invalid_ledger_values'
  elif not (acc==1).any():reason='no_accepted_updates'
  ok=not reason;aa=g[acc==1];t=math.fsum(aa.dt_used) if ok else np.nan
  rows.append(dict(zip(KEY,key),attempts=N,accepted_steps=int((acc==1).sum()),valid=ok,reason=reason,T_rel=t,mean_accepted_dt=t/len(aa) if ok else np.nan,terminal_type=ref.loc[key,'Type'] if key in ref.index else 'unknown',terminal_dt=float(ref.loc[key,'dt']) if key in ref.index else np.nan))
 return pd.DataFrame(rows)

def selftest():
 import tempfile
 d=pd.DataFrame({'Winding':[1]*4,'Numberline_Q':[1,2,4,5],'Type':['Converged']*4,'Step':[3]*4,'dt':[.1]*4});c=runs(d);assert list(c.run_length)==[2]*4
 with tempfile.TemporaryDirectory() as t:
  p=Path(t)/'a.csv';pd.DataFrame({'Winding':[1]*3,'Numberline_Q':[1]*3,'attempt_index':[1,2,3],'accepted':[1,0,1],'dt_used':[.2,9.,.1]}).to_csv(p,index=False);a=ledger_times(p,d);assert a.valid.iloc[0] and abs(a.T_rel.iloc[0]-.3)<1e-14
  pd.read_csv(p).iloc[:2].to_csv(p,index=False);assert not ledger_times(p,d).valid.iloc[0]
 print('V42 SELF TEST PASS: disconnected intervals, accepted-only accumulation, incomplete ledger rejection')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent-v1',default='population_geometry_v1');p.add_argument('--parent-v41',default='population_geometry_v41');p.add_argument('--out-dir',default='population_geometry_v42');p.add_argument('--ledger');p.add_argument('--attest-attempt-index',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--skip-v41-cell-join',action='store_true');a=p.parse_args();selftest()
 if a.self_test:return
 if a.ledger and not a.attest_attempt_index:p.error('Ledger requires verified attempt-index contract --attest-attempt-index')
 out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise ValueError('Output directory must be empty')
 s1=Source(a.parent_v1);s41=Source(a.parent_v41);raw=s1.read('points_all.csv.gz');assert sha(raw)==V1_SHA
 manifest=s41.read('output_sha256.txt');assert sha(manifest)==V41_MANIFEST_SHA
 hashes={}
 for line in manifest.decode().splitlines():
  h,n=line.split(maxsplit=1);n=n.strip().removeprefix('./');assert s41.digest(n)==h,n;hashes[n]=h
 rep=json.loads(s41.read('run_report.json'));assert rep['source_points_sha256']==V1_SHA and rep['scope']=='full'
 d=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=COLS).sort_values(KEY).reset_index(drop=True)
 assert len(d)==144000 and not d.duplicated(KEY).any() and d.geom_status.eq('eligible').all() and d.geom_branch.eq(0).all()
 assert np.isfinite(d[['Step','dt','||F||']]).all().all() and (d[['Step','dt','||F||']]>0).all().all()
 d['terminal_product_proxy']=d.Step*d.dt;d['log_step']=np.log10(d.Step);d['log_dt_reported']=np.log10(d.dt)
 c=runs(d);d=d.merge(c[KEY+['run_id','Q_low','Q_high','run_length','distance_low','distance_high']],on=KEY,how='left',validate='one_to_one')
 d.to_csv(out/'population_clock.csv.gz',index=False,compression='gzip')
 def summary(g):return dict(n=len(g),step_min=g.Step.min(),step_median=g.Step.median(),step_max=g.Step.max(),dt_min=g.dt.min(),dt_median=g.dt.median(),dt_max=g.dt.max(),force_median=g['||F||'].median(),product_median=g.terminal_product_proxy.median(),rho_step_dt=corr(g.Step,g.dt),rho_step_abs_gaussian=corr(g.Step,g.geom_gaussian_curvature.abs()),rho_dt_abs_gaussian=corr(g.dt,g.geom_gaussian_curvature.abs()))
 rows=[]
 for typ,g in d.groupby('Type'):
  rows.append(dict(Type=typ,Winding=0,**summary(g)))
  for w,h in g.groupby('Winding'):rows.append(dict(Type=typ,Winding=w,**summary(h)))
 pd.DataFrame(rows).to_csv(out/'clock_summary.csv',index=False)
 rr=c.groupby(['Winding','run_id']).agg(Q_low=('Numberline_Q','min'),Q_high=('Numberline_Q','max'),n=('Step','size'),step_median=('Step','median'),dt_median=('dt','median')).reset_index();rr.to_csv(out/'converged_intervals.csv',index=False)
 # Mirror distances, both sides of each complete contiguous interval; no pooling across gaps.
 pairs=[]
 for (w,r),g in c.groupby(['Winding','run_id']):
  g=g.sort_values('Numberline_Q');n=len(g)
  for k in range(n//2):
   x,y=g.iloc[k],g.iloc[n-1-k];pairs.append(dict(Winding=w,run_id=r,run_length=n,distance=k,Q_low_side=x.Numberline_Q,Q_high_side=y.Numberline_Q,step_low=x.Step,step_high=y.Step,dt_low=x["dt"],dt_high=y["dt"],step_ratio=x.Step/y.Step,dt_ratio=x["dt"]/y["dt"],product_ratio=x.terminal_product_proxy/y.terminal_product_proxy,opposite_step_dt=bool((x.Step-y.Step)*(x["dt"]-y["dt"])<0),opposite_step_product=bool((x.Step-y.Step)*(x.terminal_product_proxy-y.terminal_product_proxy)<0)))
 m=pd.DataFrame(pairs);m.to_csv(out/'mirrored_flanks.csv',index=False);ss=[]
 for nmin in [1,100,500]:
  for lo,hi in [(0,0),(1,4),(5,19),(20,49),(50,99),(100,199),(200,9999)]:
   g=m[(m.run_length>=nmin)&m.distance.between(lo,hi)];ss.append(dict(min_interval=nmin,distance_lo=lo,distance_hi=hi,n=len(g),intervals=g.run_id.nunique(),step_low_median=g.step_low.median(),step_high_median=g.step_high.median(),dt_low_median=g.dt_low.median(),dt_high_median=g.dt_high.median(),median_step_ratio=g.step_ratio.median(),median_dt_ratio=g.dt_ratio.median(),median_product_ratio=g.product_ratio.median(),opposite_step_dt=int(g.opposite_step_dt.sum()),opposite_step_product=int(g.opposite_step_product.sum())))
 pd.DataFrame(ss).to_csv(out/'flank_summary.csv',index=False)
 # Exact same-type nearest-neighbor comparisons; no claim of temporal succession.
 edges=[]
 for dw,dq in [(0,1),(1,0)]:
  b=d[KEY+['Type','Step','dt','terminal_product_proxy']].copy();b.Winding-=dw;b.Numberline_Q-=dq
  z=d[KEY+['Type','Step','dt','terminal_product_proxy']].merge(b,on=KEY,suffixes=('_from','_to'),validate='one_to_one');z=z[z.Type_from==z.Type_to].copy();z['axis']='Q' if dq else 'W';z['delta_log_step']=np.log(z.Step_to/z.Step_from);z['delta_log_dt']=np.log(z.dt_to/z.dt_from);z['delta_log_product']=z.delta_log_step+z.delta_log_dt;edges.append(z)
 e=pd.concat(edges,ignore_index=True);e.to_csv(out/'neighbor_clock_edges.csv.gz',index=False,compression='gzip')
 er=[]
 for (typ,axis),g in e.groupby(['Type_from','axis']):
  nz=g.delta_log_step.ne(0);er.append(dict(Type=typ,axis=axis,n=len(g),nonzero_step=int(nz.sum()),opposite_step_dt=int((g.delta_log_step*g.delta_log_dt<0).sum()),opposite_step_product=int((g.delta_log_step*g.delta_log_product<0).sum()),rho_delta_step_dt=corr(g.delta_log_step,g.delta_log_dt)))
 pd.DataFrame(er).to_csv(out/'neighbor_summary.csv',index=False)
 # Cell anchors only: aggregate repeated perturbations before relating them to nominal solver records.
 if not a.skip_v41_cell_join:
  cols=['mode','alpha','h','r','W','Q','role','halo','valid','coverage','order','parent_status','parent_bracket','corner_max_angle_deg','mean_direction_proxy'];parts=[]
  with s41.open('scale_samples.csv') as f:
   for x in pd.read_csv(f,usecols=cols,chunksize=100000):
    x=x[x.valid.eq(True)&x.halo.isin([0,1])].copy();x['full']=x.coverage.eq(1) 
    # Status code not assumed: keep exact integer in grouping, together with bracket flag.
    g=x.groupby(['mode','alpha','h','r','W','Q','role','halo','parent_status','parent_bracket','full'],dropna=False).agg(n=('order','count'),order_sum=('order','sum'),angle_sum=('corner_max_angle_deg','sum'),angle_n=('corner_max_angle_deg','count'),proxy_hits=('mean_direction_proxy','sum')).reset_index();parts.append(g)
  x=pd.concat(parts).groupby(['mode','alpha','h','r','W','Q','role','halo','parent_status','parent_bracket','full'],dropna=False)[['n','order_sum','angle_sum','angle_n','proxy_hits']].sum().reset_index();x['mean_order']=x.order_sum/x.n;x['mean_corner_max_angle_deg']=x.angle_sum/x.angle_n
  x=x.merge(d[KEY+['Type','Step','dt','terminal_product_proxy','distance_low','distance_high','run_length']],left_on=['W','Q'],right_on=KEY,how='left',validate='many_to_one');x.to_csv(out/'v41_cell_anchor_clock_join.csv',index=False)
  zz=[]
  for k,g in x.groupby(['mode','alpha','h','r','role','halo','parent_status','parent_bracket','full']):
   zz.append(dict(zip(['mode','alpha','h','r','role','halo','parent_status','parent_bracket','full'],k),anchors=len(g),rho_step_order=corr(g.Step,g.mean_order),rho_dt_order=corr(g.dt,g.mean_order),rho_step_angle=corr(g.Step,g.mean_corner_max_angle_deg)))
  pd.DataFrame(zz).to_csv(out/'v41_anchor_summary.csv',index=False)
 # Optional ledger: reconstruct only observed cases, do not impute the rest.
 if a.ledger:
  l=ledger_times(a.ledger,d);l.to_csv(out/'ledger_clock.csv',index=False);valid=int(l.valid.sum());ledger_hash=Source(Path(a.ledger).parent).digest(Path(a.ledger).name)
 else:valid=0;ledger_hash=None
 report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',source_points_sha256=V1_SHA,parent_v41_manifest_sha256=V41_MANIFEST_SHA,parent_v41_verified_files=len(hashes),rows=len(d),types=d.Type.value_counts().to_dict(),converged_intervals=len(rr),intervals_ge_100=int((rr.n>=100).sum()),mirror_pairs=len(m),exact_ledger_rows_under_attested_contract=valid,ledger_sha256=ledger_hash,clock_status='NO_ACCEPTED_STEP_HISTORY' if not a.ledger else 'CONDITIONAL_ON_LEDGER_SEMANTICS',v41_cell_join=not a.skip_v41_cell_join,limitations=['Step and dt semantics need original solver source; dt is reported, not assumed mean. Step*dt is a proxy only. No unconditional bounds on accumulated time from terminal records.','Low/high Q sides are spatial labels, not physical ingress/egress in time.','Stiffness is termination, not equilibrium or necessarily right-censoring.','No force decay rate from a single terminal residual.','v41 cell anchor joins are descriptive, repeated samples aggregated; baseline clock is not perturbed response clock.','No physical relaxation time, causal scar or dynamical admissibility.'])
 (out/'run_report.json').write_text(json.dumps(report,indent=2));(out/'scientific_summary.json').write_text(json.dumps(report,indent=2));(out/'SCIENTIFIC_REPORT.md').write_text('# Population Geometry v42\n\n'+json.dumps(report,indent=2)+'\n\nRead flank_summary.csv for mirrored Q-side comparisons and neighbor_summary.csv for local counter/proxy reversals. No accumulated clock is inferred without a complete ledger.\n');print(json.dumps(report,indent=2));
 dictionary=Path(__file__).resolve().parents[1]/'csv_dictionary.json';(out/'csv_dictionary.json').write_bytes(dictionary.read_bytes())
 with (out/'output_sha256.txt').open('w') as f:
  for path in sorted(out.iterdir()):
   if path.name!='output_sha256.txt':f.write(f'{Source(out).digest(path.name)}  {path.name}\n')
if __name__=='__main__':main()
