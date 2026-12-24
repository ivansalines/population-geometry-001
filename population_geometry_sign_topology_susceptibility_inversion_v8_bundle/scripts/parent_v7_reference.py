#!/usr/bin/env python3
"""Shell-coherence and differential-susceptibility audit, discrete population geometry."""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def sha(b): return hashlib.sha256(b).hexdigest()


def authenticated(path, anchor, keep):
    p=Path(path); z=zipfile.ZipFile(p) if p.is_file() else None
    try:
        prefix=''
        if z:
            hits=[n for n in z.namelist() if (n==anchor or n.endswith('/'+anchor)) and '/preflight/' not in n]
            if len(hits)!=1: raise ValueError('Missing/ambiguous parent anchor '+anchor)
            prefix=hits[0][:-len(anchor)]
        def read(n): return z.read(prefix+n) if z else (p/n).read_bytes()
        manifest=read('output_sha256.txt'); entries={}; data={}
        for line in manifest.decode().splitlines():
            if not line.strip(): continue
            digest,name=line.split(None,1); name=name.strip()
            if name in entries or Path(name).name!=name: raise ValueError('Unsafe/duplicate manifest entry')
            entries[name]=digest; b=read(name)
            if sha(b)!=digest: raise ValueError('Hash mismatch '+name)
            if name in keep: data[name]=b
        if set(keep)!=set(data): raise ValueError('Required file absent from manifest')
        return data, entries, sha(manifest)
    finally:
        if z: z.close()


def csv(b,gzip=False): return pd.read_csv(io.BytesIO(b),compression='gzip' if gzip else None,float_precision='round_trip')



def roots(q,y,f):
    out=[]; prev=None
    for k,s in enumerate(np.where(y>f,1,np.where(y<-f,-1,0))):
        if k and q[k]-q[k-1]!=1: prev=None
        if not s: continue
        if prev is not None and np.sign(y[prev])!=s:
            i=prev; t=-y[i]/(y[k]-y[i]); out.append((i,k,float(q[i]+t*(q[k]-q[i])),int(s)))
        prev=k
    return out



def interp(q, x, t):
    """Linear interpolation within a contiguous support segment only."""
    return np.array([np.interp(t,q,v) for v in x.T]) if x.ndim==2 else float(np.interp(t,q,x))


def bracket(q,y,f,center,uncertainty):
    """Nearest robust negative/positive samples bracketing the reference root."""
    left=np.flatnonzero((q<=center)&(y+f+uncertainty<0))
    right=np.flatnonzero((q>=center)&(y-f-uncertainty>0))
    if len(left) and len(right): return float(q[left[-1]]),float(q[right[0]])
    return np.nan,np.nan


def tolerance(q,y,f,activity,center,radius):
    """Largest budget up to one giving strict signs within a prescribed radius.
    Uses sampled endpoints, no extrapolation; reported value is a supremum.
    """
    neg=(q>=center-radius)&(q<=center)&(y+f<0)
    pos=(q<=center+radius)&(q>=center)&(y-f>0)
    if not neg.any() or not pos.any(): return np.nan
    def margin(numer,mask):
        a=activity[mask]; b=numer[mask]
        return np.max(np.divide(b,a,out=np.full_like(b,np.inf),where=a>0))
    return float(min(1.,margin(-y-f,neg),margin(y-f,pos)))



def channels(X):
    """P = left + right, D = right - left. Central singleton has D = 0."""
    w=X.shape[1]; pairs=[]; ds=[]; radii=[]
    if w%2:
        pairs.append(X[:,w//2]); ds.append(np.zeros(len(X))); radii.append(0.)
    for k in range(w//2-1,-1,-1):
        pairs.append(X[:,k]+X[:,w-1-k]); ds.append(X[:,w-1-k]-X[:,k]); radii.append((w-1)/2-k)
    return np.column_stack(pairs),np.column_stack(ds),radii

def frontier(q,S,F,A,B,root,radius,u):
    # Box |common|<=u, |differential|<=v; u+v<=1. A and B are sums of absolute channels.
    # F is an arithmetic screen inflated by 1+u+v, not a physical uncertainty bound.
    neg=(q>=root-radius)&(q<=root)&(-S-F-u*(A+F)>0)
    pos=(q>=root)&(q<=root+radius)&(S-F-u*(A+F)>0)
    if not neg.any() or not pos.any(): return np.nan
    def m(y,mask):
        d=(B+F)[mask]; a=y[mask]; return np.max(np.divide(a,d,out=np.full_like(a,np.inf),where=d>0))
    return float(min(1-u,m(-S-F-u*(A+F),neg),m(S-F-u*(A+F),pos)))

def selftest():
    X=np.array([[-3.,-1.,1.,3.],[-4.,-2.,1.,2.],[1.,2.,3.,4.]])
    P,D,r=channels(X)
    assert np.allclose(P.sum(1),X.sum(1))
    assert np.allclose(np.maximum(abs(P),abs(D)).sum(1),abs(X).sum(1))
    assert np.allclose(P[0],0) and np.allclose(D[0],[2,6])
    q=np.arange(-2.,3.); S=q.copy(); F=np.zeros(5); A=np.zeros(5); B=np.ones(5)*4
    assert np.isclose(frontier(q,S,F,A,B,0.,1.,0.),.25)
    assert np.isclose(frontier(q,S,F,A,B,0.,1.,.5),.25)
    assert np.isnan(frontier(q,S,F,A,B,0.,.1,0.))
    P,D,r=channels(np.array([[1.,2.,3.]])); assert r==[0.,1.] and np.allclose(P,[[2,4]]) and np.allclose(D,[[0,2]])
    # Direct corner enumeration checks exact box envelope for a pair.
    l,r=-3.,1.; u,v=.2,.3
    shifts=[(a-b)*l+(a+b)*r for a in [-u,u] for b in [-v,v]]
    assert np.isclose(max(shifts),u*abs(l+r)+v*abs(r-l))
    print('SELF TEST PASS: shell channels, diamond identity, box corners, sampled frontier, singleton')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent-v3'); p.add_argument('--parent-v6'); p.add_argument('--out-dir',default='population_geometry_v7'); p.add_argument('--no-plots',action='store_true'); p.add_argument('--self-test',action='store_true'); args=p.parse_args(); selftest()
    if args.self_test:return
    if not args.parent_v3 or not args.parent_v6:p.error('Both authenticated parents required')
    a,ha,ma=authenticated(args.parent_v3,'third_order_fields.csv.gz',['third_order_fields.csv.gz','run_report.json'])
    b,hb,mb=authenticated(args.parent_v6,'nested_profiles.csv.gz',['nested_shifts.csv','radius_tolerances.csv','run_report.json'])
    r3=json.loads(a['run_report.json']); r6=json.loads(b['run_report.json']);
    if r6['v3_manifest_sha256']!=ma:raise ValueError('v6/v3 genealogy mismatch')
    fields=csv(a['third_order_fields.csv.gz'],True); old=csv(b['nested_shifts.csv']); prev=csv(b['radius_tolerances.csv'])
    if len(fields)!=r3['field_rows'] or fields.duplicated(['W_lo','W_hi','q_stride','Q']).any():raise ValueError('Parent count or key mismatch')
    old=old[old.status=='COMMON_SUPPORT']; keys=['W_lo','W_hi','q_stride','method','root_id'];
    if len(old)!=r6['nested_status']['COMMON_SUPPORT'] or old.duplicated(keys).any():raise ValueError('Nested keys/count mismatch')
    prev=prev.set_index(keys+['scenario','radius_Q']); rows=[]; shell=[]; fr=[]; replay=[]; kappa=[]; margins=[]
    radii=[.1,.5,1.,2.,5.,10.]; common_budgets=[0.,.01,.05,.1,.2,.3,.5,.75,.9]
    for h in sorted(fields.q_stride.unique()):
      unit=fields[(fields.w_stride==1)&(fields.q_stride==h)]
      for method,col,mult in [('three_point','J',1),('five_point','J_five_point',4)]:
        grid=unit.pivot(index='Q',columns='W_lo',values=col).sort_index(); floor=unit.pivot(index='Q',columns='W_lo',values='arithmetic_floor').reindex_like(grid)*mult
        for rr in old[(old.q_stride==h)&(old.method==method)].itertuples(index=False):
          lo=int(rr.W_lo); hi=int(rr.W_hi); cols=list(range(lo,hi)); X=grid[cols].to_numpy(); F0=floor[cols].to_numpy(); q=grid.index.to_numpy(); mask=(q>=rr.Q_min)&(q<=rr.Q_max)&np.isfinite(X).all(1)&np.isfinite(F0).all(1); X=X[mask]; F0=F0[mask]; q=q[mask]
          if len(q)<2 or q[0]!=rr.Q_min or q[-1]!=rr.Q_max or np.any(np.diff(q)!=1):raise ValueError('Invalid v6 support')
          S=X.sum(1); F=F0.sum(1); P,D,rs=channels(X); A=abs(P).sum(1); B=abs(D).sum(1); U=abs(X).sum(1)
          ident=float(np.max(abs(np.maximum(abs(P),abs(D)).sum(1)-U)))
          found=roots(q,S,F); rt=min(found,key=lambda t:abs(t[2]-rr.Q_outer)) if found else None
          if rt is None or abs(rt[2]-rr.Q_outer)>1e-8:raise ValueError('Outer root replay mismatch')
          qr=rt[2]; k=int(np.clip(np.searchsorted(q,qr,side='right')-1,0,len(q)-2)); sl=float(S[k+1]-S[k]); pv=interp(q,P,qr); dv=interp(q,D,qr); xv=interp(q,X,qr); fv=interp(q,F0,qr)
          # Interpolate primitive terms, then form absolute activities at root.
          a0=float(abs(pv).sum()); b0=float(abs(dv).sum()); u0=float(abs(xv).sum()); fs=float(fv.sum()); base=dict(W_lo=lo,W_hi=hi,width=hi-lo,center=(lo+hi)/2,q_stride=int(h),method=method,root_id=int(rr.root_id),Q_root=qr)
          rows.append(dict(base,common_activity=a0,differential_activity=b0,unit_activity=u0,screen=fs,common_to_unit=a0/u0,differential_to_unit=b0/u0,common_to_screen=a0/fs,differential_to_screen=b0/fs,root_segment_slope=sl,common_shift_per_fraction=a0/abs(sl) if sl else np.nan,differential_shift_per_fraction=b0/abs(sl) if sl else np.nan,diamond_identity_max_error=ident,root_replay_abs_error=abs(qr-rr.Q_outer)))
          for i,r in enumerate(rs):
            if r==0: ix=[(hi-lo)//2]
            else: j=int((hi-lo-1)/2-r); ix=[j,hi-lo-1-j]
            sf=float(fv[ix].sum()); shell.append(dict(base,radius=r,P=pv[i],D=dv[i],screen=sf,P_resolved=abs(pv[i])>sf,D_resolved=abs(dv[i])>sf,common_shift_per_fraction=abs(pv[i])/abs(sl) if sl else np.nan,differential_shift_per_fraction=abs(dv[i])/abs(sl) if sl else np.nan))
          # Reproduce v6 radius margins using same sampled profiles and inflation rule.
          inner=X[:,1:-1].sum(1); outer=X[:,0]+X[:,-1]; scenarios={'all_units':U,'outer_units_only':abs(X[:,0])+abs(X[:,-1]),'outer_pair_coherent':abs(outer),'inner_outer_coherent':abs(inner)+abs(outer)}
          key=(lo,hi,h,method,rr.root_id)
          for radius in radii:
            for name,act in scenarios.items():
              value=tolerance(q,S,F,act+F,qr,radius); ref=float(prev.loc[key+(name,radius),'budget_supremum']); err=abs(value-ref) if np.isfinite(value) and np.isfinite(ref) else (0. if np.isnan(value) and np.isnan(ref) else np.inf)
              replay.append(dict(base,radius_Q=radius,scenario=name,value=value,parent_value=ref,abs_error=err))
            for name,act in [('independent_units',U),('all_shells_common',A),('all_shells_differential',B),('outer_shell_common',abs(outer)),('outer_shell_differential',abs(X[:,-1]-X[:,0]))]:
              val=tolerance(q,S,F,act+F,qr,radius); margins.append(dict(base,radius_Q=radius,scenario=name,budget_supremum=val))
            for u in common_budgets:
              v=frontier(q,S,F,A,B,qr,radius,u); fr.append(dict(base,radius_Q=radius,common_budget=u,differential_budget_supremum=v,status='SAMPLED_MARGIN' if np.isfinite(v) else 'NO_STRICT_BRACKET'))
          for label,C in [('11_over_12',11/12),('4pi_minus_1',1-1/(4*np.pi))]:
            for anchor,n in [('lower',lo),('center',(lo+hi)/2),('upper',hi)]:kappa.append(dict(base,formula=label,anchor=anchor,n=n,kappa=10*C*n/qr,reference=1/6,implied_anchor=qr/(60*C)))
    frames={n:pd.DataFrame(v) for n,v in [('root_channels',rows),('shell_channels',shell),('coherence_frontier',fr),('v6_radius_replay',replay),('channel_tolerances',margins),('kappa_postselection',kappa)]}
    d=frames['root_channels']; m=frames['channel_tolerances']; rp=frames['v6_radius_replay']; f=frames['coherence_frontier'];
    if len(d)!=len(old) or rp.abs_error.max()>1e-8:raise ValueError('Incomplete or failed v6 replay')
    summary=m.groupby(['radius_Q','scenario']).budget_supremum.agg(['count','median','min','max']).reset_index(); frames['tolerance_summary']=summary
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    for name,df in frames.items():df.to_csv(out/(name+'.csv'),index=False)
    if not args.no_plots:
      import plotly.express as px
      px.scatter(d,x='common_to_unit',y='differential_to_unit',color='width',hover_data=['center','Q_root','q_stride','method'],title='Root activity: common versus differential shell channels').write_html(str(out/'root_channel_activity.html'))
      fc=f[(f.center==12)&(f.width==8)&(f.q_stride==1)&(f.method=='three_point')&f.radius_Q.isin([1.,2.,5.,10.])].copy(); fc['radius_Q']=fc.radius_Q.astype(str)
      px.line(fc,x='common_budget',y='differential_budget_supremum',color='radius_Q',markers=True,title='Center 12, W8–W16: sampled coherence frontier (u+v <= 1)').write_html(str(out/'center12_coherence_frontier.html'))
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v3_manifest_sha256=ma,v6_manifest_sha256=mb,v3_hashes_verified=len(ha),v6_hashes_verified=len(hb),root_rows=len(d),shell_rows=len(shell),radius_replay_rows=len(rp),radius_replay_max_abs_error=float(rp.abs_error.max()),max_root_replay_error=float(d.root_replay_abs_error.max()),max_diamond_identity_error=float(d.diamond_identity_max_error.max()),frontier_status=f.status.value_counts().to_dict(),python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Same parent solver data; no physical error estimate or dynamic admissibility','Common/differential channels are parameter-space perturbations, not time modes','Box envelope exact for nominal terms, arithmetic screen conservative and not solver bound','Budgets capped at one; strict sampled sign margins are suprema, not attained endpoints','Finite sampled brackets do not certify continuous uniqueness; local shift coefficients are segment linearizations','Kappa postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n'); (out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2)); print(summary.to_string(index=False)); print(d[(d.center==12)&(d.width==8)&(d.q_stride==1)&(d.method=='three_point')].to_string(index=False))

if __name__=='__main__':main()
