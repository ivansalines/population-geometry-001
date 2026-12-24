#!/usr/bin/env python3
"""Nested-shell compensation on authenticated discrete population fields."""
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
            hits=[n for n in z.namelist() if n==anchor or n.endswith('/'+anchor)]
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


def selftest():
    q=np.arange(-10.,11.); inner=q; shell=2*q-3; total=inner+shell; f=np.zeros(len(q)); r=roots(q,total,f)
    assert len(r)==1 and abs(r[0][2]-1)<1e-12
    assert abs(-interp(q,shell,0)/3-1)<1e-12
    assert bracket(q,total,f,1.,np.zeros(len(q)))==(0.,2.)
    assert np.isclose(tolerance(q,total,f,np.ones(len(q))*6,1.,2.),1.)
    assert np.isnan(tolerance(q,total,f,np.ones(len(q)),1.,.1))
    assert not roots(np.array([1,3]),np.array([-1.,1.]),np.zeros(2))
    print('SELF TEST PASS: nested balance, root shift, strict envelopes, gap exclusion')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent-v3',default='population_geometry_v3'); p.add_argument('--parent-v5',default='population_geometry_v5'); p.add_argument('--out-dir',default='population_geometry_v6'); p.add_argument('--no-plots',action='store_true'); p.add_argument('--self-test',action='store_true'); args=p.parse_args(); selftest()
    if args.self_test:return
    a,ha,ma=authenticated(args.parent_v3,'third_order_fields.csv.gz',['third_order_fields.csv.gz','run_report.json']); b,hb,mb=authenticated(args.parent_v5,'root_contributions.csv',['root_modes.csv','run_report.json','root_contributions.csv'])
    r3=json.loads(a['run_report.json']); r5=json.loads(b['run_report.json'])
    if r5['v3_manifest_sha256']!=ma: raise ValueError('v3/v5 genealogy mismatch')
    fields=csv(a['third_order_fields.csv.gz'],True); old=csv(b['root_modes.csv']); terms=csv(b['root_contributions.csv'])
    if len(fields)!=r3['field_rows'] or len(old)!=r5['root_rows'] or fields.duplicated(['W_lo','W_hi','q_stride','Q']).any(): raise ValueError('Parent count or key mismatch')
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty')
    keys=['W_lo','W_hi','q_stride','method']; og={k:g for k,g in old.groupby(keys)}; tg={k:g for k,g in terms.groupby(keys)}
    nested=[]; shells=[]; envelopes=[]; tolerances=[]; replay=[]; refs=[]; profiles=[]; budgets=[0,.001,.01,.05,.1,.2,.5]; radii=[.1,.5,1,2,5,10]
    for h in sorted(fields.q_stride.unique()):
      unit=fields[(fields.w_stride==1)&(fields.q_stride==h)]
      for method,col,mult in [('three_point','J',1),('five_point','J_five_point',4)]:
        grid=unit.pivot(index='Q',columns='W_lo',values=col).sort_index(); floor=unit.pivot(index='Q',columns='W_lo',values='arithmetic_floor').reindex_like(grid)*mult
        for width in range(2,9):
          for lo in range(int(grid.columns.min()),int(grid.columns.max())-width+2):
            hi=lo+width; key=(lo,hi,h,method)
            if key not in og:continue
            cols=list(range(lo,hi)); X=grid[cols].to_numpy(); F=floor[cols].to_numpy(); valid=np.isfinite(X).all(1)&np.isfinite(F).all(1); q=grid.index.to_numpy()[valid]; X=X[valid]; F=F[valid]
            y=X.sum(1); f=F.sum(1); found=roots(q,y,f); parent=og[key].sort_values('root_id'); base=dict(W_lo=lo,W_hi=hi,width=width,center=(lo+hi)/2,q_stride=int(h),method=method)
            if len(found)!=len(parent):raise ValueError('v5 root count mismatch '+str(key))
            for rid,((i,j,qr,sg),rr) in enumerate(zip(found,parent.itertuples(index=False))):
              t=(qr-q[i])/(q[j]-q[i]); v=(1-t)*X[i]+t*X[j]; orig=tg[key]; orig=orig[orig.root_id==rr.root_id].sort_values('unit_W_lo').J.to_numpy()
              if len(orig)!=width or (q[i],q[j],sg)!=(rr.Q_left,rr.Q_right,rr.direction) or abs(qr-rr.Q_root)>1e-9:raise ValueError('v5 root replay mismatch')
              replay.append(dict(base,root_id=rid,Q_root=qr,root_abs_error=abs(qr-rr.Q_root),term_max_error=float(np.max(abs(v-orig)))))
              # All shells measured at the outer root, including the central singleton for odd widths.
              pairs=[([width//2],0.)] if width%2 else []
              pairs += [([k,width-1-k],(width-1)/2-k) for k in range(width//2-1,-1,-1)]
              if width%2: pairs=[([width//2],0.)]+[([width//2-r,width//2+r],float(r)) for r in range(1,width//2+1)]
              root_segment=next(z for z in np.split(np.arange(len(q)),np.flatnonzero(np.diff(q)!=1)+1) if z[0]<=i and z[-1]>=j)
              for idx,dist in pairs:
                val=float(v[idx].sum()); act=float(abs(v[idx]).sum()); sf=float(((1-t)*F[i,idx]+t*F[j,idx]).sum())
                si=root_segment; sr=roots(q[si],X[si][:,idx].sum(1),F[si][:,idx].sum(1)); nearest=min(sr,key=lambda z:abs(z[2]-qr)) if sr else None
                shells.append(dict(base,root_id=rid,Q_root=qr,radius=dist,J_shell=val,activity=act,screen=sf,resolved=abs(val)>sf,relative_imbalance=val/act if act else np.nan,shell_root_count=len(sr),nearest_shell_root=nearest[2] if nearest else np.nan,shell_root_offset=nearest[2]-qr if nearest else np.nan,shell_root_direction=nearest[3] if nearest else np.nan))
              # Post-selection kappa: all historical anchors, no coordinate privilege.
              for label,C in [('11_over_12',11/12),('4pi_minus_1',1-1/(4*np.pi))]:
                for anchor,n in [('lower',lo),('center',(lo+hi)/2),('upper',hi)]:
                  refs.append(dict(base,root_id=rid,Q_root=qr,formula=label,anchor=anchor,n=n,kappa=10*C*n/qr,reference=1/6,implied_anchor=qr/(60*C)))
              if width<4:continue
              innerkey=(lo+1,hi-1,h,method)
              row=dict(base,root_id=rid,Q_outer=qr)
              if innerkey not in og or len(og[innerkey])!=1:
                nested.append(dict(row,status='INNER_ROOT_MISSING_OR_AMBIGUOUS'));continue
              qi=float(og[innerkey].iloc[0].Q_root); row['Q_inner']=qi
              # Require both roots in a single contiguous segment of outer support.
              segs=np.split(np.arange(len(q)),np.flatnonzero(np.diff(q)!=1)+1)
              ix=next((ix for ix in segs if len(ix)>1 and q[ix[0]]<=min(qi,qr) and q[ix[-1]]>=max(qi,qr)),None)
              if ix is None:
                nested.append(dict(row,status='COMMON_SUPPORT_LIMITED'));continue
              qs=q[ix]; xx=X[ix]; ff=F[ix]; yy=xx.sum(1); fs=ff.sum(1); inner=xx[:,1:-1].sum(1); shell=xx[:,0]+xx[:,-1]; act=np.abs(xx).sum(1)
              vin=interp(qs,xx,qi); fin=interp(qs,ff,qi); inner_res=vin[1:-1].sum(); shell_res=vin[0]+vin[-1]; total=vin.sum()
              # Local slope uses only the segment at the known inner root, not the outer root.
              k=int(np.clip(np.searchsorted(qs,qi,side='right')-1,0,len(qs)-2)); sl=(yy[k+1]-yy[k])/(qs[k+1]-qs[k]); shift=qr-qi
              pred=-total/sl if sl!=0 else np.nan; pred_shell=-shell_res/sl if sl!=0 else np.nan
              shell_act=abs(vin[0])+abs(vin[-1]); inner_act=np.abs(vin[1:-1]).sum(); floor_shell=fin[0]+fin[-1]
              nested.append(dict(row,status='COMMON_SUPPORT',Q_min=int(qs[0]),Q_max=int(qs[-1]),shift=shift,inner_residual=inner_res,shell_residual=shell_res,shell_screen=floor_shell,shell_resolved=abs(shell_res)>floor_shell,shell_activity=shell_act,inner_activity=inner_act,shell_relative_imbalance=shell_res/shell_act if shell_act else np.nan,total_at_inner=total,local_outer_slope=sl,same_interpolation_segment=bool(qs[k]<=qr<=qs[k+1]),predicted_shift=pred,predicted_shell_only_shift=pred_shell,prediction_abs_error=abs(pred-shift),shell_only_abs_error=abs(pred_shell-shift)))
              # Shell vs unit reweighting: positive multiplicative weights, independent within the declared groups.
              scenarios={'all_units':act,'outer_units_only':abs(xx[:,0])+abs(xx[:,-1]),'outer_pair_coherent':abs(shell),'inner_outer_coherent':abs(inner)+abs(shell)}
              for scenario,activity in scenarios.items():
                # Conservative screen for reweighting: inflate all unit screens by (1+delta), even for unchanged terms.
                for delta in budgets:
                  l,u=bracket(qs,yy,fs*(1+delta),qr,delta*activity)
                  envelopes.append(dict(row,scenario=scenario,budget=delta,Q_negative=l,Q_positive=u,width_Q=u-l,status='OPPOSITE_SIGNS_PERSIST' if np.isfinite(l+u) else 'SUPPORT_OR_MARGIN_LIMITED',max_displacement=max(qr-l,u-qr) if np.isfinite(l+u) else np.nan))
                for radius in radii:
                  tol=tolerance(qs,yy,fs,activity+fs,qr,radius)
                  tolerances.append(dict(row,scenario=scenario,radius_Q=radius,budget_supremum=tol,status='SAMPLED_MARGIN' if np.isfinite(tol) else 'NO_RESOLVED_BRACKET_WITHIN_RADIUS'))
              if h==1 and method=='three_point':
                for qv,iv,sv,yv,av,fv in zip(qs,inner,shell,yy,act,fs):
                  profiles.append(dict(row,Q=int(qv),inner_sum=iv,shell_sum=sv,total=yv,activity=av,screen=fv))
    tables={'v5_replay':replay,'nested_shifts':nested,'shells_at_roots':shells,'weight_envelopes':envelopes,'radius_tolerances':tolerances,'kappa_postselection':refs,'nested_profiles':profiles}
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(out/(name+'.csv'+('.gz' if name=='nested_profiles' else '')),index=False)
    d=pd.DataFrame(nested); good=d[d.status=='COMMON_SUPPORT']; e=pd.DataFrame(envelopes); rt=pd.DataFrame(replay)
    if len(rt)!=len(old):raise ValueError('Incomplete v5 replay')
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v3_manifest_sha256=ma,v5_manifest_sha256=mb,v3_hashes_verified=len(ha),v5_hashes_verified=len(hb),v5_replay_rows=len(rt),max_root_replay_error=float(rt.root_abs_error.max()),max_term_replay_error=float(rt.term_max_error.max()),nested_status=d.status.value_counts().to_dict(),shell_rows=len(shells),envelope_status=e.status.value_counts().to_dict(),median_shift_prediction_error=float(good.prediction_abs_error.median()),max_shift_prediction_error=float(good.prediction_abs_error.max()),python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Discrete parameter-space geometry, not physical stability or time transport','Arithmetic screens are not solver error bounds','Linear interpolation is descriptive; opposite signs do not certify uniqueness or a continuous physical zero','Local shift prediction uses the outer sum near the inner root; not an independent simulation','Perturbations are declared reweighting models, not dynamically admissible perturbations','Radius budgets are strict sampled sign-margin suprema capped at one, not physical tolerances','Only nested widths 4–8 with inner width >=2 are compared; odd widths have a central singleton','Kappa references are post-selection only'])
    if not args.no_plots:
      import plotly.express as px
      px.scatter(good,x='shift',y='predicted_shift',color='width',hover_data=['center','Q_inner','Q_outer','q_stride','method'],title='Observed versus local predicted nested root shift').write_html(str(out/'nested_shift.html'))
      p0=pd.DataFrame(profiles); p0=p0[(p0.center==12)&(p0.width==8)&(abs(p0.Q-p0.Q_outer)<=30)]
      if len(p0):px.line(p0,x='Q',y=['inner_sum','shell_sum','total'],title='Center 12: inner and outer signed balances').write_html(str(out/'center12_balance.html'))
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2)); print(good[(good.center==12)&(good.q_stride==1)&(good.method=='three_point')][['width','Q_inner','Q_outer','shift','shell_residual','shell_activity','predicted_shift','prediction_abs_error']].to_string(index=False))

if __name__=='__main__':main()
