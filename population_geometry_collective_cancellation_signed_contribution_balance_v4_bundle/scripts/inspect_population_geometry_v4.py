#!/usr/bin/env python3
"""Signed inter-rib balance on authenticated v3 discrete fields; no dynamics inferred."""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def sha(b): return hashlib.sha256(b).hexdigest()
class Source:
    def __init__(self,path):
        self.p=Path(path); self.z=None; self.prefix=''
        if self.p.is_file():
            self.z=zipfile.ZipFile(str(self.p)); hits=[x for x in self.z.namelist() if x.endswith('/third_order_fields.csv.gz') or x=='third_order_fields.csv.gz']
            if len(hits)!=1: raise ValueError('Missing or ambiguous v3 field file')
            self.prefix=hits[0][:-len('third_order_fields.csv.gz')]
    def read(self,name): return self.z.read(self.prefix+name) if self.z else (self.p/name).read_bytes()
    def close(self):
        if self.z: self.z.close()

def load(path):
    s=Source(path); manifest=s.read('output_sha256.txt'); entries={x.split(None,1)[1].strip():x.split()[0] for x in manifest.decode().splitlines() if x.strip()}; data={}
    for name,digest in entries.items():
        b=s.read(name)
        if sha(b)!=digest: raise ValueError('Parent hash mismatch: '+name)
        if name in ('third_order_fields.csv.gz','roots.csv','five_point_roots.csv','run_report.json'): data[name]=b
    s.close(); r=json.loads(data['run_report.json']); f=pd.read_csv(io.BytesIO(data['third_order_fields.csv.gz']),compression='gzip',float_precision='round_trip'); roots=pd.read_csv(io.BytesIO(data['roots.csv']),float_precision='round_trip'); five=pd.read_csv(io.BytesIO(data['five_point_roots.csv']),float_precision='round_trip')
    if len(f)!=r['field_rows'] or len(roots)!=r['root_count'] or len(five)!=r['five_point_root_count'] or f.duplicated(['W_lo','W_hi','q_stride','Q']).any(): raise ValueError('Parent counts or unique key failed')
    if not ((f.W_hi-f.W_lo)==f.w_stride).all(): raise ValueError('Invalid pair metadata')
    return f,roots,five,r,dict(parent_manifest_sha256=sha(manifest),parent_fields_sha256=entries['third_order_fields.csv.gz'],parent_report_sha256=entries['run_report.json'],parent_hashes_verified=len(entries))

def balance(x):
    p=np.maximum(x,0).sum(axis=-1); m=np.maximum(-x,0).sum(axis=-1); a=p+m; s=p-m
    b=np.divide(s,a,out=np.full_like(a,np.nan,dtype=float),where=a>0)
    return p,m,a,s,b

def classify(x,f):
    pos=(x>f).any(axis=-1); neg=(x<-f).any(axis=-1); quiet=(np.abs(x)<=f).all(axis=-1)
    return np.where(pos&neg,'RESOLVED_OPPOSITE_SIGNS',np.where(quiet,'ALL_WITHIN_ARITHMETIC_SCREEN','ONE_SIGN_OR_UNRESOLVED'))

def interval(q,s,a,f,lo,hi,delta):
    # Contiguous samples around parent bracket only. Independent relative reweighting
    # gives |S_weighted-S| <= delta*A; additive screen budget is (1+delta)*f.
    left=np.where(q==lo)[0]; right=np.where(q==hi)[0]
    if len(left)!=1 or len(right)!=1: return (np.nan,np.nan,'BRACKET_NOT_SUPPORTED')
    l=int(left[0]); r=int(right[0]); start=l; end=r
    if np.any(np.diff(q[l:r+1])!=1): return (np.nan,np.nan,'GAP_IN_BRACKET')
    while start>0 and q[start]-q[start-1]==1: start-=1
    while end+1<len(q) and q[end+1]-q[end]==1: end+=1
    neg=np.where((s+delta*a+(1+delta)*f<0)&(np.arange(len(q))>=start)&(np.arange(len(q))<=l))[0]
    pos=np.where((s-delta*a-(1+delta)*f>0)&(np.arange(len(q))<=end)&(np.arange(len(q))>=r))[0]
    if not len(neg) or not len(pos): return (float(q[neg[-1]]) if len(neg) else np.nan,float(q[pos[0]]) if len(pos) else np.nan,'SUPPORT_LIMITED')
    return float(q[neg[-1]]),float(q[pos[0]]),'OPPOSITE_SIGNS_PERSIST'

def selftest():
    x=np.array([[-2.,2.],[0.,0.],[1.,2.]]) ; p,m,a,s,b=balance(x)
    assert np.allclose(a,[4,0,3]) and b[0]==0 and np.isnan(b[1]) and b[2]==1
    assert list(classify(x,np.ones_like(x)*1e-8))==['RESOLVED_OPPOSITE_SIGNS','ALL_WITHIN_ARITHMETIC_SCREEN','ONE_SIGN_OR_UNRESOLVED']
    q=np.arange(11); s=2*(q-5.); a=np.maximum(abs(s),4); f=np.zeros(11)
    assert interval(q,s,a,f,4,6,.1)==(4.,6.,'OPPOSITE_SIGNS_PERSIST')
    assert interval(q[q!=5],s[q!=5],a[q!=5],f[q!=5],4,6,.1)[2]=='GAP_IN_BRACKET'
    # Extreme independent weights attain both envelope limits.
    y=np.array([-2.,3.,-4.]); d=.2; assert np.isclose(np.sum(y*(1+d*np.sign(y))),y.sum()+d*abs(y).sum())
    print('SELF TEST PASS: active balance, quiet zero, envelope, gap exclusion')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent-v3',default='population_geometry_v3'); p.add_argument('--out-dir',default='population_geometry_v4'); p.add_argument('--self-test',action='store_true'); p.add_argument('--no-plots',action='store_true'); args=p.parse_args(); selftest()
    if args.self_test: return
    f,roots,five,parent,meta=load(args.parent_v3); out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty')
    profiles=[]; root_rows=[]; terms=[]; bounds=[]; kapp=[]; support=[]; deltas=[0,.001,.01,.05,.1,.2,.5]; common=[]
    for (a,h),g in f.groupby(['w_stride','q_stride']):
        if a==1: continue
        unit=f[(f.w_stride==1)&(f.q_stride==h)].set_index(['W_lo','Q']).sort_index()
        for (lo,hi),z in g.groupby(['W_lo','W_hi']):
            z=z.sort_values('Q'); q=z.Q.to_numpy(); n=len(q); keys=[pd.MultiIndex.from_arrays([np.full(n,j),q]) for j in range(lo,hi)]
            u=[unit.reindex(k) for k in keys]; X=np.column_stack([v.J.to_numpy() for v in u]); F=np.column_stack([v.arithmetic_floor.to_numpy() for v in u]); X5=np.column_stack([v.J_five_point.to_numpy() for v in u]); F5=4*F
            for method,x,fl,col,rr in [('three_point',X,F,'J',roots),('five_point',X5,F5,'J_five_point',five)]:
                target=z[col].to_numpy(); valid=np.isfinite(x).all(axis=1)&np.isfinite(fl).all(axis=1)&np.isfinite(target); qq=q[valid]; x=x[valid]; fl=fl[valid]; target=target[valid]; P,N,A,S,B=balance(x); sf=fl.sum(axis=1); err=abs(S/a-target)
                support.append(dict(W_lo=lo,W_hi=hi,w_stride=a,q_stride=h,method=method,parent_supported=int(np.isfinite(z[col]).sum()),complete=len(qq),max_composition_error=float(err.max()) if len(err) else None,above_arithmetic_screen=int((err>sf/a+1e-18).sum())))
                if not len(qq): continue
                if np.any(err>sf/a+1e-18): raise ValueError('Composition mismatch beyond arithmetic screen')
                profiles.append(pd.DataFrame(dict(W_lo=lo,W_hi=hi,w_stride=a,q_stride=h,method=method,Q=qq,J_plus=P,J_minus=N,activity=A,signed_sum=S,balance=B,screen_sum=sf,composition_error=err,classification=classify(x,fl))))
                sel=rr[(rr.W_lo==lo)&(rr.W_hi==hi)&(rr.q_stride==h)]
                for rid,row in enumerate(sel.itertuples(index=False)):
                    root=row.Q_root; l=row.Q_left; r=row.Q_right; il=np.flatnonzero(qq==l); ir=np.flatnonzero(qq==r)
                    base=dict(W_lo=lo,W_hi=hi,w_stride=a,q_stride=h,method=method,root_id=rid,Q_root=root,Q_left=l,Q_right=r)
                    if len(il)!=1 or len(ir)!=1 or np.any(np.diff(qq[il[0]:ir[0]+1])!=1):
                        root_rows.append(dict(base,classification='ROOT_SUPPORT_INCOMPLETE')); continue
                    i,j=il[0],ir[0]; t=(root-l)/(r-l); v=(1-t)*x[i]+t*x[j]; vf=(1-t)*fl[i]+t*fl[j]; pp,nn,aa,ss,bb=balance(v); kind=str(classify(v,vf)); floor=vf.sum(); bracket_slope=(S[j]-S[i])/(r-l); eff=aa*aa/np.sum(v*v) if aa else np.nan
                    root_rows.append(dict(base,J_plus=pp,J_minus=nn,activity=aa,signed_sum=ss,balance=bb,screen_sum=floor,activity_to_screen=aa/floor if floor else np.nan,classification=kind,n_positive=int((v>vf).sum()),n_negative=int((v<-vf).sum()),n_unresolved=int((abs(v)<=vf).sum()),effective_contributors=eff,max_share=float(max(abs(v))/aa) if aa else np.nan,bracket_slope=bracket_slope,linear_shift_per_fraction=aa/abs(bracket_slope) if bracket_slope else np.nan))
                    for k,(val,screen) in enumerate(zip(v,vf)):
                        # Reweighting, not a physical perturbation. Removal shift only first-order.
                        terms.append(dict(base,unit_W_lo=lo+k,unit_W_hi=lo+k+1,J=val,screen=screen,abs_share=abs(val)/aa if aa else np.nan,linear_removal_shift=val/bracket_slope if bracket_slope else np.nan))
                    for d in deltas:
                        L,R,status=interval(qq,S,A,sf,l,r,d); bounds.append(dict(base,relative_weight_budget=d,Q_negative=L,Q_positive=R,width=R-L,status=status))
                    for label,w in [('lower',lo),('midpoint',(lo+hi)/2),('upper',hi)]:
                        for formula,c in [('11_12',11/12),('4pi',(4*np.pi-1)/(4*np.pi))]:
                            k=10*c*w/root; kapp.append(dict(base,coordinate=label,n_coordinate=w,formula=formula,kappa=k,constant_reference=1/6,abs_delta=abs(k-1/6)))
    # Common-Q comparison: same unit pair family W3..W16, complete intersection at each h.
    for h in sorted(f.q_stride.unique()):
        u=f[(f.w_stride==1)&(f.q_stride==h)&(f.W_lo>=3)&(f.W_lo<=16)].copy(); u['M']=(u.transport_left+u.transport_right)/2
        grid=u.pivot(index='Q',columns='W_lo',values='M').dropna();
        if grid.shape[1]!=14 or grid.empty: continue
        for w in grid.columns:
            y=grid[w]; full=u[u.W_lo==w].M
            common.append(dict(q_stride=h,W_lo=w,W_hi=w+1,common_n=len(y),Q_min=grid.index.min(),Q_max=grid.index.max(),common_relative_excursion=(y.max()-y.min())/y.min(),full_relative_excursion=(full.max()-full.min())/full.min()))
    tables={'root_balance.csv':pd.DataFrame(root_rows),'root_contributions.csv':pd.DataFrame(terms),'weight_robustness.csv':pd.DataFrame(bounds),'kappa_postselection.csv':pd.DataFrame(kapp),'composition_support.csv':pd.DataFrame(support),'common_support_modulation.csv':pd.DataFrame(common)}
    for name,tab in tables.items(): tab.to_csv(out/name,index=False)
    prof=pd.concat(profiles,ignore_index=True); prof.to_csv(out/'balance_profiles.csv.gz',index=False,compression='gzip'); rb=tables['root_balance.csv']; wb=tables['weight_robustness.csv']; cs=tables['composition_support.csv']
    if not args.no_plots:
        import plotly.graph_objects as go
        fig=go.Figure()
        for (lo,hi),v in prof[(prof.q_stride==1)&(prof.method=='three_point')&(prof.w_stride==4)].groupby(['W_lo','W_hi']):
            fig.add_trace(go.Scatter(x=v.Q,y=v.balance,name=f'W{lo}–W{hi}'))
        fig.update_layout(title='Signed balance, four-rib spans',xaxis_title='Q',yaxis_title='(J+ − J−)/activity'); fig.write_html(str(out/'signed_balance.html'))
        fig=go.Figure(); g=rb[(rb.q_stride==1)&(rb.method=='three_point')]
        for a,v in g.groupby('w_stride'):
            fig.add_trace(go.Scatter(x=(v.W_lo+v.W_hi)/2,y=v.activity,mode='lines+markers',name=f'span {a}'))
        fig.update_layout(title='Activity at parent cancellation loci',xaxis_title='Pair midpoint (coordinate only)',yaxis_title='Sum of absolute unit contributions'); fig.write_html(str(out/'root_activity.html'))
    report=dict(meta,classification='NUMERICAL_DIAGNOSTIC_ONLY',component=parent['component'],component_rows=parent['component_rows'],profile_rows=len(prof),root_rows=len(rb),root_class_counts=rb.classification.value_counts().to_dict(),max_composition_error=float(cs.max_composition_error.max()),weight_budgets=deltas,weight_status_counts=wb.status.value_counts().to_dict(),python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Parent v3 fields only; no new solver trajectories or independent solver-error estimates','Arithmetic screen inherited from v3; five-point uses its conservative 4x screen, not physical error bound','Root interpolation is descriptive; opposite-sign sample brackets do not certify a continuous zero or uniqueness','Independent positive relative reweighting is a sensitivity model, not dynamically admissible perturbation','Activity and balance refer to unit pair differences in parameter space; no physical energy flux inferred','Kappa references evaluated after selection; no fitted kappa or privileged winding coordinate','Common support compares identical Q samples; no gap bridging in root brackets'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)); (out/'output_sha256.txt').write_text(''.join(sha(v.read_bytes())+'  '+v.name+'\n' for v in sorted(out.iterdir()) if v.is_file() and v.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2)); print(rb[(rb.W_lo==10)&(rb.W_hi==14)&(rb.q_stride==1)].to_string(index=False)); print(wb[(wb.W_lo==10)&(wb.W_hi==14)&(wb.q_stride==1)&(wb.method=='three_point')].to_string(index=False))
if __name__=='__main__': main()
