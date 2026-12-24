#!/usr/bin/env python3
"""Discrete inter-rib cancellation audit. No physical continuation or kappa fitting."""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter

class Source:
    def __init__(self,path,anchor):
        self.path=Path(path); self.z=None; self.prefix=''
        if self.path.is_file():
            self.z=zipfile.ZipFile(str(self.path)); matches=[n for n in self.z.namelist() if n.split('/')[-1]==anchor]
            if len(matches)!=1: raise ValueError('Ambiguous/missing anchor '+anchor)
            self.prefix=matches[0][:-len(anchor)]
    def read(self,name):
        return self.z.read(self.prefix+name) if self.z else (self.path/name).read_bytes()
    def close(self):
        if self.z: self.z.close()
def sha(b): return hashlib.sha256(b).hexdigest()
def checked(src,name,expected):
    b=src.read(name)
    if sha(b)!=expected: raise ValueError('Hash mismatch: '+name)
    return b

def load(p1,p2):
    a=Source(p1,'run_report.json'); b=Source(p2,'output_sha256.txt')
    # A v2 sendback contains one output manifest; source manifest is separate.
    r=json.loads(a.read('run_report.json')); manifest={line.split(None,1)[1].strip():line.split()[0] for line in b.read('output_sha256.txt').decode().splitlines() if line.strip()}
    r2=json.loads(checked(b,'run_report.json',manifest['run_report.json']))
    fields=checked(b,'stencil_fields.csv.gz',manifest['stencil_fields.csv.gz'])
    key=r['output_sha256']['points_all.csv.gz']
    if key!=r2['parent_points_sha256']: raise ValueError('v1/v2 genealogy mismatch')
    points=checked(a,'points_all.csv.gz',key); checked(a,'components.csv.gz',r['output_sha256']['components.csv.gz'])
    if r['arguments']['q_step']!=1: raise ValueError('Unit Q grid required')
    cols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status']
    df=pd.read_csv(io.BytesIO(points),compression='gzip',usecols=cols)
    if len(df)!=r['rows'] or len(df)!=r2['parent_rows']: raise ValueError('Row count mismatch')
    g=df[(df.Type=='Converged')&(df.geom_component==r2['component'])&(df.geom_branch==r2['branch'])&(df.geom_status=='eligible')].copy()
    if len(g)!=r2['component_rows'] or not np.isfinite(g.E).all(): raise ValueError('Component mismatch')
    w=g.Winding.to_numpy(int); q=g.Numberline_Q.to_numpy(float)
    if not np.all(q==np.rint(q)) or not np.all(w==g.Winding): raise ValueError('Noninteger coordinates')
    q=q.astype(int); w0=w.min(); q0=q.min(); e=np.full((w.max()-w0+1,q.max()-q0+1),np.nan); e[w-w0,q-q0]=g.E
    if np.isfinite(e).sum()!=len(g): raise ValueError('Duplicate coordinates')
    a.close(); b.close()
    return e,int(w0),int(q0),pd.read_csv(io.BytesIO(fields),compression='gzip'),dict(v1_points_sha256=key,v2_fields_sha256=sha(fields),v2_report_sha256=manifest['run_report.json'],component=r2['component'],branch=r2['branch'],component_rows=len(g),parent_rows=len(df))

def pairs(e,a,h):
    # Full rectangular support, including intermediate winding and Q samples.
    mask=np.isfinite(e); ok=minimum_filter(mask.astype(np.uint8),size=(a+1,2*h+1),origin=(-int((a+1)//2),0),mode='constant',cval=0).astype(bool)
    i,j=np.where(ok); keep=(i+a<e.shape[0])&(j>=h)&(j+h<e.shape[1]); i,j=i[keep],j[keep]
    l,m,r=e[i,j-h],e[i,j],e[i,j+h]; L,M,R=e[i+a,j-h],e[i+a,j],e[i+a,j+h]
    c0=(r-2*m+l)/h**2; c1=(R-2*M+L)/h**2
    J=(c1-c0)/a; d0=(L-l)/a; d1=(M-m)/a; d2=(R-r)/a
    J2=(d2-2*d1+d0)/h**2; sm=(d1-d0)/h; sp=(d2-d1)/h; J3=(sp-sm)/h
    # Conservative arithmetic screening only, not a bound on solver/discretization error.
    floor=64*np.finfo(float).eps*(abs(l)+2*abs(m)+abs(r)+abs(L)+2*abs(M)+abs(R))/(a*h*h)
    return i,j,J,J2,J3,sm,sp,c0,c1,floor

def roots(q,y,floor):
    # Strictly significant opposite signs; retain unresolved near-zero intervals.
    sg=np.where(y>floor,1,np.where(y<-floor,-1,0)); out=[]; prev=None
    for k in range(len(q)):
        if k and q[k]-q[k-1]!=1: prev=None
        if sg[k]==0: continue
        if prev is not None and sg[prev]!=sg[k]:
            p=prev; pos=q[p]-y[p]*(q[k]-q[p])/(y[k]-y[p]); out.append((p,k,pos,int(sg[p]),int(sg[k])))
        prev=k
    return out

def selftest():
    w,q=np.mgrid[0:12,0:31]; e=w*(q-12.25)**3+2*q*q+3*w*w
    for a in (1,2,4):
        for h in (1,2,4,8):
            i,j,J,J2,J3,sm,sp,c0,c1,f=pairs(e,a,h)
            assert len(i) and np.allclose(J,6*(j-12.25)) and np.allclose(J,J2) and np.allclose(J,J3)
            assert np.allclose((sp-sm)/h,J)
    e[5,12]=np.nan
    for a in (1,2,4):
        i,j,*_=pairs(e,a,2); assert not np.any((i<=5)&(i+a>=5)&(abs(j-12)<=2))
    assert len(roots(np.array([1,2,4,5]),np.array([-1.,1.,-1.,1.]),np.zeros(4)))==2
    assert not roots(np.array([1,3]),np.array([-1.,1.]),np.zeros(2))
    print('SELF TEST PASS: cubic analytic field, independent arithmetic paths, gap exclusion, roots')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent-v1',default='population_geometry_v1'); p.add_argument('--parent-v2',default='population_geometry_v2'); p.add_argument('--out-dir',default='population_geometry_v3'); p.add_argument('--q-strides',default='1,2,4,8'); p.add_argument('--w-strides',default='1,2,4'); p.add_argument('--self-test',action='store_true'); a=p.parse_args(); selftest()
    if a.self_test: return
    hs=sorted(set(map(int,a.q_strides.split(',')))); ws=sorted(set(map(int,a.w_strides.split(','))))
    if min(hs+ws)<1 or 1 not in hs or 1 not in ws: raise ValueError('Positive strides including 1 required')
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty')
    e,w0,q0,old,meta=load(a.parent_v1,a.parent_v2)
    frames=[]; summaries=[]; marks=[]; residual=[]; support=[]; replay=[]; independent=[]
    for s in ws:
        for h in hs:
            i,j,J,J2,J3,sm,sp,c0,c1,f=pairs(e,s,h)
            if not len(i): support.append(dict(w_stride=s,q_stride=h,n=0)); continue
            frame=pd.DataFrame(dict(W_lo=i+w0,W_hi=i+w0+s,Q=j+q0,w_stride=s,q_stride=h,J=J,J_difference_first=J2,J_flux=J3,E_QQ_lo=c0,E_QQ_hi=c1,transport_left=sm,transport_right=sp,arithmetic_floor=f))
            # Third-order estimate with fourth-order Q stencil; only if full 2h support exists.
            ii,jj,Jwide,*_=pairs(e,s,2*h); wide=pd.DataFrame(dict(W_lo=ii+w0,Q=jj+q0,J_wide=Jwide)); frame=frame.merge(wide,on=['W_lo','Q'],how='left'); frame['J_five_point']=(4*frame.J-frame.J_wide)/3
            frames.append(frame); support.append(dict(w_stride=s,q_stride=h,n=len(frame),n_five_point=int(frame.J_five_point.notna().sum())))
            for n,g in frame.groupby('W_lo'):
                g=g.sort_values('Q'); q=g.Q.to_numpy(); y=g.J.to_numpy(); fl=g.arithmetic_floor.to_numpy(); rr=roots(q,y,fl)
                err=np.maximum(abs(g.J-g.J_difference_first),abs(g.J-g.J_flux)); v=g.J_five_point.notna();
                summaries.append(dict(W_lo=n,W_hi=n+s,w_stride=s,q_stride=h,n=len(g),Q_min=q.min(),Q_max=q.max(),n_negative=int((y<-fl).sum()),n_positive=int((y>fl).sum()),n_unresolved=int((abs(y)<=fl).sum()),root_count=len(rr),max_path_disagreement=float(err.max()),path_above_floor=int((err>fl).sum()),n_five_point=int(v.sum()),median_five_point_delta=float(abs(g.loc[v,'J_five_point']-g.loc[v,'J']).median()) if v.any() else np.nan))
                for k,(l,r,pos,sl,sr) in enumerate(rr):
                    marks.append(dict(W_lo=n,W_hi=n+s,w_stride=s,q_stride=h,root_id=k,Q_root=pos,Q_left=q[l],Q_right=q[r],J_left=y[l],J_right=y[r],sign_left=sl,sign_right=sr,local_slope=(y[r]-y[l])/(q[r]-q[l]),support_n=len(q),support_min=q.min(),support_max=q.max(),min_boundary_distance=min(pos-q.min(),q.max()-pos),support_gap_count=int((np.diff(q)!=1).sum())))
                if v.any():
                    z=g.loc[v]; zq=z.Q.to_numpy(); zy=z.J_five_point.to_numpy(); zf=4*z.arithmetic_floor.to_numpy();
                    for l,r,pos,sl,sr in roots(zq,zy,zf): independent.append(dict(W_lo=n,W_hi=n+s,w_stride=s,q_stride=h,Q_root=pos,Q_left=zq[l],Q_right=zq[r],sign_left=sl,sign_right=sr))
                if h==s==1:
                    # No fitting across gaps; contiguous support only. Fit affine inter-rib difference on alternating blocks.
                    for block,ix in enumerate(np.split(np.arange(len(q)),np.flatnonzero(np.diff(q)!=1)+1)):
                        if len(ix)<40: continue
                        x=q[ix].astype(float); d=e[n+s-w0,x.astype(int)-q0]-e[n-w0,x.astype(int)-q0]; xx=x-x.mean(); train=(np.arange(len(x))//20)%2==0; test=~train
                        if test.sum()<5: continue
                        co=np.polyfit(xx[train],d[train],1); rem=d-np.polyval(co,xx); const=d[train].mean()
                        # Discrete curvature of residual equals J on interior (affine cancellation identity).
                        delta=np.diff(rem,2)-y[ix][1:-1]
                        residual.append(dict(W_lo=n,W_hi=n+s,block=block,Q_min=x.min(),Q_max=x.max(),n=len(x),n_test=int(test.sum()),affine_slope=co[0],affine_intercept_at_mean_Q=co[1],mean_Q=x.mean(),rmse_affine=float(np.sqrt(np.mean(rem[test]**2))),rmse_constant=float(np.sqrt(np.mean((d[test]-const)**2))),max_residual_curvature_identity_error=float(abs(delta).max())))
                        g.loc[g.index[ix],'affine_residual']=rem
                    frame.loc[g.index,'affine_residual']=g.get('affine_residual',pd.Series(np.nan,index=g.index))
    fields=pd.concat(frames,ignore_index=True); m=pd.DataFrame(marks); ind=pd.DataFrame(independent)
    if m.empty: raise ValueError('No significant crossings; inspect support before comparison')
    # Replay v2 centered fields on intersection; v3 can reach the outer winding pair without a transverse centered stencil.
    u=fields[(fields.w_stride==1)&(fields.q_stride==1)]; v=old[old.stride==1][['W','Q','E_QQ']]
    z=u.merge(v,left_on=['W_lo','Q'],right_on=['W','Q']).rename(columns={'E_QQ':'old_lo'}).drop(columns='W').merge(v,left_on=['W_hi','Q'],right_on=['W','Q']).rename(columns={'E_QQ':'old_hi'})
    for name,val in [('E_QQ_lo',z.E_QQ_lo-z.old_lo),('E_QQ_hi',z.E_QQ_hi-z.old_hi),('J',z.J-(z.old_hi-z.old_lo))]: replay.append(dict(field=name,n=len(z),max_abs_error=float(abs(val).max())))
    # Exact same pair/direction comparison. Multiple roots are not silently matched.
    stability=[]
    for (lo,hi),g in m.groupby(['W_lo','W_hi']):
        base=g[g.q_stride==1];
        for h in hs:
            b=g[g.q_stride==h]; t=ind[(ind.W_lo==lo)&(ind.W_hi==hi)&(ind.q_stride==h)] if len(ind) else ind
            unique=len(base)==len(b)==1; alt=len(b)==len(t)==1
            stability.append(dict(W_lo=lo,W_hi=hi,q_stride=h,n_unit=len(base),n_current=len(b),n_five_point=len(t),Q_unit=float(base.Q_root.iloc[0]) if len(base)==1 else np.nan,Q_current=float(b.Q_root.iloc[0]) if len(b)==1 else np.nan,shift_vs_unit=float(b.Q_root.iloc[0]-base.Q_root.iloc[0]) if unique else np.nan,shift_five_point=float(t.Q_root.iloc[0]-b.Q_root.iloc[0]) if alt else np.nan))
    # Post-selection references. A constant is a reference value, not a spatial locator.
    kapp=[]
    for row in m.itertuples(index=False):
        qgrid=fields[(fields.W_lo==row.W_lo)&(fields.W_hi==row.W_hi)&(fields.q_stride==row.q_stride)].Q.to_numpy()
        for loc,n in [('lower',row.W_lo),('midpoint',(row.W_lo+row.W_hi)/2),('upper',row.W_hi)]:
            for name,c in [('11_12',11./12),('4pi',(4*np.pi-1)/(4*np.pi))]:
                k=10*c*n/row.Q_root; delta=abs(k-1./6); baseline=abs(10*c*n/qgrid-1./6)
                kapp.append(dict(W_lo=row.W_lo,W_hi=row.W_hi,q_stride=row.q_stride,root_id=row.root_id,Q_root=row.Q_root,coordinate=loc,n_coordinate=n,formula=name,kappa=k,constant_reference=1./6,abs_delta=delta,reference_Q=60*c*n,support_proximity_percentile=float(np.mean(baseline<=delta))))
    for name,rows in [('pair_summary.csv',summaries),('support.csv',support),('roots.csv',marks),('five_point_roots.csv',independent),('root_stability.csv',stability),('parent_replay.csv',replay),('affine_residual_holdout.csv',residual),('kappa_postselection.csv',kapp)]: pd.DataFrame(rows).to_csv(str(out/name),index=False)
    fields.to_csv(str(out/'third_order_fields.csv.gz'),index=False,compression='gzip')
    plot='not installed'
    try:
        import plotly.graph_objects as go
        fig=go.Figure()
        for (s,h),g in m.groupby(['w_stride','q_stride']):
            fig.add_trace(go.Scatter(x=(g.W_lo+g.W_hi)/2,y=g.Q_root,mode='markers+lines',name='dn=%s dQ=%s'%(s,h)))
        fig.update_layout(title='Third-order cancellation loci (discrete pair midpoints)',xaxis_title='Pair midpoint (coordinate only)',yaxis_title='Q'); fig.write_html(str(out/'cancellation_loci.html'))
        fig=go.Figure()
        for n,g in u.groupby('W_lo'):
            fig.add_trace(go.Scatter(x=g.Q,y=g.J,name='W%s to W%s'%(n,n+1)))
        fig.update_layout(title='Mixed third-order field, unit steps',xaxis_title='Q',yaxis_title='J'); fig.write_html(str(out/'third_order_profiles.html')); plot='created'
    except ImportError: pass
    report=dict(meta,classification='NUMERICAL_DIAGNOSTIC_ONLY',q_strides=hs,w_strides=ws,field_rows=len(fields),root_count=len(m),five_point_root_count=len(ind),max_path_error=float(max(abs(fields.J-fields.J_difference_first).max(),abs(fields.J-fields.J_flux).max())),python=sys.version,numpy=np.__version__,pandas=pd.__version__,plot=plot,limitations=['Arithmetic paths are algebraically equivalent, not independent physical measurements','Five-point estimator has wider support; no solver error bound or continuous winding assumed','Only largest authenticated converged component; no bridge across missing points','Kappa is evaluated post-selection; midpoints are plotting coordinates, not physical windings','Root interpolation is descriptive, not a certified zero','Transport denotes parameter-space slope variation, not time evolution'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)); (out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2)); print(m[(m.w_stride==1)&(m.q_stride==1)].to_string(index=False)); print(pd.DataFrame(replay).to_string(index=False))
if __name__=='__main__': main()
