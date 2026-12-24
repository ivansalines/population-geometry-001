#!/usr/bin/env python3
"""Radial mode contraction and held-out root diagnostics on v18 nominal roots."""
import argparse,itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']; CFG=['q_stride','method']; TOL=1e-8

def basis(r):
    r=np.asarray(r,float); t=(r-r.mean())/max(np.ptp(r),1.)
    v=np.vander(t,N=len(r),increasing=True); q,_=np.linalg.qr(v)
    q*=np.where(np.sum(q*v,axis=0)<0,-1.,1.)
    return q

def fit(r,y,degree,power=1):
    # Center target before fitting to avoid loss of precision from the common Q offset.
    t=np.asarray(r,float)**power; m=t.mean(); s=max(np.ptp(t),1.); ym=np.mean(y)
    a=np.vander((t-m)/s,N=degree+1,increasing=True)
    b=np.linalg.lstsq(a,np.asarray(y)-ym,rcond=None)[0]
    return lambda x: ym+np.polynomial.polynomial.polyval((np.asarray(x)**power-m)/s,b)

def signs(x):
    x=np.asarray(x); return np.where(abs(x)<=TOL,0,np.sign(x)).astype(int)
def gaps(x):return np.array([x[j]-x[i] for i,j in itertools.combinations(range(len(x)),2)])
def stats(x,y):
    d=gaps(x); e=gaps(y); span=np.ptp(x)
    return dict(rmse=float(np.sqrt(np.mean((x-y)**2))),max_abs=float(np.max(abs(x-y))),relative_rmse=float(np.sqrt(np.mean((x-y)**2))/span) if span else np.nan,order_correct=int((signs(d)==signs(e)).sum()),order_total=len(d),full_order=bool(np.all(signs(d)==signs(e))))

def selftest():
    r=np.arange(4.)+.5;q=basis(r);expect=np.array([[-3,1,-1],[-1,-1,3],[1,-1,-3],[3,1,1]],float)/np.array([np.sqrt(20),2,np.sqrt(20)])
    assert np.max(abs(q[:,1:]-expect))<1e-14
    x=550+2*r+r*r; assert np.max(abs(fit(r[:3],x[:3],2)(r)-x))<1e-12
    assert stats(x,x)['full_order'];assert not stats(x,x[::-1])['full_order']
    print('SELF TEST PASS: oriented basis, quadratic holdout, sign/order checks',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v18');p.add_argument('--out-dir',default='population_geometry_v19');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b,h,m=authenticated(a.parent_v18,'root_inventory.csv',['root_inventory.csv','window_order_geometry.csv','signed_pair_gaps.csv','kappa_postselection.csv','run_report.json']);parent=json.loads(b['run_report.json']);I=csv(b['root_inventory.csv']);W=csv(b['window_order_geometry.csv']);D=csv(b['signed_pair_gaps.csv']); assert not W.duplicated(KEY).any() and not I.duplicated(KEY+['i']).any(); assert len(W)==parent['windows'] and len(I)==parent['pair_root_inventories']; W=W.set_index(KEY); dg=D[D['mode']=='segment'].groupby(KEY)
    modes=[]; trunc=[]; hold=[]; clusters=[]; vec={}; transitions=[]; cent=[]; err=0.; replay=0.; gaps_err=0.
    for key,g in I.groupby(KEY,sort=True):
        g=g.sort_values('i'); row=W.loc[key]; assert row.unique_segment_roots and (g.root_count==1).all(); n=len(g);assert n==int(row.width)//2 and np.array_equal(g.i,np.arange(1,n+1));r=g.radius.to_numpy(float);x=g.unique_Q.to_numpy(float);u=x-x.mean(); E=basis(r);coef=E.T@u; norm2=u@u; base=dict(zip(KEY,key),center=row.center,width=int(row.width),n=n,Q_root=row.Q_root); err=max(err,float(np.max(abs(u-E@coef))),float(abs(norm2-coef@coef)));replay=max(replay,abs(np.ptp(x)-row.segment_span)); d=dg.get_group(key).sort_values(['i','j']); gaps_err=max(gaps_err,float(np.max(abs(d.delta.to_numpy()-gaps(x))))); assert len(d)==n*(n-1)//2
        vec[key]=(base,r,x,coef)
        for k in range(1,n):modes.append(dict(base,mode=k,coefficient=coef[k],absolute_coefficient=abs(coef[k]),norm_fraction=coef[k]**2/norm2 if norm2 else np.nan,relative_norm=np.sqrt(norm2),span=np.ptp(x)))
        for k in range(1,n):
            pred=x.mean()+E[:,1:k+1]@coef[1:k+1];trunc.append(dict(base,degree=k,complete_basis=k==n-1,**stats(x,pred)))
        # True within-window leave-one-root-out, no degree chosen using held-out target.
        for power,degree in [(1,0),(1,1),(2,1),(1,2),(2,2)]:
            if degree>=n-1:continue
            for j in range(n):
                mask=np.arange(n)!=j; pred=float(fit(r[mask],x[mask],degree,power)(r[j]));truth=x[j];sd=signs(truth-x[mask]);sp=signs(pred-x[mask]);hold.append(dict(base,degree=degree,radius_power=power,held_i=j+1,radius=r[j],outer=j==n-1,inner=j==0,interpolation=0<j<n-1,truth=truth,predicted=pred,error=pred-truth,abs_error=abs(pred-truth),relative_abs_error=abs(pred-truth)/np.ptp(x) if np.ptp(x) else np.nan,order_correct=int((sd==sp).sum()),order_total=n-1,all_held_orders=bool(np.all(sd==sp))))
        if n>=3:
            for j in range(n):
                z=np.delete(x,j); span=np.ptp(z); sep=max(z.min()-x[j],x[j]-z.max(),0.);clusters.append(dict(base,omitted_i=j+1,outer=j==n-1,remaining_span=span,full_span=np.ptp(x),span_fraction=span/np.ptp(x) if np.ptp(x) else np.nan,omitted_separation=sep,omitted_side='LOW' if x[j]<z.min() else ('HIGH' if x[j]>z.max() else 'INSIDE'),mean_offset=x[j]-z.mean()))
    assert replay<1e-10 and gaps_err<1e-10 and err<1e-8
    # Adjacent-centre differences: fixed width and rank role, not physical pair identity or time.
    families={}
    for key,v in vec.items():
        base,r,x,c=v;families.setdefault((base['width'],base['q_stride'],base['method']),[]).append(v)
    for group,vs in families.items():
        vs=sorted(vs,key=lambda v:v[0]['center']);assert len({v[0]['center'] for v in vs})==len(vs)
        for (b0,r0,x0,c0),(b1,r1,x1,c1) in zip(vs,vs[1:]):
            if b1['center']-b0['center']!=1:continue
            assert np.array_equal(r0,r1)
            for k in range(1,len(c0)):
                z0,z1=c0[k],c1[k];flip=bool(abs(z0)>TOL and abs(z1)>TOL and z0*z1<0);transitions.append(dict(width=group[0],q_stride=group[1],method=group[2],left_center=b0['center'],right_center=b1['center'],mode=k,left_coefficient=z0,right_coefficient=z1,abs_ratio=abs(z1)/abs(z0) if abs(z0)>TOL else np.nan,abs_change=abs(z1)-abs(z0),signed_change=z1-z0,opposite_sign=flip,secant_zero_center=b0['center']-z0/(z1-z0) if flip else np.nan))
        # Held-out centre, two neighbours only. Predict centered geometry, not common position.
        for (b0,r0,x0,c0),(b1,r1,x1,c1),(b2,r2,x2,c2) in zip(vs,vs[1:],vs[2:]):
            if b1['center']-b0['center']!=1 or b2['center']-b1['center']!=1:continue
            assert np.array_equal(r0,r1) and np.array_equal(r1,r2)
            pred=((x0-x0.mean())+(x2-x2.mean()))/2; truth=x1-x1.mean();cent.append(dict(b1,**stats(truth,pred),pred_span=np.ptp(pred),true_span=np.ptp(truth)))
    M=pd.DataFrame(modes);T=pd.DataFrame(trunc);H=pd.DataFrame(hold);C=pd.DataFrame(clusters);A=pd.DataFrame(transitions);V=pd.DataFrame(cent)
    S=M.groupby(['width','center','mode']).agg(windows=('coefficient','size'),coefficient_median=('coefficient','median'),absolute_median=('absolute_coefficient','median'),fraction_median=('norm_fraction','median'),norm_median=('relative_norm','median')).reset_index()
    HS=H.groupby(['width','center','radius_power','degree','outer']).agg(tests=('abs_error','size'),median_abs_error=('abs_error','median'),median_relative_error=('relative_abs_error','median'),all_order_correct=('all_held_orders','sum'),order_correct=('order_correct','sum'),order_total=('order_total','sum')).reset_index()
    CS=C.groupby(['width','center','omitted_i']).agg(windows=('span_fraction','size'),fraction_median=('span_fraction','median'),fraction_min=('span_fraction','min'),fraction_max=('span_fraction','max'),separation_median=('omitted_separation','median')).reset_index()
    for name,df in [('radial_modes',M),('mode_truncation',T),('leave_one_root_out',H),('cluster_geometry',C),('adjacent_mode_changes',A),('leave_one_center_out',V),('center_mode_summary',S),('holdout_summary',HS),('cluster_summary',CS)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'kappa_postselection.csv').write_bytes(b['kappa_postselection.csv']);report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v18_manifest_sha256=m,v18_hashes_verified=len(h),windows=len(vec),roots=len(I),mode_rows=len(M),truncation_rows=len(T),root_holdout_rows=len(H),cluster_rows=len(C),adjacent_mode_rows=len(A),center_holdout_rows=len(V),max_basis_replay_error=err,max_parent_span_error=replay,max_parent_gap_error=gaps_err,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Inherited nominal roots, restricted to v18 root-bearing segments; no new solver data or physical time','Discrete radial basis of rank roles; coefficients depend on width and normalization','Full-basis replay is an identity; truncation uses all roots and is not prediction','Root holdout fits remaining roots at the same center; radius-power models fixed in advance; outer/inner extrapolation labelled; shared roots and stencils correlated','Center holdout uses adjacent discrete centers, not a continuity certificate; common Q removed separately; rank roles not physical pair identity','Tie screen 1e-8 Q is numerical only; kappa unchanged postselection'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(S[S.width==8].to_string(index=False),flush=True)
if __name__=='__main__':main()
