#!/usr/bin/env python3
"""Alignment and finite root corrections on nominal affine interpolants."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
from commutator_reference_v22 import KEY,roots,norm,ma,cosine,ratio,w

def slope(q,y,a):
    if not q[0]<a<q[-1]: return np.nan
    k=np.searchsorted(q,a,side='right')-1
    return (y[k+1]-y[k])/(q[k+1]-q[k])

def step(q,Y,x):
    """Fixed Newton step; no target root, clipping, or root search."""
    if not np.all(np.isfinite(x)) or np.any(x<=q[0]) or np.any(x>=q[-1]):return np.full(len(x),np.nan)
    g=np.array([np.interp(a,q,y) for a,y in zip(x,Y)])
    s=np.array([slope(q,y,a) for a,y in zip(x,Y)])
    if np.any(~np.isfinite(s)) or np.any(abs(s)<1e-30):return np.full(len(x),np.nan)
    z=x-g/s
    return z if np.all((z>q[0])&(z<q[-1])) else np.full(len(x),np.nan)

def align(e,t):
    a=ratio(float(e@t),float(t@t)); par=a*t; return a,par,e-par

def order(a,b):
    if not np.all(np.isfinite(a)):return False
    i,j=np.triu_indices(len(a),1); screen=lambda x:np.where(abs(x)>1e-8,np.sign(x),0)
    return bool(np.array_equal(screen(a[j]-a[i]),screen(b[j]-b[i])))

def selftest():
    e=np.array([4.,3.,0.,0.]); t=np.array([2.,0.,0.,0.]); a,p,o=align(e,t); assert a==2 and norm(p)==4 and norm(o)==3 and norm(e)==5
    q=np.array([0.,1.,2.,3.]);Y=np.array([[-2.,-1.,1.,3.],[-1.,0.,1.,2.]])
    # First step crosses a knot; second reaches the root of the next affine cell.
    assert np.allclose(step(q,Y,step(q,Y,np.array([.5,1.5]))),[1.5,1.])
    assert order(np.array([1.,2.]),np.array([3.,4.])) and not order(np.array([2.,1.]),np.array([3.,4.]))
    print('SELF TEST PASS: 3-4-5, piecewise Newton, order screening',flush=True)

def main():
    p=argparse.ArgumentParser();[p.add_argument('--parent-v'+str(i)) for i in [8,18,22]];p.add_argument('--out-dir',default='population_geometry_v23');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz']);b18,h18,m18=authenticated(a.parent_v18,'root_inventory.csv',['root_inventory.csv','run_report.json']);b22,h22,m22=authenticated(a.parent_v22,'projection_root_replay.csv',['projection_root_replay.csv','projection_order_budget.csv','run_report.json','kappa_postselection.csv']);j18=json.loads(b18['run_report.json']);j22=json.loads(b22['run_report.json']);assert j18['v8_manifest_sha256']==m8 and j22['parent_manifests']['v8']==m8 and j22['parent_manifests']['v18']==m18
    R=csv(b18['root_inventory.csv']);P=csv(b8['pair_fields.csv.gz'],True);pg=P.groupby(KEY,sort=False);JG=csv(b22['projection_root_replay.csv']).groupby(KEY+['variant']);T=csv(b22['projection_order_budget.csv']).set_index(KEY+['variant']);assert T.index.is_unique
    A=[];N=[];D=[];H=[];errs={k:0. for k in ['original_root_replay','projected_root_replay','commutator_sign','pythagorean','orthogonality','gain_identity','finite_shift_budget']}
    def err(k,x):errs[k]=max(errs[k],ma(x))
    for key,g in R[R.width==8].groupby(KEY,sort=True):
        g=g.sort_values('i');x=g.unique_Q.to_numpy(float);base=dict(zip(KEY,key),center=float(g.center.iloc[0]));pp=pg.get_group(key);Y=[];qs=[]
        for rr in g.itertuples(index=False):
            z=pp[pp.radius==rr.radius].sort_values('Q');q=z.Q.to_numpy(float);y=z.L.to_numpy(float)+z.R.to_numpy(float);assert np.all(np.diff(q)==1) and (z.W_pair_left==rr.W_pair_left).all() and (z.W_pair_right==rr.W_pair_right).all();zz=roots(q,y);assert len(zz)==1;err('original_root_replay',zz[0]-rr.unique_Q);qs.append(q);Y.append(y)
        q=qs[0];Y=np.array(Y);assert all(np.array_equal(q,qq) for qq in qs)
        for variant in ['raw','normalized_h1','normalized_h2','normalized_h4','normalized_h8']:
            row=dict(base,variant=variant);old=T.loc[key+(variant,)];z=JG.get_group(key+(variant,)).sort_values('i');F=z.frozen.to_numpy(float);post=z.postprojected.to_numpy(float);t=post-F;K=np.array([[old[f'K{i+1}{j+1}'] for j in range(4)] for i in range(4)]);Yp=(np.eye(4)-K)@Y
            err('commutator_sign',t+z.commutator_difference.to_numpy(float))
            # Forecasts use the inherited frozen estimate and projected profile, not target roots.
            n0=step(q,Yp,x);n1=step(q,Yp,F);n2=step(q,Yp,n1);ap1=ratio(float((n1-F)@t),float(t@t));ap2=ratio(float((n2-F)@t),float(t@t))
            predictions={'FROZEN':F,'POST':post,'NEWTON_ORIGINAL_1':n0,'NEWTON_FROZEN_1':n1,'NEWTON_FROZEN_2':n2,'ALIGNED_NEWTON_1':F+ap1*t,'ALIGNED_NEWTON_2':F+ap2*t}
            rr=[roots(q,y) for y in Yp];assert all(len(r)==1 for r in rr);actual=np.array([r[0] for r in rr]);err('projected_root_replay',actual-z.projected.to_numpy(float));e=actual-F;alpha,par,perp=align(e,t);en=norm(e);tn=norm(t);pn=norm(par);on=norm(perp);cos=cosine(e,t);err('pythagorean',en**2-pn**2-on**2);err('orthogonality',perp@t);gain=en**2-norm(e-t)**2;err('gain_identity',gain-(2*alpha-1)*tn**2)
            local=n0-F;path=actual-n0;err('finite_shift_budget',e-local-path)
            A.append(dict(row,error_Q=en,commutator_Q=tn,cosine=cos,alpha_oracle=alpha,parallel_Q=pn,orthogonal_Q=on,parallel_fraction=ratio(pn,en),orthogonal_fraction=ratio(on,en),parallel_norm2_fraction=ratio(pn**2,en**2),pythagorean_345_distance=abs(ratio(pn,en)-.8),full_improves=norm(e-t)<en,oracle_error_Q=on,local_mismatch_Q=norm(local),path_remainder_Q=norm(path),local_path_cosine=cosine(local,path),alpha_newton1=ap1,alpha_newton2=ap2,local_parallel_Q=float(local@t/tn),path_parallel_Q=float(path@t/tn),local_orthogonal_Q=norm(local-(local@t)/(tn**2)*t),path_orthogonal_Q=norm(path-(path@t)/(tn**2)*t)))
            for i in range(4):
                delta=actual[i]-x[i];s=slope(q,Yp[i],x[i]);g0=np.interp(x[i],q,Yp[i]);sf=slope(q,Yp[i],F[i]);eff=-g0/delta if abs(delta)>1e-12 else np.nan
                knots=int(np.count_nonzero((q>min(x[i],actual[i]))&(q<max(x[i],actual[i]))));fk=int(np.count_nonzero((q>min(F[i],actual[i]))&(q<max(F[i],actual[i]))))
                D.append(dict(row,i=i+1,original=x[i],actual=actual[i],frozen=F[i],post=post[i],error=e[i],correction=t[i],parallel=par[i],orthogonal=perp[i],newton_original=n0[i],newton_frozen1=n1[i],newton_frozen2=n2[i],local_mismatch=local[i],path_remainder=path[i],projected_value_original=g0,projected_slope_original=s,projected_slope_frozen=sf,projected_effective_slope=eff,original_to_actual_interior_knots=knots,frozen_to_actual_interior_knots=fk))
            predictions['ORACLE_ALIGNED']=F+par
            for name,pred in predictions.items():
                valid=bool(np.all(np.isfinite(pred)));er=norm(pred-actual) if valid else np.nan
                N.append(dict(row,model=name,valid=valid,error_Q=er,relative_error=ratio(er,en),improves=bool(valid and er<en-1e-12),same_order=order(pred,actual),actual_residual_D=float(w@(actual-actual.mean())),predicted_residual_D=float(w@(pred-pred.mean())) if valid else np.nan))
            H.append(dict(row,alpha_oracle=alpha,alpha_newton1=ap1,alpha_newton2=ap2,alpha1_error=abs(ap1-alpha),alpha2_error=abs(ap2-alpha),alpha1_sign_agreement=bool(np.sign(ap1)==np.sign(alpha)),alpha2_sign_agreement=bool(np.sign(ap2)==np.sign(alpha)),newton1_same_affine_cell=bool(all(d['frozen_to_actual_interior_knots']==0 for d in D[-4:]))))
    assert len(A)==320 and max(errs.values())<1e-8,errs
    A,N,D,H=map(pd.DataFrame,[A,N,D,H]);S=A.groupby(['center','variant']).agg(rows=('error_Q','size'),full_improves=('full_improves','sum'),cosine_median=('cosine','median'),alpha_median=('alpha_oracle','median'),parallel_fraction_median=('parallel_fraction','median'),orthogonal_fraction_median=('orthogonal_fraction','median'),local_mismatch_median=('local_mismatch_Q','median'),path_remainder_median=('path_remainder_Q','median')).reset_index();V=N.groupby(['center','model']).agg(tests=('valid','size'),valid=('valid','sum'),improves=('improves','sum'),same_order=('same_order','sum'),error_median=('error_Q','median'),relative_error_median=('relative_error','median')).reset_index()
    for name,df in [('alignment_geometry',A),('root_correction_components',D),('correction_models',N),('alpha_prediction',H),('center_alignment_summary',S),('correction_summary',V)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'kappa_postselection.csv').write_bytes(b22['kappa_postselection.csv']);report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifests={'v8':m8,'v18':m18,'v22':m22},hashes_verified={'v8':len(h8),'v18':len(h18),'v22':len(h22)},windows=64,projection_variants=len(A),root_rows=len(D),model_tests=len(N),full_improves=int(A.full_improves.sum()),near_345=int((A.pythagorean_345_distance<=.01).sum()),errors=errs,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Inherited nominal piecewise affine profiles and width-8 root-bearing segments; no new solver data or physical time','Oracle alignment uses actual projected roots, not predictive; Euclidean raw-Q metric, signed alpha','Newton steps use full projected profile and inherited frozen estimate, not projected roots; no blind solver prediction; invalid steps retained, no clipping or search fallback','Local/path split uses actual root for evaluation and is reference dependent; knot count is diagnostic not physical curvature','Near-3-4-5 screen is illustrative: absolute difference of parallel norm fraction from 0.8 <= 0.01; not a physical threshold','Windows and stencils correlated; kappa unchanged postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(V[V.center==12].to_string(index=False),flush=True)
if __name__=='__main__':main()
