#!/usr/bin/env python3
"""Even radial residual, directed order margins and held-out primitive profiles."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']; TOL=1e-8

def signs(x): return np.where(np.abs(x)<=TOL,0,np.sign(x)).astype(int)
def roots(q,p):
    a,b=p[:-1],p[1:]; j=np.flatnonzero(((a<0)&(b>0))|((a>0)&(b<0)))
    out=list(q[j]-a[j]*(q[j+1]-q[j])/(b[j]-a[j]));out.extend(q[k] for k in np.flatnonzero(p==0) if 0<k<len(p)-1 and p[k-1]*p[k+1]<0);return sorted(map(float,out))
def weights(t):
    w=np.array([1/np.prod(t[i]-np.delete(t,i)) for i in range(len(t))]);return w/w[-1]
def lagrange(t,x): return np.array([np.prod((x-np.delete(t,i))/(t[i]-np.delete(t,i))) for i in range(len(t))])
def residual(x,w): return float(w@(x-x.mean()))
def orderstats(pred,x,i):
    mask=np.arange(len(x))!=i;d=x[i]-x[mask];dp=pred-x[mask];return dict(error=pred-x[i],abs_error=abs(pred-x[i]),relative_error=abs(pred-x[i])/np.ptp(x),correct_orders=int(np.sum(signs(d)==signs(dp))),total_orders=len(d),all_orders=bool(np.all(signs(d)==signs(dp))))
def selftest():
    r=np.arange(4.)+.5;t=r*r;w=weights(t);assert np.max(abs(w-[-5,9,-5,1]))<1e-13
    x=550+2*t-.2*t*t;assert abs(residual(x,w))<1e-11;x[2]+=.01;d=residual(x,w)
    for i in range(4):
        mask=np.arange(4)!=i;pred=lagrange(t[mask],t[i])@x[mask];assert abs(pred-x[i]+d/w[i])<1e-11
    q=np.arange(5.);assert roots(q,q-2)==[2.] and roots(q,q-2.5)==[2.5];assert roots(q,np.array([1,0,0,-1,-2]))==[]
    print('SELF TEST PASS: even radial weights, held-out errors, isolated roots',flush=True)
def main():
    p=argparse.ArgumentParser();[p.add_argument('--parent-v'+str(i)) for i in [8,18,19]];p.add_argument('--out-dir',default='population_geometry_v20');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz']);b18,h18,m18=authenticated(a.parent_v18,'root_inventory.csv',['root_inventory.csv','run_report.json']);b19,h19,m19=authenticated(a.parent_v19,'leave_one_root_out.csv',['leave_one_root_out.csv','run_report.json','kappa_postselection.csv']);j18=json.loads(b18['run_report.json']);j19=json.loads(b19['run_report.json']);assert j18['v8_manifest_sha256']==m8 and j19['v18_manifest_sha256']==m18
    I=csv(b18['root_inventory.csv']);H=csv(b19['leave_one_root_out.csv']);P=csv(b8['pair_fields.csv.gz'],True);H=H[(H.width==8)&(H.radius_power==2)&(H.degree==2)].set_index(KEY+['held_i']);assert H.index.is_unique
    assert len(I)==j18['pair_root_inventories'] and not I.duplicated(KEY+['i']).any() and (I.root_count==1).all();W=[];M=[];F=[];A=[];E=[];B=[];V={};max_root=max_parent=max_identity=max_parity=max_budget=max_split=0.;pg=P.groupby(KEY,sort=False)
    for key,g in I.groupby(KEY,sort=True):
        g=g.sort_values('i');r=g.radius.to_numpy(float);x=g.unique_Q.to_numpy(float);n=len(x);assert np.array_equal(g.i,np.arange(1,n+1));base=dict(zip(KEY,key),width=int(g.width.iloc[0]),center=float(g.center.iloc[0]),n=n);t=r*r;w=weights(t);D=residual(x,w);span=np.ptp(x)
        W.append(dict(base,divided_order=n-1,residual=D,divided_difference=D/np.prod(t[-1]-t[:-1]),span=span,abs_residual_over_span=abs(D)/span,weights=';'.join(map(str,w))))
        if n!=4:continue
        pp=pg.get_group(key);qs=[];ys=[]
        for z,rr in zip((pp[pp.radius==ri].sort_values('Q') for ri in r),g.itertuples(index=False)):
            q=z.Q.to_numpy(float);L=z.L.to_numpy(float);R=z.R.to_numpy(float);y=L+R;assert np.all(np.diff(q)==1);assert z.W_pair_left.nunique()==z.W_pair_right.nunique()==1;assert int(z.W_pair_left.iloc[0])==rr.W_pair_left and int(z.W_pair_right.iloc[0])==rr.W_pair_right;assert abs(rr.W_pair_left+.5+rr.radius-rr.center)<1e-12 and abs(rr.W_pair_right+.5-rr.radius-rr.center)<1e-12
            max_parity=max(max_parity,float(np.max(abs(y-z.P.to_numpy(float)))));zz=roots(q,y);assert len(zz)==1;max_root=max(max_root,abs(zz[0]-rr.unique_Q));qs.append(q);ys.append(y)
        q=qs[0];assert all(np.array_equal(q,v) for v in qs);Y=np.array(ys);V[(base['center'],key[2],key[3])]=(base,x,w,D)
        # Diagnostic only: effective secants use the observed roots.
        anchor=float(x.mean());py=np.array([np.interp(anchor,q,y) for y in Y]);den=anchor-x;valid=np.abs(den)>1e-10;sl=np.divide(py,den,out=np.full(n,np.nan),where=valid)
        if valid.all() and np.all(sl!=0):
            c=-w*py/sl;max_budget=max(max_budget,abs(c.sum()-D))
            for i in range(n):A.append(dict(base,i=i+1,anchor=anchor,P_anchor=py[i],secant_slope=sl[i],weighted_root_offset=c[i],residual=D))
            # Split the root residual using a common reference slope. The mean is a convention, not a causal attribution.
            sb=float(sl.mean())
            if abs(sb)>1e-30:
                pterm=-float(w@py)/sb;sterm=-float(w@(py*(1/sl-1/sb)));max_split=max(max_split,abs(pterm+sterm-D))
                B.append(dict(base,anchor=anchor,mean_secant_slope=sb,weighted_primitive_residual=float(w@py),common_slope_term=pterm,slope_heterogeneity_term=sterm,residual=D,relative_slope_range=np.ptp(sl)/abs(sb)))
        for i in range(n):
            mask=np.arange(n)!=i;pred=x[i]-D/w[i];old=H.loc[key+(i+1,)];max_parent=max(max_parent,abs(pred-old.predicted));max_identity=max(max_identity,abs((pred-x[i])-old.error))
            for j in np.flatnonzero(mask):
                d=x[i]-x[j];e=pred-x[i];pdiff=pred-x[j];ratio=-e/d if abs(d)>TOL else np.nan
                M.append(dict(base,held_i=i+1,reference_j=j+1,truth_gap=d,root_error=e,predicted_gap=pdiff,opposing_ratio=ratio,absolute_ratio=abs(ratio),truth_sign=int(signs(d)),predicted_sign=int(signs(pdiff)),same_order=bool(signs(d)==signs(pdiff)),strict_reversal=bool(d*pdiff<0 and abs(d)>TOL and abs(pdiff)>TOL),residual=D))
            # Target primitive excluded completely; segment choice is inherited.
            for model,power in [('ROOT_EVEN_QUADRATIC',2),('PRIMITIVE_EVEN_QUADRATIC',2),('PRIMITIVE_RADIAL_QUADRATIC',1)]:
                coeff=lagrange(r[mask]**power,r[i]**power);candidates=[float(x[mask].mean()+coeff@(x[mask]-x[mask].mean()))] if model.startswith('ROOT') else roots(q,coeff@Y[mask]);row=dict(base,held_i=i+1,model=model,interpolation=0<i<n-1,root_candidates=len(candidates),candidate_roots=';'.join(map(str,candidates)),truth=x[i],residual=D,minimum_Q=q[0],maximum_Q=q[-1])
                if len(candidates)==1 and q[0]<=candidates[0]<=q[-1]:
                    pred=candidates[0];xx=x.copy();xx[i]=pred;row.update(status='UNIQUE',predicted=pred,residual_estimate=residual(xx,w),**orderstats(pred,x,i))
                else:row.update(status='NO_UNIQUE_IN_SEGMENT' if len(candidates)!=1 else 'OUTSIDE_SEGMENT')
                F.append(row)
            # Separate two-sample test: target primitive allowed, zero not used for sample choice.
            an=float(np.median(x[mask]))
            for offset in [2,4,8,16]:
                ql=float(np.floor(an)-offset);qr=float(np.ceil(an)+offset);row=dict(base,held_i=i+1,offset=offset,anchor=an,Q_left=ql,Q_right=qr,truth=x[i],residual=D)
                if ql<q[0] or qr>q[-1]:row.update(status='OUTSIDE_SEGMENT')
                else:
                    yl=float(np.interp(ql,q,Y[i]));yr=float(np.interp(qr,q,Y[i]));row.update(P_left=yl,P_right=yr,brackets_truth=bool(ql<=x[i]<=qr))
                    if yl==yr:row.update(status='ZERO_SECANT')
                    else:
                        pred=ql-yl*(qr-ql)/(yr-yl)
                        if q[0]<=pred<=q[-1]:
                            xx=x.copy();xx[i]=pred;row.update(status='UNIQUE',predicted=pred,residual_estimate=residual(xx,w),**orderstats(pred,x,i))
                        else:row.update(status='OUTSIDE_SEGMENT')
                E.append(row)
    C=[]
    for (c,h,m),(base,x,w,d) in sorted(V.items()):
        if (c-1,h,m) not in V or (c+1,h,m) not in V:continue
        dp=(V[c-1,h,m][3]+V[c+1,h,m][3])/2
        for i in range(4):
            mask=np.arange(4)!=i;pred=float(x[mask].mean()+(dp-np.dot(w[mask],x[mask]-x[mask].mean()))/w[i]);C.append(dict(base,held_i=i+1,truth=x[i],predicted=pred,residual=d,predicted_residual=dp,residual_error=dp-d,**orderstats(pred,x,i)))
    assert len(W)==j18['windows'] and max_root<1e-8 and max_parent<1e-8 and max_identity<1e-8 and max_budget<1e-8 and max_split<1e-8 and max_parity<1e-18
    W,M,F,A,E,C=map(pd.DataFrame,[W,M,F,A,E,C]);assert len(M)==len(H)*3
    S=F.groupby(['center','model']).agg(tests=('status','size'),unique=('predicted','count'),correct=('all_orders','sum'),median_abs_error=('abs_error','median'),median_relative_error=('relative_error','median')).reset_index();T=E.groupby(['center','offset']).agg(tests=('status','size'),unique=('predicted','count'),correct=('all_orders','sum'),median_abs_error=('abs_error','median')).reset_index();U=C.groupby('center').agg(tests=('error','size'),correct=('all_orders','sum'),median_abs_error=('abs_error','median'),median_residual_error=('residual_error',lambda s:np.median(abs(s)))).reset_index()
    for name,df in [('even_radial_residuals',W),('directed_order_margins',M),('primitive_holdout',F),('primitive_root_secant_budget',A),('primitive_slope_split',pd.DataFrame(B)),('target_sample_secants',E),('adjacent_center_residual_holdout',C),('primitive_holdout_summary',S),('target_sample_summary',T),('center_residual_summary',U)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'kappa_postselection.csv').write_bytes(b19['kappa_postselection.csv']);report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifests={'v8':m8,'v18':m18,'v19':m19},hashes_verified={'v8':len(h8),'v18':len(h18),'v19':len(h19)},windows=len(W),four_root_windows=len(V),order_margin_tests=len(M),margin_disagreements=int((~M.same_order).sum()),strict_reversals=int(M.strict_reversal.sum()),primitive_holdout_tests=len(F),target_sample_tests=len(E),center_residual_tests=len(C),max_errors={'root_replay':max_root,'v19_prediction':max_parent,'v19_error_identity':max_identity,'P_sum':max_parity,'secant_budget':max_budget,'secant_split':max_split},python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Nominal affine primitives on inherited root-bearing segments, not new solver or physical time','Radial parity follows swapping L and R, not smoothness or polynomial law; divided difference order depends on width; primitive replay is restricted to width 8','Strict primitive holdout excludes entire target primitive; segment selection inherited from collective root, not blind independent data; unique means one isolated sign crossing, not a certificate excluding tangencies or zero intervals','Target-sample secants use held pair values at predetermined offsets, not strict pair holdout; extrapolations within segment allowed','Adjacent-centre residual holdout uses rank roles, not same physical pair; correlated stencils and windows','Residual and margin identities use truth and are explanatory not predictive; mean-slope split is a convention using observed roots; tie screen 1e-8 Q','Kappa copied unchanged, postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(S.to_string(index=False));print(T[T.center==12].to_string(index=False));print(U.to_string(index=False),flush=True)
if __name__=='__main__':main()
