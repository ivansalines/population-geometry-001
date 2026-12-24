#!/usr/bin/env python3
"""Radial projector/local response: capacity, action and finite root replay."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']
w=np.array([-5.,9.,-5.,1.]); v=w/np.linalg.norm(w); K=np.outer(v,v); I=np.eye(4); Pi=I-K

def roots(q,y):
    a,b=y[:-1],y[1:]; j=np.flatnonzero(((a<0)&(b>0))|((a>0)&(b<0)))
    z=list(q[j]-a[j]*(q[j+1]-q[j])/(b[j]-a[j])); z.extend(q[k] for k in np.flatnonzero(y==0) if 0<k<len(y)-1 and y[k-1]*y[k+1]<0)
    return sorted(map(float,z))
def interp(q,Y,a): return np.array([np.interp(a,q,y) for y in Y])
def norm(a): return float(np.linalg.norm(a))
def ratio(a,b): return a/b if b>0 else np.nan
def cosine(a,b): return float(np.clip(a@b/(norm(a)*norm(b)),-1,1)) if norm(a)*norm(b)>0 else np.nan
def ma(a): return float(np.max(np.abs(a)))
def sec(q,Y,a,h):
    if a-h<q[0] or a+h>q[-1]: return None
    return (interp(q,Y,a+h)-interp(q,Y,a-h))/(2*h)
def ops(s,y):
    sb=float(np.mean(s)); B=np.diag(sb/s); b=Pi@B@v; C=K@B-B@K; u=-B@y/sb
    into=K@B@Pi@y/sb; back=Pi@B@K@y/sb; act=C@y/sb
    return sb,B,b,C,u,into,back,act

def selftest():
    y=np.array([2.,-3.,4.,5.]); s=np.array([1.,2.,3.,4.]); sb,B,b,C,u,a,d,z=ops(s,y)
    assert ma(C-(np.outer(v,b)-np.outer(b,v)))<1e-14
    assert ma(z-a+d)<1e-14 and abs(a@d)<1e-14
    assert ma((-B@Pi@y/sb)-Pi@u+z)<1e-14
    assert norm(ops(np.ones(4),y)[3])<1e-14
    print('SELF TEST PASS: equal response, rank-two factorization, orthogonal action and operation-order identity',flush=True)

def main():
    p=argparse.ArgumentParser(); [p.add_argument('--parent-v'+str(i)) for i in [8,18,21]]; p.add_argument('--out-dir',default='population_geometry_v22'); p.add_argument('--self-test',action='store_true'); a=p.parse_args(); selftest()
    if a.self_test:return
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); assert not any(out.iterdir()),'Output must be empty'
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz']); b18,h18,m18=authenticated(a.parent_v18,'root_inventory.csv',['root_inventory.csv','run_report.json']); b21,h21,m21=authenticated(a.parent_v21,'projection_roots.csv',['projection_roots.csv','anchor_factorial.csv','run_report.json','kappa_postselection.csv']); j18=json.loads(b18['run_report.json']); j21=json.loads(b21['run_report.json']); assert j18['v8_manifest_sha256']==m8 and j21['parent_manifests']['v8']==m8 and j21['parent_manifests']['v18']==m18
    R=csv(b18['root_inventory.csv']); P=csv(b8['pair_fields.csv.gz'],True); pg=P.groupby(KEY,sort=False); F=csv(b21['projection_roots.csv']).set_index(KEY+['variant','i']); H=csv(b21['anchor_factorial.csv']); H=H[H.reference=='arithmetic'].set_index(KEY+['anchor_kind']); assert F.index.is_unique and H.index.is_unique
    A=[]; M=[]; J=[]; T=[]; N=[]; errors={k:0. for k in ['root_replay','factorization','spectral_identity','orthogonal_budget','order_action','root_vector','factorial_response','covariance','projection_replay']}
    def err(k,x):errors[k]=max(errors[k],ma(x))
    for key,g in R[R.width==8].groupby(KEY,sort=True):
        g=g.sort_values('i'); x=g.unique_Q.to_numpy(float); Qs=float(g.Q_root.iloc[0]); base=dict(zip(KEY,key),center=float(g.center.iloc[0])); pp=pg.get_group(key); Y=[]; qs=[]
        for rr in g.itertuples(index=False):
            z=pp[pp.radius==rr.radius].sort_values('Q'); q=z.Q.to_numpy(float); y=z.L.to_numpy(float)+z.R.to_numpy(float); assert np.all(np.diff(q)==1) and (z.W_pair_left==rr.W_pair_left).all() and (z.W_pair_right==rr.W_pair_right).all(); zz=roots(q,y); assert len(zz)==1; err('root_replay',zz[0]-rr.unique_Q); qs.append(q);Y.append(y)
        q=qs[0];Y=np.array(Y);assert all(np.array_equal(q,qq) for qq in qs)
        y0=interp(q,Y,Qs); s0=y0/(Qs-x); sb0,B0,b0,C0,u0,_,_,_=ops(s0,y0)
        for an,anc in [('collective',Qs),('mean',x.mean()),('median',np.median(x)),('minus2',Qs-2),('plus2',Qs+2)]:
            if not q[0]<anc<q[-1]:continue
            y=interp(q,Y,anc); den=anc-x; variants=[('effective',y/den)] if np.all(abs(den)>1e-10) else []
            variants += [(f'centered_h{h}',sec(q,Y,anc,h)) for h in [1,2,4,8]]
            for kind,s in variants:
                row=dict(base,anchor_kind=an,anchor=anc,response_kind=kind)
                if s is None or np.any(abs(s)<1e-30) or abs(np.mean(s))<1e-30: A.append(dict(row,status='INVALID_RESPONSE'));continue
                sb,B,b,C,u,into,back,act=ops(s,y); sigma=norm(b); cap=sigma*norm(y)/abs(sb); err('factorization',C-(np.outer(v,b)-np.outer(b,v)));err('spectral_identity',np.linalg.norm(C,2)-sigma);err('orthogonal_budget',norm(act)**2-norm(into)**2-norm(back)**2);err('order_action',-B@Pi@y/sb-Pi@u+act)
                if kind=='effective':
                    err('root_vector',u-(x-anc)); refname={'minus2':'collective_minus_2','plus2':'collective_plus_2'}.get(an,an); old=H.loc[key+(refname,)];err('factorial_response',-w@into-old.response)
                A.append(dict(row,status='OK',reference_slope=sb,capacity=sigma,action_Q=norm(act),capacity_bound_Q=cap,utilization=ratio(norm(act),cap),into_residual_Q=norm(into),back_to_radial_Q=norm(back),signed_into_D=-float(w@into),signed_back_D=-float(w@back),residual_root_Q=norm(K@u),plane_cosine_to_collective=cosine(b,b0),plane_angle_deg=float(np.degrees(np.arccos(abs(cosine(b,b0))))) if norm(b)*norm(b0)>0 else np.nan,rank=int(np.sum(np.linalg.svd(C,compute_uv=False)>max(1e-14,1e-10*sigma))),**{f's{i+1}':s[i] for i in range(4)},**{f'b{i+1}':b[i] for i in range(4)}))
                M.append(dict(row,**{f'B{i+1}{j+1}':B[i,j] for i in range(4) for j in range(4)},**{f'C{i+1}{j+1}':C[i,j] for i in range(4) for j in range(4)},**{f'action{i+1}':act[i] for i in range(4)}))
        for variant,scale in [('raw',np.ones(4))]+[(f'normalized_h{h}',sec(q,Y,Qs,h)) for h in [1,2,4,8]]:
            if scale is None or np.any(abs(scale)<1e-30):continue
            # Same numerical Euclidean K in normalized coordinates defines a different raw projector.
            S=np.diag(scale/np.mean(scale)); Si=np.diag(1/np.diag(S)); Ks=S@K@Si; Cs=Ks@B0-B0@Ks; err('covariance',Si@Cs@S-C0)
            yp=(I-Ks)@Y; zz=[roots(q,row) for row in yp]; valid=all(len(z)==1 for z in zz); actual=np.array([z[0] for z in zz]) if valid else np.full(4,np.nan)
            frozen=x+B0@Ks@y0/sb0; post=x-Ks@(x-Qs); act=-Cs@y0/sb0;err('order_action',frozen-post-act)
            for i,z in enumerate(zz):
                old=F.loc[key+(variant,i+1)]; assert len(z)==old.root_candidates
                if len(z)==1:err('projection_replay',z[0]-old.projected_root)
                J.append(dict(base,variant=variant,i=i+1,truth=x[i],projected=actual[i],frozen=frozen[i],postprojected=post[i],commutator_difference=act[i],actual_shift=actual[i]-x[i],frozen_error=frozen[i]-actual[i],root_candidates=len(z)))
            T.append(dict(base,variant=variant,unique=valid,raw_capacity=norm(b0),raw_euclidean_capacity=float(np.linalg.norm(Cs,2)),transported_metric_capacity=float(np.linalg.norm(Si@Cs@S,2)),actual_shift_Q=norm(actual-x),frozen_shift_Q=norm(frozen-x),frozen_error_Q=norm(frozen-actual),order_difference_Q=norm(act),post_error_Q=norm(post-actual),actual_D=float(w@(actual-actual.mean())),frozen_D=float(w@(frozen-frozen.mean())),**{f'K{i+1}{j+1}':Ks[i,j] for i in range(4) for j in range(4)},**{f'C{i+1}{j+1}':Cs[i,j] for i in range(4) for j in range(4)}))
        knots=np.unique(np.r_[x.min(),q[(q>x.min())&(q<x.max())],x.max(),x,Qs]); knots=knots[(knots>=x.min())&(knots<=x.max())]; vals=np.array([interp(q,Y,k)/sb0 for k in knots]); av=vals@C0.T; vv=vals@v; bv=vals@b0
        def energy(z):
            z=np.asarray(z).reshape(len(knots),-1);return float(np.sum(np.diff(knots)*(np.sum(z[:-1]**2+z[:-1]*z[1:]+z[1:]**2,axis=1))/3))
        E=energy(av); bound=norm(b0)**2*energy(vals); N.append(dict(base,lo=knots[0],hi=knots[-1],knots=len(knots),integrated_action_rms_Q=np.sqrt(E/(knots[-1]-knots[0])),integrated_utilization=np.sqrt(ratio(E,bound)),into_norm2_fraction=ratio(energy(bv),E),back_norm2_fraction=ratio(norm(b0)**2*energy(vv),E)))
    assert len(N)==64 and max(errors.values())<1e-8,errors
    A,M,J,T,N=map(pd.DataFrame,[A,M,J,T,N]); G=A[A.status=='OK'].groupby(['center','anchor_kind','response_kind']).agg(rows=('capacity','size'),capacity_median=('capacity','median'),action_median=('action_Q','median'),utilization_median=('utilization','median'),into_median=('into_residual_Q','median'),back_median=('back_to_radial_Q','median'),angle_median=('plane_angle_deg','median')).reset_index(); V=T.groupby(['center','variant']).agg(rows=('unique','size'),unique=('unique','sum'),actual_shift_median=('actual_shift_Q','median'),order_difference_median=('order_difference_Q','median'),frozen_error_median=('frozen_error_Q','median'),post_error_median=('post_error_Q','median')).reset_index()
    for name,df in [('commutator_action',A),('commutator_matrices',M),('projection_root_replay',J),('projection_order_budget',T),('profile_action',N),('commutator_summary',G),('projection_order_summary',V)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'kappa_postselection.csv').write_bytes(b21['kappa_postselection.csv']); report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifests={'v8':m8,'v18':m18,'v21':m21},hashes_verified={'v8':len(h8),'v18':len(h18),'v21':len(h21)},windows=len(N),anchor_response_rows=len(A),valid=int((A.status=='OK').sum()),ranks={str(k):int(n) for k,n in A['rank'].value_counts().items()},projection_variants=len(T),projection_unique=int(T['unique'].sum()),errors=errors,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Inherited nominal affine primitives, width 8 only; no physical time or new solver data','Effective secants use observed roots; centered slopes are local diagnostics on inherited collective-root support, not blind prediction','Using the same Euclidean projector after normalization changes the raw-coordinate projector; similarity preserves capacity in the transported metric','Frozen slopes approximate finite root shifts; actual counterfactual profiles are not solver-admissible interventions','Plane angle is unoriented; signed b cosine separately exported; capacity is an operator bound, not observed action','Profile L2 uses frozen collective response on root envelope, exact for piecewise affine interpolant; correlated windows and stencils','Kappa copied unchanged, postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n'); (out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(G[(G.center==12)&(G.response_kind=='effective')].to_string(index=False)); print(V[V.center==12].to_string(index=False),flush=True)
if __name__=='__main__':main()
