#!/usr/bin/env python3
"""Angular shape, orientation and local-response audit of nominal root corrections."""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment','variant']
MATCH=['center','q_stride','method','variant']
VARIANTS=['raw','normalized_h1','normalized_h2','normalized_h4','normalized_h8']

def norm(x): return float(np.linalg.norm(x))
def unit(x):
    n=norm(x)
    if n<=1e-30 or not np.isfinite(n): raise ValueError('Undefined vector direction')
    return x/n

def angle(a,b):
    a,b=unit(a),unit(b)
    return float(np.degrees(2*np.arctan2(norm(a-b),norm(a+b))))

def shape(e,t):
    u,v=unit(e),unit(t); g1=float(u@v);
    if abs(g1)<=1e-14: raise ValueError('Undefined signed parallel direction')
    o=u-g1*v; g2=norm(o)
    return np.array([g1,g2]), u,v,unit(o)

def plane(v,o): return np.column_stack([v,o])

def principal(A,B):
    s=np.linalg.svd(A.T@B,compute_uv=False)
    return np.degrees(np.arccos(np.clip(s,-1,1)))

def record(e,t):
    g,u,v,o=shape(e,t); phi=float(np.degrees(np.arctan2(g[1],abs(g[0]))));theta=float(np.degrees(np.arctan2(g[1],g[0])))
    return g,u,v,o,phi,theta

def selftest():
    e=np.array([4.,3.,0.,0.]);t=np.array([1.,0.,0.,0.]);g,u,v,o,p,a=record(e,t); assert np.allclose(g,[.8,.6]) and abs(p-36.86989764584402)<1e-12
    h,_,v2,o2,p2,a2=record(e,-t);assert np.allclose(h,[-.8,.6]) and abs(p2-p)<1e-12 and abs(a+a2-180)<1e-12
    e2=np.array([0.,0.,4.,3.]);t2=np.array([0.,0.,1.,0.]);_,_,v3,o3,p3,_=record(e2,t2);assert abs(p3-p)<1e-12 and np.allclose(principal(plane(v,o),plane(v3,o3)),90)
    assert angle(u,-u)==180 and angle(u,u)==0
    print('SELF TEST PASS: Pythagorean shape, sign reflection, distinct planes, stable vector angles',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v22');p.add_argument('--parent-v23');p.add_argument('--out-dir',default='population_geometry_v24');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b22,h22,m22=authenticated(a.parent_v22,'projection_order_budget.csv',['projection_order_budget.csv','projection_root_replay.csv','commutator_action.csv','run_report.json']);b23,h23,m23=authenticated(a.parent_v23,'alignment_geometry.csv',['alignment_geometry.csv','root_correction_components.csv','run_report.json','kappa_postselection.csv']);j23=json.loads(b23['run_report.json']);assert j23['parent_manifests']['v22']==m22
    A=csv(b23['alignment_geometry.csv']).set_index(KEY);R=csv(b23['root_correction_components.csv']);J=csv(b22['projection_root_replay.csv']).groupby(KEY);T=csv(b22['projection_order_budget.csv']).set_index(KEY);C=csv(b22['commutator_action.csv']);C=C[(C.anchor_kind=='collective')&(C.response_kind=='effective')].set_index(KEY[:-1]);assert A.index.is_unique and T.index.is_unique and C.index.is_unique
    rows=[]; states={}; errors={k:0. for k in ['parent_vectors','parent_cosine','parent_norms','parent_alpha','unit_circle','local_path_budget','parent_newton_alpha','commutator_sign']}
    def err(k,x):errors[k]=max(errors[k],float(np.max(np.abs(x))))
    for key,d in R.groupby(KEY,sort=True):
        d=d.sort_values('i');assert list(d.i)==[1,2,3,4]; z=A.loc[key]; j=J.get_group(key).sort_values('i');t0=T.loc[key]; c=C.loc[key[:-1]]
        F=d.frozen.to_numpy(float); e=d.actual.to_numpy(float)-F;t=d.post.to_numpy(float)-F;local=d.local_mismatch.to_numpy(float);path=d.path_remainder.to_numpy(float); en=d.newton_frozen1.to_numpy(float)-F
        err('parent_vectors',np.r_[j.projected.to_numpy()-d.actual.to_numpy(),j.frozen.to_numpy()-F,j.postprojected.to_numpy()-d.post.to_numpy(),e-d.error.to_numpy(),t-d.correction.to_numpy()]);err('commutator_sign',t+j.commutator_difference.to_numpy());err('local_path_budget',e-local-path)
        g,u,v,o,phi,theta=record(e,t);gn,un,vn,on,phin,thetan=record(en,t);alpha=float(e@t/(t@t));err('parent_alpha',alpha-z.alpha_oracle);err('parent_cosine',g[0]-z.cosine);err('parent_norms',np.array([norm(e),norm(t),abs(alpha)*norm(t),norm(e-alpha*t)])-z[['error_Q','commutator_Q','parallel_Q','orthogonal_Q']].to_numpy(float));err('unit_circle',g@g-1);err('parent_newton_alpha',float(en@t/(t@t))-z.alpha_newton1)
        rec=dict(zip(KEY,key),center=float(d.center.iloc[0]),error_Q=norm(e),commutator_Q=norm(t),parallel_Q=abs(alpha)*norm(t),orthogonal_Q=norm(e-alpha*t),g1=g[0],g2=g[1],acute_deg=phi,oriented_deg=theta,alpha=alpha,sign=int(np.sign(g[0])),newton_g1=gn[0],newton_g2=gn[1],newton_acute_deg=phin,newton_oriented_deg=thetan,newton_angle_error_deg=abs(thetan-theta),newton_error_direction_deg=angle(e,en),newton_error_Q=norm(e-en),local_Q=norm(local),path_Q=norm(path),path_fraction=norm(path)/norm(e),knots=int(d.original_to_actual_interior_knots.sum()),frozen_knots=int(d.frozen_to_actual_interior_knots.sum()),capacity=float(c.capacity),actual_shift_Q=float(t0.actual_shift_Q),near_345=abs(abs(g[0])-.8)<=.01)
        for name,x in [('e_unit',u),('t_unit',v),('orth_unit',o)]:rec.update({f'{name}{i+1}':x[i] for i in range(4)})
        k=tuple(rec[x] for x in MATCH);assert k not in states;states[k]=(rec,u,v,o);rows.append(rec)
    assert len(rows)==320 and max(errors.values())<1e-8,errors
    pairs=[]
    def compare(kind,k1,k2):
        a,u,v,o=states[k1];b,U,V,O=states[k2]; ea=angle(u,U);ta=angle(v,V);pa=principal(plane(v,o),plane(V,O));dt=abs(a['oriented_deg']-b['oriented_deg']);dp=abs(a['acute_deg']-b['acute_deg']);assert dt<=ea+ta+1e-8
        pairs.append(dict(kind=kind,center_a=k1[0],center_b=k2[0],stride_a=k1[1],stride_b=k2[1],method_a=k1[2],method_b=k2[2],variant_a=k1[3],variant_b=k2[3],acute_a=a['acute_deg'],acute_b=b['acute_deg'],acute_change=b['acute_deg']-a['acute_deg'],acute_distance=dp,oriented_distance=dt,sign_flip=a['sign']!=b['sign'],e_direction_deg=ea,t_direction_deg=ta,aligned_parallel_direction_deg=angle(a['sign']*v,b['sign']*V),orth_direction_deg=angle(o,O),plane_min_deg=float(pa[0]),plane_max_deg=float(pa[-1]),triangle_bound_deg=ea+ta,triangle_bound_slack_deg=ea+ta-dt,folded_shape_distance=norm(np.array([abs(a['g1']),a['g2']])-np.array([abs(b['g1']),b['g2']])),oriented_shape_distance=norm(np.array([a['g1'],a['g2']])-np.array([b['g1'],b['g2']])),error_ratio=b['error_Q']/a['error_Q'],parallel_ratio=b['parallel_Q']/a['parallel_Q'],orthogonal_ratio=b['orthogonal_Q']/a['orthogonal_Q']))
    for c,h,m in itertools.product(range(6,14),[1,2,4,8],['three_point','five_point']):
        for va,vb in itertools.combinations(VARIANTS,2):compare('NORMALIZATION',(c,h,m,va),(c,h,m,vb))
    for c,h,m,v in itertools.product(range(6,13),[1,2,4,8],['three_point','five_point'],VARIANTS):compare('ADJACENT_CENTER',(c,h,m,v),(c+1,h,m,v))
    for c,m,v in itertools.product(range(6,14),['three_point','five_point'],VARIANTS):
        for h,k in itertools.combinations([1,2,4,8],2):compare('STRIDE',(c,h,m,v),(c,k,m,v))
    for c,h,v in itertools.product(range(6,14),[1,2,4,8],VARIANTS):compare('METHOD',(c,h,'three_point',v),(c,h,'five_point',v))
    X=pd.DataFrame(rows);P=pd.DataFrame(pairs);assert len(P)==1560
    S=X.groupby('center').agg(rows=('acute_deg','size'),acute_min=('acute_deg','min'),acute_median=('acute_deg','median'),acute_max=('acute_deg','max'),positive=('sign',lambda x:int((x>0).sum())),negative=('sign',lambda x:int((x<0).sum())),error_median=('error_Q','median'),parallel_median=('parallel_Q','median'),orthogonal_median=('orthogonal_Q','median'),newton_angle_error_max=('newton_angle_error_deg','max'),path_fraction_median=('path_fraction','median')).reset_index()
    N=X.groupby(['center','q_stride','method']).agg(rows=('acute_deg','size'),acute_min=('acute_deg','min'),acute_max=('acute_deg','max'),signs=('sign','nunique')).reset_index();N['acute_span']=N.acute_max-N.acute_min
    G=P.groupby(['kind','center_a','center_b','stride_a','stride_b']).agg(rows=('acute_distance','size'),sign_flips=('sign_flip','sum'),acute_distance_median=('acute_distance','median'),oriented_distance_median=('oriented_distance','median'),e_direction_median=('e_direction_deg','median'),t_direction_median=('t_direction_deg','median'),plane_max_median=('plane_max_deg','median'),decreases=('acute_change',lambda x:int((x<0).sum()))).reset_index()
    H=P[(P.kind=='STRIDE')&(P.stride_a==2)&(P.stride_b==8)].copy()
    # The sign of alpha is not inferred from an acute angle. For each comparison, keep separate shape and ambient frame changes.
    for name,df in [('oriented_proportions',X),('matched_angular_geometry',P),('center_angular_summary',S),('normalization_spans',N),('matched_comparison_summary',G),('stride2_stride8_geometry',H)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'kappa_postselection.csv').write_bytes(b23['kappa_postselection.csv']);report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifests={'v22':m22,'v23':m23},hashes_verified={'v22':len(h22),'v23':len(h23)},windows=64,variants=len(X),comparisons=len(P),comparison_counts=P.kind.value_counts().to_dict(),near_345=int(X.near_345.sum()),newton_sign_agreements=int((np.sign(X.newton_g1)==X.sign).sum()),errors=errors,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Inherited nominal width-8 root-bearing segments and counterfactual projections; no new solver data or physical time','Euclidean raw-Q metric; directions are expressed in ordered pair-role coordinates, not physical spatial vectors','Adjacent centers use different physical pairs; comparison is between rank roles, not a trajectory','Normalized proportions remove amplitude and acute angles remove sign; plane principal angles are unoriented','Five normalization variants and eight stencils are correlated, not independent samples; no periodicity inference','Newton comparison uses parent local predictions on full projected profiles, not blind independent prediction','3-4-5 screen retained for illustration only; no angle used in selection; kappa unchanged postselection'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2));print(S.to_string(index=False));print(H[H.center_a==12][['method_a','variant_a','acute_distance','oriented_distance','sign_flip','e_direction_deg','t_direction_deg','plane_max_deg']].to_string(index=False),flush=True)
if __name__=='__main__':main()
