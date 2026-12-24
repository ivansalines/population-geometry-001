#!/usr/bin/env python3
"""Signed radial persistence, exact local-response budgets and discrete-scale cancellation."""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment','variant']
MATCH=['center','q_stride','method','variant']
V=np.array([-5.,9.,-5.,1.])/np.sqrt(132.)
PI=np.eye(4)-np.outer(V,V)
HS=[1,2,4,8]

def norm(x): return float(np.linalg.norm(x))
def ratio(a,b): return float(a/b) if b>0 else np.nan
def angle(a,b):
    if min(norm(a),norm(b))==0:return np.nan
    u=a/norm(a);v=b/norm(b)
    return float(np.degrees(2*np.arctan2(norm(u-v),norm(u+v))))
def split(x):return float(V@x), PI@x

def response_budget(f,g,s0,s):
    # f: frozen shift; g: negative projected value at original root.
    # g0=s0*f is the equivalent forcing in the frozen construction.
    g0=s0*f; inv0=1/s0; inv=1/s
    return (g-g0)*(inv+inv0)/2, (g+g0)*(inv-inv0)/2

def chord(a,b):
    # Algebraic straight chord between observed vectors, not an interpolation of the solver.
    d=b-a; den=float(d@d); u=float(np.clip(-(a@d)/den,0,1)) if den>0 else 0.
    ra,rb=V@a,V@b
    t=float(-ra/(rb-ra)) if ra*rb<0 else np.nan
    return u,norm(a+u*d),t,norm(a+t*d) if np.isfinite(t) else np.nan

def selftest():
    z=np.array([1.,2.,3.,4.]); s0=np.array([1.,2.,3.,4.]); s=np.array([2.,3.,4.,5.]);f=z/s0;g=z+1
    a,b=response_budget(f,g,s0,s);assert np.allclose(a+b,g/s-f)
    r,p=split(z);assert abs(norm(z)**2-r*r-norm(p)**2)<1e-12 and abs(V@p)<1e-12
    u,n,t,k=chord(V,-V);assert abs(u-.5)<1e-14 and n<1e-14 and abs(t-.5)<1e-14 and k<1e-14
    # A radial sign flip need not cancel the full vector.
    p=PI@np.array([1.,0.,0.,0.]);u,n,t,k=chord(V+p,-V+p);assert np.isclose(k,norm(p)) and k>0
    print('SELF TEST PASS: radial decomposition, symmetric response budget, sign flip without full cancellation',flush=True)

def main():
    p=argparse.ArgumentParser();[p.add_argument('--parent-v'+str(i)) for i in [22,23,24]];p.add_argument('--out-dir',default='population_geometry_v25');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b22,h22,m22=authenticated(a.parent_v22,'commutator_action.csv',['commutator_action.csv','projection_root_replay.csv','projection_order_budget.csv','run_report.json']);b23,h23,m23=authenticated(a.parent_v23,'root_correction_components.csv',['root_correction_components.csv','run_report.json','kappa_postselection.csv']);b24,h24,m24=authenticated(a.parent_v24,'oriented_proportions.csv',['oriented_proportions.csv','run_report.json','kappa_postselection.csv'])
    assert json.loads(b23['run_report.json'])['parent_manifests']['v22']==m22
    assert json.loads(b24['run_report.json'])['parent_manifests']=={'v22':m22,'v23':m23}
    assert b23['kappa_postselection.csv']==b24['kappa_postselection.csv']
    C=csv(b22['commutator_action.csv']);C=C[(C.anchor_kind=='collective')&(C.response_kind=='effective')].set_index(KEY[:-1]);J=csv(b22['projection_root_replay.csv']).groupby(KEY);KDATA=csv(b22['projection_order_budget.csv']).set_index(KEY);X=csv(b24['oriented_proportions.csv']).set_index(KEY);R=csv(b23['root_correction_components.csv']);assert X.index.is_unique and C.index.is_unique
    E={k:0. for k in ['parent_vectors','parent_units','parent_norms','pythagorean','radial_orthogonality','newton_local','response_budget','total_budget','radial_budget','complement_budget']}
    def err(k,x):E[k]=max(E[k],float(np.max(np.abs(x))))
    rows=[]; states={}; components=[]; affine=[]
    for key,d in R.groupby(KEY,sort=True):
        d=d.sort_values('i'); assert list(d.i)==[1,2,3,4]; x=d.original.to_numpy(float); actual=d.actual.to_numpy(float); F=d.frozen.to_numpy(float); post=d.post.to_numpy(float); e=actual-F;t=post-F; local=d.local_mismatch.to_numpy(float); path=d.path_remainder.to_numpy(float); n=d.newton_frozen1.to_numpy(float)-F
        j=J.get_group(key).sort_values('i');z=X.loc[key];c=C.loc[key[:-1]];s0=c[[f's{i}' for i in range(1,5)]].to_numpy(float);s=d.projected_slope_original.to_numpy(float);g=-d.projected_value_original.to_numpy(float);f=F-x
        assert np.all(np.isfinite(s0)) and np.all(np.isfinite(s)) and min(np.min(abs(s)),np.min(abs(s0)))>1e-30
        err('parent_vectors',np.r_[j.projected.to_numpy()-actual,j.frozen.to_numpy()-F,j.postprojected.to_numpy()-post,e-d.error.to_numpy(),t-d.correction.to_numpy()]);err('parent_units',np.r_[e/norm(e)-z[[f'e_unit{i}' for i in range(1,5)]].to_numpy(float),t/norm(t)-z[[f't_unit{i}' for i in range(1,5)]].to_numpy(float)]);err('parent_norms',np.array([norm(e),norm(t)])-z[['error_Q','commutator_Q']].to_numpy(float))
        force,slope=response_budget(f,g,s0,s);err('newton_local',g/s-f-local);err('response_budget',force+slope-local);err('total_budget',force+slope+path-e)
        radial,pv=split(e);tr,tp=split(t);rnew,pnew=split(n);err('pythagorean',norm(e)**2-radial**2-norm(pv)**2);err('radial_orthogonality',V@pv)
        rf,pf=split(force);rs,ps=split(slope);rp,pp=split(path);err('radial_budget',rf+rs+rp-radial);err('complement_budget',pf+ps+pp-pv)
        rec=dict(zip(KEY,key),center=float(d.center.iloc[0]),error_Q=norm(e),signed_radial_Q=radial,complement_Q=norm(pv),radial_fraction=abs(radial)/norm(e),signed_radial_fraction=radial/norm(e),radial_angle_deg=float(np.degrees(np.arctan2(norm(pv),abs(radial)))),signed_t_radial_Q=tr,t_radial_fraction=tr/norm(t),t_complement_Q=norm(tp),newton_signed_radial_Q=rnew,newton_radial_sign_agrees=bool(np.sign(rnew)==np.sign(radial)),newton_radial_angle_deg=float(np.degrees(np.arctan2(norm(pnew),abs(rnew)))),radial_sign=int(np.sign(radial)),t_radial_sign=int(np.sign(tr)),alpha_sign=int(z.sign),frozen_shift_Q=norm(f),actual_shift_Q=norm(actual-x),shift_cancellation=1-ratio(norm(e),norm(f)+norm(actual-x)),radial_force_Q=rf,radial_inverse_slope_Q=rs,radial_path_Q=rp,radial_cancellation=1-ratio(abs(radial),abs(rf)+abs(rs)+abs(rp)),vector_cancellation=1-ratio(norm(e),norm(force)+norm(slope)+norm(path)),complement_cancellation=1-ratio(norm(pv),norm(pf)+norm(ps)+norm(pp)),force_Q=norm(force),inverse_slope_Q=norm(slope),path_Q=norm(path),complement_force_Q=norm(pf),complement_inverse_slope_Q=norm(ps),complement_path_Q=norm(pp))
        for name,val in [('error',e),('radial_vector',radial*V),('complement',pv),('t',t),('force',force),('inverse_slope',slope),('path',path)]:rec.update({f'{name}{i+1}':val[i] for i in range(4)})
        for i in range(4):components.append(dict(zip(KEY,key),center=rec['center'],i=i+1,frozen_shift=f[i],actual_shift=actual[i]-x[i],frozen_equivalent_forcing=s0[i]*f[i],projected_forcing=g[i],frozen_slope=s0[i],projected_slope=s[i],force_term=force[i],inverse_slope_term=slope[i],path=path[i],error=e[i]))
        # Rank-one affine counterfactual, using only frozen anchor, original roots,
        # original effective slopes and the inherited projector. Compare to actual afterwards.
        kd=KDATA.loc[key];K=kd[[f'K{i}{j}' for i in range(1,5) for j in range(1,5)]].to_numpy(float).reshape(4,4)
        assert abs(K[1,1])>1e-12
        aa=K[:,1]/K[1,1];bb=K[1,:];assert norm(K-np.outer(aa,bb))<1e-12
        beta=float(bb@s0);sb=float(np.mean(s0));assert abs(sb)>1e-30
        pred_s=s0-K@s0;dg=g-s0*f;pred_dg=(x-float(c.anchor))*(K@s0)
        slope_defect=norm(s-pred_s)/norm(s0);forcing_defect_Q=norm((dg-pred_dg)/s0)
        valid=bool(np.all(abs(pred_s)>1e-30));mode=aa*(F-float(c.anchor))*sb/pred_s if valid else np.full(4,np.nan);pred=(beta/sb)*mode
        # All diagnostics retained; affine compatibility is a posteriori, not an independent forecast.
        affine.append(dict(zip(KEY,key),center=rec['center'],beta=beta,beta_normalized=beta/sb,mode_radial_Q=float(V@mode),mode_norm_Q=norm(mode),mode_angle_deg=angle(mode,V),predicted_radial_Q=float(V@pred),observed_radial_Q=radial,prediction_error_Q=norm(pred-e),relative_prediction_error=ratio(norm(pred-e),norm(e)),slope_defect_relative=slope_defect,forcing_defect_Q=forcing_defect_Q,path_Q=norm(path),valid=valid,affine_screen=bool(valid and slope_defect<1e-8 and forcing_defect_Q<1e-10 and norm(path)<1e-10),sign_agrees=bool(valid and np.sign(V@pred)==np.sign(radial)),**{f'mode{i+1}':mode[i] for i in range(4)},**{f'prediction{i+1}':pred[i] for i in range(4)}))
        k=tuple(rec[x] for x in MATCH);assert k not in states;states[k]=(rec,e,pv,t,force,slope,path);rows.append(rec)
    assert len(rows)==320 and max(E.values())<1e-9,E
    pairs=[];hold=[];triples=[]
    for c,m,var in itertools.product(range(6,14),['three_point','five_point'],['raw','normalized_h1','normalized_h2','normalized_h4','normalized_h8']):
        series=[states[(c,h,m,var)] for h in HS]
        for (h,A),(k,B) in itertools.combinations(zip(HS,series),2):
            a,e,p,t,*_=A;b,f,q,T,*_=B;u,mn,z,rz=chord(e,f);ra,rb=a['signed_radial_Q'],b['signed_radial_Q']
            pairs.append(dict(center=c,method=m,variant=var,h_a=h,h_b=k,radial_sign_flip=bool(ra*rb<0),t_radial_sign_flip=bool(a['t_radial_sign']*b['t_radial_sign']<0),e_angle_deg=angle(e,f),folded_e_angle_deg=angle(np.sign(ra)*e,np.sign(rb)*f),complement_angle_deg=angle(p,q),folded_complement_angle_deg=angle(np.sign(ra)*p,np.sign(rb)*q),radial_ratio=ratio(abs(rb),abs(ra)),complement_ratio=ratio(norm(q),norm(p)),error_ratio=ratio(norm(f),norm(e)),radial_fraction_difference=abs(a['radial_fraction']-b['radial_fraction']),chord_min_parameter=u,chord_min_Q=mn,chord_radial_zero_parameter=z,chord_norm_at_radial_zero_Q=rz,chord_residual_relative=ratio(rz,min(norm(e),norm(f))) if np.isfinite(rz) else np.nan))
        for h,A in zip(HS,series):
            a,e,p,t,*_=A; train=[np.sign(B[0]['signed_radial_Q'])*B[1]/norm(B[1]) for k,B in zip(HS,series) if k!=h];ref=np.sum(train,axis=0);ref=ref/norm(ref);fold=np.sign(a['signed_radial_Q'])*e/norm(e)
            hold.append(dict(center=c,method=m,variant=var,held_stride=h,fixed_axis_angle_deg=a['radial_angle_deg'],held_direction_error_deg=angle(ref,fold),held_radial_fraction_error=abs(float(V@ref)-a['radial_fraction']),training_direction_radial_fraction=float(V@ref)))
        a,b,d=[series[i][0] for i in [1,2,3]]
        triples.append(dict(center=c,method=m,variant=var,sign_sequence=''.join('+' if x['radial_sign']>0 else '-' if x['radial_sign']<0 else '0' for x in [A[0] for A in series]),t_sign_sequence=''.join('+' if x['t_radial_sign']>0 else '-' if x['t_radial_sign']<0 else '0' for x in [A[0] for A in series]),h4_radial_min=abs(b['signed_radial_Q'])<min(abs(a['signed_radial_Q']),abs(d['signed_radial_Q'])),h4_complement_min=b['complement_Q']<min(a['complement_Q'],d['complement_Q']),h4_error_min=b['error_Q']<min(a['error_Q'],d['error_Q']),h4_radial_ratio_to_h2=ratio(abs(b['signed_radial_Q']),abs(a['signed_radial_Q'])),h4_complement_ratio_to_h2=ratio(b['complement_Q'],a['complement_Q']),h4_error_ratio_to_h2=ratio(b['error_Q'],a['error_Q']),h8_radial_ratio_to_h4=ratio(abs(d['signed_radial_Q']),abs(b['signed_radial_Q'])),h8_complement_ratio_to_h4=ratio(d['complement_Q'],b['complement_Q']),h8_error_ratio_to_h4=ratio(d['error_Q'],b['error_Q'])))
    A=pd.DataFrame(rows);P=pd.DataFrame(pairs);H=pd.DataFrame(hold);T=pd.DataFrame(triples);D=pd.DataFrame(components)
    S=A.groupby(['center','q_stride']).agg(rows=('error_Q','size'),radial_fraction_min=('radial_fraction','min'),radial_fraction_median=('radial_fraction','median'),radial_fraction_max=('radial_fraction','max'),radial_angle_median=('radial_angle_deg','median'),negative=('radial_sign',lambda x:int((x<0).sum())),error_median=('error_Q','median'),radial_median=('signed_radial_Q','median'),complement_median=('complement_Q','median'),force_radial_median=('radial_force_Q','median'),slope_radial_median=('radial_inverse_slope_Q','median'),path_radial_median=('radial_path_Q','median'),radial_cancellation_median=('radial_cancellation','median'),vector_cancellation_median=('vector_cancellation','median'),complement_cancellation_median=('complement_cancellation','median'),shift_cancellation_median=('shift_cancellation','median')).reset_index()
    G=A.groupby('center').agg(rows=('error_Q','size'),radial_fraction_min=('radial_fraction','min'),radial_fraction_median=('radial_fraction','median'),radial_fraction_max=('radial_fraction','max'),radial_angle_min=('radial_angle_deg','min'),radial_angle_max=('radial_angle_deg','max'),newton_sign_agrees=('newton_radial_sign_agrees','sum')).reset_index();G['radial_fraction_span']=G.radial_fraction_max-G.radial_fraction_min
    U=P.groupby(['center','h_a','h_b']).agg(rows=('error_ratio','size'),radial_sign_flips=('radial_sign_flip','sum'),folded_e_angle_median=('folded_e_angle_deg','median'),folded_complement_angle_median=('folded_complement_angle_deg','median'),radial_ratio_median=('radial_ratio','median'),complement_ratio_median=('complement_ratio','median'),error_ratio_median=('error_ratio','median'),chord_residual_relative_median=('chord_residual_relative','median')).reset_index()
    HSUM=H.groupby('center').agg(rows=('held_stride','size'),held_direction_error_median=('held_direction_error_deg','median'),held_direction_error_max=('held_direction_error_deg','max'),fixed_axis_angle_median=('fixed_axis_angle_deg','median')).reset_index()
    AFF=pd.DataFrame(affine);AS=AFF.groupby(['center','q_stride']).agg(rows=('valid','size'),affine_screen=('affine_screen','sum'),sign_agrees=('sign_agrees','sum'),beta_normalized_median=('beta_normalized','median'),mode_radial_median=('mode_radial_Q','median'),prediction_error_max=('prediction_error_Q','max'),slope_defect_max=('slope_defect_relative','max'),forcing_defect_max=('forcing_defect_Q','max')).reset_index()
    for name,df in [('affine_rank_one_factorization',AFF),('affine_factor_summary',AS),('signed_radial_geometry',A),('local_response_component_budget',D),('matched_scale_geometry',P),('scale_cancellation_triplets',T),('radial_direction_holdout',H),('center_stride_summary',S),('center_radial_summary',G),('scale_comparison_summary',U),('holdout_summary',HSUM)]:df.to_csv(out/(name+'.csv'),index=False)
    (out/'kappa_postselection.csv').write_bytes(b24['kappa_postselection.csv']);report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifests={'v22':m22,'v23':m23,'v24':m24},hashes_verified={'v22':len(h22),'v23':len(h23),'v24':len(h24)},windows=len(C),variants=len(A),component_rows=len(D),scale_comparisons=len(P),scale_triplets=len(T),direction_holdouts=len(H),affine_screen_count=int(AFF.affine_screen.sum()),affine_sign_agreements=int(AFF.sign_agrees.sum()),newton_radial_sign_agreements=int(A.newton_radial_sign_agrees.sum()),errors=E,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Inherited nominal width-8 root-bearing segments and diagnostic projected profiles; no physical time or new solver data','Euclidean fixed v is the algebraic radial residual direction, not a spatial axis; normalized projections are different interventions','Response budget uses inherited collective effective secants and original-root local slopes; symmetric split is a convention, not causal attribution','Local/path split and true displacement use actual roots for evaluation; Newton direction replay is not blind prediction','Straight chords are geometric constructions only; no intermediate stencil or zero crossing inferred','Direction holdout excludes one discrete stride only, uses the observed sign to fold directions and correlated variants; not sign or amplitude prediction','Rank-one affine surrogate assumes effective slopes across the original and projected intervals; compatibility screen uses actual local slopes, forcing and path remainder, not independent evidence','Kappa copied unchanged, postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2));print(G.to_string(index=False));print(S[S.center==12].to_string(index=False));print(U[U.center==12].to_string(index=False));print(HSUM.to_string(index=False));print(AS[AS.center==12].to_string(index=False));print(T[T.center==12][['method','variant','sign_sequence','t_sign_sequence','h4_radial_min','h4_complement_min','h4_error_min']].to_string(index=False),flush=True)
if __name__=='__main__':main()
