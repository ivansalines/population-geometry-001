#!/usr/bin/env python3
"""Joint local root/graph-frame transport audit, with exact structural controls."""
import argparse, io, json, math, sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd
from parent_reference import authenticated, sha
from energy_reference_v27 import source, exact_case, W, total
from inspect_population_geometry_v29 import (operators, echelon, combine, dot, matrix,
    exact_kernel, roll, eligible_edges, angle_difference)

FACTORS='separable_q_factors.csv'
FLAGS='energy_flag_transport.csv'
SCALES=(.5,1.,2.)
RTOLS=(1e-6,1e-8,1e-10,1e-12)
AMPS=(F(1,10**10),F(1,10**8),F(1,10**6))

def stencil(w,q):
    return ({(w,q+1):F(1,2),(w,q-1):F(-1,2)},
            {(w+1,q):F(1,2),(w-1,q):F(-1,2)})

def restrict(row,U): return {k:v for k,v in row.items() if k in U and v}

def touched(edges,U):
    return [e for e in edges if any(k in U for node in (e,(e[0],e[1]+1)) for row in stencil(*node) for k in row)]

def components(edges):
    groups=[]
    for e in edges:
        if not groups or e!=(groups[-1][-1][0],groups[-1][-1][1]+1):groups.append([])
        groups[-1].append(e)
    return groups

def null_basis(rows,U,rank):
    A=matrix(rows,U); norms=np.linalg.norm(A,axis=1); A=A[norms>0]/norms[norms>0,None]
    if not len(A):return np.eye(len(U)),0.,0.
    _,s,Vh=np.linalg.svd(A,full_matrices=A.shape[0]<A.shape[1])
    gap_low=float(s[rank]) if rank<len(s) else 0.
    gap_high=float(s[rank-1]) if rank else 0.
    if rank and (gap_high<1e-11 or gap_low>1e-9):raise ValueError('Exact/numeric constraint basis not resolved: '+str((rank,gap_high,gap_low)))
    K=Vh[rank:].T
    assert np.linalg.norm(A@K)<1e-8
    return K,gap_high,gap_low

def root_constraints(cases,profiles,E,U):
    """Rows preserving nine actual affine roots exactly (as long as slopes stay nonzero)."""
    rows=[]; roots={}; U=set(U)
    for k,(cell,_) in cases.items():
        y,s=profiles[k]; old=exact_case(*k,cell,E,'raw'); roots[k]=old
        Y=[{}]; S=[{}]
        for a,b in zip(y,s):Y[0]=combine(Y[0],a);S[0]=combine(S[0],b)
        Y+=y; S+=s
        for i in range(4):
            a={};b={}
            for j in range(4):
                c=F(int(i==j))-F(W[i]*W[j],132)
                a=combine(a,y[j],c); b=combine(b,s[j],c)
            Y.append(a); S.append(b)
        for a,b,r in zip(Y,S,[old['root']]+old['pair']+old['projected']):
            c=combine(a,b,r-F(cell)); assert dot(c,E)==0
            rows.append(restrict(c,U))
    return rows,roots

def alpha_and_grad(E,node,scales,U):
    """Exact energy differences first; alpha in (e_W,t cross e_W) frame.
    Minimal transport along a fixed W preserves e_W, hence roll is delta alpha.
    """
    sw,sq,se=scales; rq,rw=stencil(*node)
    a=1./sq; b=float(dot(rq,E))/se; c=float(dot(rw,E))/se
    n=math.hypot(a,b); z=-sw*c*a/n
    alpha=math.atan(z)
    dQ=sw*c*a*b/(n**3*(1+z*z)*se)
    dW=-sw*a/(n*(1+z*z)*se)
    g=dQ*matrix([rq],U)[0]+dW*matrix([rw],U)[0]
    return alpha,g

def transport_operator(E,edges,U,scales):
    nodes=sorted(set(edges)|{(w,q+1) for w,q in edges})
    vals={k:alpha_and_grad(E,k,scales,U) for k in nodes}
    T=np.array([vals[w,q+1][1]-vals[w,q][1] for w,q in edges])
    ref=np.array([angle_difference(vals[w,q+1][0],vals[w,q][0]) for w,q in edges])
    return T,ref

def split(T,edges,groups):
    """Component endpoint totals, and orthogonal zero-sum redistribution."""
    loc={e:i for i,e in enumerate(edges)}; R=T.copy(); B=[]; Bscaled=[]; labels=[]
    for g in groups:
        ix=[loc[e] for e in g if e in loc]
        if not ix:continue
        # Embed untouched edges as zero; the mean spans the ENTIRE component.
        s=T[ix].sum(axis=0); B.append(s); Bscaled.append(s/math.sqrt(len(g)))
        R[ix]-=s/len(g)
        labels.append((g[0][0],g[0][1],g[-1][1]+1,len(g),len(ix)))
    # Full residual includes mean on untouched edges, encoded by one orthogonal row per component.
    tails=[]
    for s,lab in zip(B,labels):
        length,active=lab[-2:]; tails.append(-s*math.sqrt(length-active)/length)
    return np.array(B),np.array(Bscaled),np.vstack([R,np.array(tails)]),labels

def spectrum(A,reference=None):
    _,s,Vh=np.linalg.svd(A,full_matrices=A.shape[0]<A.shape[1])
    ref=float(s[0]) if reference is None and len(s) else float(reference or 0.)
    ranks=[int(np.count_nonzero(s>max(ref*t,1e-15))) for t in RTOLS]
    return s,Vh,ranks,ref

def normalize(x):
    a=np.max(abs(x)); return x/a if a else x

def selftest():
    E={(w,q):F(3*w+2*q+w*q+q*q,7) for w in range(5) for q in range(8)}
    U=sorted(E); edges=list(eligible_edges(E)); scales=(4,7,30.)
    T,ref=transport_operator(E,edges,U,scales)
    assert max(abs(ref-np.array([roll(E,*e,scales)[0] for e in edges])))<1e-14
    x=np.array([math.sin(i+1) for i in range(len(U))]); h=F(1,10**5)
    plus={k:E[k]+h*F(float(v)) for k,v in zip(U,x)}; minus={k:E[k]-h*F(float(v)) for k,v in zip(U,x)}
    fd=np.array([angle_difference(roll(plus,*e,scales)[0],roll(minus,*e,scales)[0])/(2*float(h)) for e in edges])
    assert np.max(abs(fd-T@x))<1e-10
    g=components(edges); sub=edges[1:-1]; A=T[1:-1]; B,Bs,R,_=split(A,sub,g)
    assert np.max(abs(A.T@A-Bs.T@Bs-R.T@R))<1e-12
    D=matrix([r for k in set(edges)|{(w,q+1) for w,q in edges} for r in stencil(*k)],U)
    assert np.max(abs(T@np.ones(len(U))))<1e-14 and np.max(abs(D@np.ones(len(U))))==0
    print('SELF TEST PASS: analytic frame and finite difference, component redistribution identity, constant-offset control',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent-v1',default='population_geometry_v1');p.add_argument('--parent-v28',default='population_geometry_v28');p.add_argument('--parent-v29',default='population_geometry_v29');p.add_argument('--out-dir',default='population_geometry_v30');p.add_argument('--self-test',action='store_true');p.add_argument('--structure-only',action='store_true');p.add_argument('--matrix-only',action='store_true',help='Preflight: authenticated real operators and ranks, no nonlinear witness replay');a=p.parse_args(); selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    keep28=[FACTORS,'run_report.json','kappa_postselection.csv','kappa_new_postselection.csv'];d28,h28,m28=authenticated(a.parent_v28,FACTORS,keep28)
    keep29=[FLAGS,'run_report.json','exact_witnesses.csv'];d29,h29,m29=authenticated(a.parent_v29,FLAGS,keep29)
    r28=json.loads(d28['run_report.json']);r29=json.loads(d29['run_report.json']);assert r29['parent_manifest']==m28 and r29['source_points_sha256']==r28['source_points_sha256']
    factors=pd.read_csv(io.BytesIO(d28[FACTORS]),dtype={'q_factor':str});cases,U,rows,profiles=operators(factors);US=set(U);P=rows[2]; pp=echelon(P);assert len(U)==272 and len(pp)==96
    tab=pd.read_csv(io.BytesIO(d29[FLAGS]));nominal=tab[tab.energy_scale_factor==1.].sort_values(['W','Q']);edges=[(int(w),int(q)) for w,q in zip(nominal.W,nominal.Q)];assert len(edges)==len(set(edges))==r29['energy_flag_edges']
    local=touched(edges,US);assert set(local)==set(zip(nominal[nominal.local_support].W,nominal[nominal.local_support].Q)) and len(local)==r29['local_flag_edges']
    groups=components(edges);lg=[g for g in groups if set(g)&set(local)]; nodes=sorted(set(local)|{(w,q+1) for w,q in local});D=[restrict(r,US) for k in nodes for r in stencil(*k)]
    ED=[restrict(r,US) for g in lg for k in [g[0],(g[-1][0],g[-1][1]+1)] for r in stencil(*k)]
    # Drop exact zero rows; endpoint rank is an upper bound on the endpoint roll rank.
    D=[r for r in D if r];ED=[r for r in ED if r];pd0=echelon(P+D);ped=echelon(P+ED)
    structural=dict(coordinates=len(U),profile_rank=len(pp),profile_nullity=len(U)-len(pp),frame_gradient_joint_rank=len(pd0),exact_profile_and_frame_nullity=len(U)-len(pd0),endpoint_gradient_joint_rank=len(ped),endpoint_roll_rank_upper_bound=len(ped)-len(pp),nonzero_endpoint_gradient_rows=len(ED),edges=len(edges),local_edges=len(local),components=len(groups),affected_components=len(lg),parent_v28_manifest=m28,parent_v29_manifest=m29,parent_v28_hashes=len(h28),parent_v29_hashes=len(h29))
    (out/'structural_report.json').write_text(json.dumps(structural,indent=2)+'\n');print('STRUCTURE PASS',json.dumps(structural),flush=True)
    if a.structure_only:return
    raw=source(a.parent_v1,'points_all.csv.gz');assert sha(raw)==r29['source_points_sha256']
    data=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status'],dtype={'E':str});data=data[data.Type.eq('Converged')&data.geom_component.eq(4)&data.geom_branch.eq(0)&data.geom_status.eq('eligible')]
    E={(int(r.Winding),int(r.Numberline_Q)):F(r.E) for r in data.itertuples()};assert len(E)==len(data)==15117 and US<=set(E) and list(eligible_edges(E))==edges
    sw=max(w for w,q in E)-min(w for w,q in E);sq=max(q for w,q in E)-min(q for w,q in E);se=float(max(E.values())-min(E.values()));assert np.allclose([sw,sq,se],r29['energy_graph_scales'],rtol=1e-14,atol=0)
    # Independent exact root-only space, not to be conflated with preservation of full profiles.
    L,roots=root_constraints(cases,profiles,E,U);pl=echelon(L); assert len(echelon(P+L))==len(pp)
    spaces={}; basis_info=[]
    for name,C,piv in [('profile',P,pp),('root_only',L,pl)]:
        try: K,hi,lo=null_basis(C,U,len(piv))
        except ValueError as exc:
            if name=='profile':raise
            basis_info.append(dict(space=name,exact_rank=len(piv),status=str(exc)));continue
        spaces[name]=(K,C,piv);basis_info.append(dict(space=name,exact_rank=len(piv),dimension=K.shape[1],status='resolved',smallest_retained=hi,largest_discarded=lo))
    pd.DataFrame(basis_info).to_csv(out/'constraint_bases.csv',index=False)
    # Independent forward mixed W,Q differences on all complete elementary cells touched by U.
    cellkeys=sorted({(w-i,q-j) for w,q in U for i in (0,1) for j in (0,1)})
    mixed=[];mixkeys=[]
    for w,q in cellkeys:
        r={(w+1,q+1):F(1),(w+1,q):F(-1),(w,q+1):F(-1),(w,q):F(1)}
        if set(r)<=set(E):mixed.append(restrict(r,US));mixkeys.append((w,q))
    M=matrix(mixed,U); results=[];spec=[];matrices={};witnesses={};endpoint_rows=[];baseline_checks=[]
    for f in SCALES:
        scales=(sw,sq,se*f);T,ref=transport_operator(E,local,U,scales);B,Bs,R,labels=split(T,local,lg)
        parent=tab[tab.energy_scale_factor==f].set_index(['W','Q']).loc[local].signed_roll_rad.to_numpy(); err=float(np.max(abs(ref-parent)));assert err<1e-12
        assert np.linalg.norm(T.T@T-Bs.T@Bs-R.T@R)<1e-10
        for b,lab in zip(B,labels):
            w,q0,q1,n,active=lab;g0=alpha_and_grad(E,(w,q0),scales,U)[1];g1=alpha_and_grad(E,(w,q1),scales,U)[1];errb=float(np.linalg.norm(b-(g1-g0)));assert errb<1e-12
            endpoint_rows.append(dict(scale=f,W=w,Q_start=q0,Q_end=q1,edges=n,affected_edges=active,endpoint_gradient_norm=float(np.linalg.norm(b)),telescoping_residual=errb))
        baseline_checks.append(dict(scale=f,baseline_max_error=err,redistribution_gram_residual=float(np.linalg.norm(T.T@T-Bs.T@Bs-R.T@R))))
        matrices[f]=(T,B,R)
    # Use one common absolute reference for endpoint/interior rank tests at each scale.
    def analyze(name,K,C,piv,tag,T,B,R,make_witness):
        TK=T@K; BK=B@K; RK=R@K; s,Vh,ranks,ref=spectrum(TK)
        sb,Vb,rb,_=spectrum(BK,ref); sr,Vr,rr,_=spectrum(RK,ref)
        # Endpoint-fixed numerical nullspace; endpoint rank based on relative 1e-10 of transport norm.
        Z=Vb[rb[2]:].T; A=TK@Z; si,Vi,ri,_=spectrum(A,ref)
        for opname,ss,rs in [('roll',s,ranks),('endpoint_total',sb,rb),('redistribution',sr,rr),('roll_inside_endpoint_null',si,ri)]:
            for i,v in enumerate(ss):spec.append(dict(space=name,scale=tag,operator=opname,index=i+1,singular_value=float(v),relative_to_roll_norm=float(v/ref) if ref else 0.))
            for tol,r in zip(RTOLS,rs):
                dom=Z.shape[1] if opname=='roll_inside_endpoint_null' else K.shape[1]
                results.append(dict(space=name,scale=tag,operator=opname,relative_tolerance=tol,absolute_threshold=max(ref*tol,1e-15),domain_dimension=dom,numerical_rank=r,numerical_nullity=dom-r,reference_roll_norm=ref))
        if make_witness:
            seeds={'roll_active':K@Vh[0], 'weakest_roll_response':K@Vh[-1]}
            if Z.shape[1] and ri[2]:seeds['endpoint_null_roll_active']=K@Z@Vi[0]
            if ranks[2]<K.shape[1]:seeds['roll_near_null']=K@Vh[-1]
            # Exact profile/root constraints enforced after rationalizing free coordinates.
            for label,v in seeds.items():witnesses[name+'__'+label]=(exact_kernel(v,piv,U),C)
    mixed_summary=[]
    for name,(K,C,piv) in spaces.items():
        pm=echelon(C+mixed); mixed_summary.append(dict(space=name,exact_constraint_rank=len(piv),exact_mixed_rank_restricted=len(pm)-len(piv),exact_joint_nullity=len(U)-len(pm)))
        for f,(T,B,R) in matrices.items():analyze(name,K,C,piv,str(f),T,B,R,f==1.)
        T,B,R=[np.vstack([matrices[f][i] for f in SCALES]) for i in range(3)];analyze(name,K,C,piv,'stacked',T,B,R,False)
    if 'root_only' in spaces:
        K=spaces['root_only'][0]; KP=spaces['profile'][0]; extra=K-KP@(KP.T@K); uu,ss,_=np.linalg.svd(extra,full_matrices=False); d=len(pp)-len(pl); assert np.count_nonzero(ss>1e-8)==d
        if d:
            A=uu[:,:d]; _,_,v=np.linalg.svd(matrices[1.][0]@A,full_matrices=False); x=exact_kernel(A@v[0],pl,U); assert any(dot(r,x)!=0 for r in P); witnesses['root_only__profile_active_extra']=(x,L)
    if len(pd0)<len(U):
        K,_,_=null_basis(P+D,U,len(pd0));witnesses['exact_profile_frame_silent']=(exact_kernel(K[:,0],pd0,U),P+D)
    # Exact endpoint-frame fixed witness, stronger than numerical endpoint-roll nullity.
    if len(ped)<len(U):
        K,_,_=null_basis(P+ED,U,len(ped));T=matrices[1.][0];s,Vh,r,ref=spectrum(T@K)
        if r[2]:witnesses['exact_profile_endpoint_frame_fixed_roll_active']=(exact_kernel(K@Vh[0],ped,U),P+ED)
    pd.DataFrame(mixed_summary).to_csv(out/'mixed_geometry_rank.csv',index=False)
    for filename,records in [('rank_sweep',results),('singular_values',spec),('component_endpoint_geometry',endpoint_rows),('parent_roll_reproduction',baseline_checks)]:pd.DataFrame(records).to_csv(out/(filename+'.csv'),index=False)
    np.savez_compressed(out/'operators.npz',coordinates=np.array(U),local_edges=np.array(local),mixed_cells=np.array(mixkeys),P=matrix(P,U),L=matrix(L,U),D=matrix(D,U),M=M,**{f'{n}_{i}':matrices[f][j] for i,f in enumerate(SCALES) for j,n in enumerate(('T','B','R'))},**{f'K_{n}':v[0] for n,v in spaces.items()})
    for x,C in witnesses.values():assert all(dot(r,x)==0 for r in C) and all(dot(r,x)==0 for r in L)
    if a.matrix_only:
        print('MATRIX PREFLIGHT PASS',json.dumps({'root_only_rank':len(pl),'root_only_nullity':len(U)-len(pl),'spaces':list(spaces),'central_and_stacked_roll_ranks':[r for r in results if r['operator']=='roll' and r['relative_tolerance']==1e-10 and r['scale'] in ('1.0','stacked')]}),flush=True)
        return
    wr=[];replay=[];response=[];edge_response=[]
    # Reuse the archived v29 exact profile-null witness as a regression check.
    wt=pd.read_csv(io.BytesIO(d29['exact_witnesses.csv']),dtype={'direction_exact':str})
    for n,g in wt.groupby('witness'):
        if n.startswith('profile_null__'):witnesses['v29__'+n]=({(int(r.W),int(r.Q)):F(r.direction_exact) for r in g.itertuples()},P)
    replay_base={f:np.array([roll(E,*e,(sw,sq,se*f))[0] for e in local]) for f in SCALES}
    for name,(x,C) in witnesses.items():
        assert all(dot(r,x)==0 for r in C); v=np.array([float(x[k]) for k in U]); profile_exact=all(dot(r,x)==0 for r in P); root_exact=all(dot(r,x)==0 for r in L); frame_exact=all(dot(r,x)==0 for r in D);end_exact=all(dot(r,x)==0 for r in ED)
        assert root_exact
        for k in U:wr.append(dict(witness=name,W=k[0],Q=k[1],direction_exact=str(x[k]),profile_exact=profile_exact,root_constraint_exact=root_exact,frame_gradient_exact=frame_exact,endpoint_gradient_exact=end_exact))
        for amp in AMPS:
            # Signed two-sided replay; root cell failures remain visible, never silently dropped.
            perturb={sgn:{**E,**{k:E[k]+sgn*amp*x[k] for k in U}} for sgn in (-1,1)}
            for sgn,ep in perturb.items():
                for key,(cell,_) in cases.items():
                    rec=dict(witness=name,amplitude=float(amp),sign=sgn,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3]);old=roots[key]
                    try:
                        new=exact_case(*key,cell,ep,'raw');shift=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];assert not any(shift);rec.update(valid=True,all_nine_roots_exact=True,beta_change_exact=str(new['beta']-old['beta']))
                    except (ValueError,ZeroDivisionError) as exc:rec.update(valid=False,reason=str(exc),all_nine_roots_exact=False)
                    replay.append(rec)
            for f,(T,B,R) in matrices.items():
                scales=(sw,sq,se*f);base=replay_base[f]; rp={sgn:np.array([angle_difference(roll(ep,*e,scales)[0],r) for e,r in zip(local,base)]) for sgn,ep in perturb.items()};fd=(rp[1]-rp[-1])/(2*float(amp));pred=T@v;err=fd-pred;Bp,_,_,labs=split(rp[1][:,None],local,lg)
                response.append(dict(witness=name,scale=f,amplitude=float(amp),predicted_roll_l2=float(np.linalg.norm(pred)),centered_fd_l2=float(np.linalg.norm(fd)),fd_error_l2=float(np.linalg.norm(err)),relative_fd_error=float(np.linalg.norm(err)/np.linalg.norm(pred)) if np.linalg.norm(pred)>1e-15 else None,endpoint_total_plus_l2=float(np.linalg.norm(Bp)),predicted_endpoint_l2=float(np.linalg.norm(B@v)),redistribution_derivative_l2=float(np.linalg.norm(R@v)),mixed_difference_derivative_l2=float(np.linalg.norm(M@v)),even_response_l2=float(np.linalg.norm((rp[1]+rp[-1])/2))))
                for e,d1,d2,df,pr in zip(local,rp[1],rp[-1],fd,pred):edge_response.append(dict(witness=name,scale=f,amplitude=float(amp),W=e[0],Q=e[1],delta_plus=d1,delta_minus=d2,centered_derivative=df,predicted_derivative=pr))
    for filename,records in [('exact_witnesses',wr),('root_replay',replay),('witness_transport_summary',response),('witness_edge_response',edge_response)]:pd.DataFrame(records).to_csv(out/(filename+'.csv'),index=False)
    for name in keep28[-2:]:(out/name).write_bytes(d28[name])
    report={**structural,'classification':'NUMERICAL_DIAGNOSTIC_ONLY','source_points_sha256':sha(raw),'root_only_exact_rank':len(pl),'root_only_exact_nullity':len(U)-len(pl),'resolved_spaces':list(spaces),'witnesses':len(witnesses),'root_replays':len(replay),'valid_root_replays':sum(r['valid'] for r in replay),'mixed_cells':len(mixed),'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'limitations':['Q is not time; energy graph proxy is metric-dependent, not a physical torsion.','Ranks of roll operators are numerical tolerance sweeps; exact ranks only for rational constraints.','Exact root preservation is conditional on valid inherited affine cells and nonzero slopes. Root-only may change profiles and beta.','Exact frame-gradient silence is sufficient, not necessary, for finite roll invariance.','Endpoint cancellation is telescopic on contiguous fixed-W components. No bridge across gaps.','Energy perturbations are not certified solver-admissible; Euclidean coordinate norm.','Stacked scales are a sensitivity control, not three independent physical observables.']}
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
