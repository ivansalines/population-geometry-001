#!/usr/bin/env python3
"""Nested exact energy kernels, local root response and energy-graph frame transport."""
import argparse, io, json, math, sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd
from parent_reference import authenticated, sha
from energy_reference_v27 import source, pcoeff, slope_coeff, exact_case, total, W


def combine(a,b,scale=F(1)):
    c=a.copy()
    for k,v in b.items():
        c[k]=c.get(k,F(0))+scale*v
        if not c[k]: del c[k]
    return c

def dot(c,x): return total(v*x.get(k,F(0)) for k,v in c.items())

def echelon(rows):
    """Sparse exact row echelon; ascending pivots and normalized pivot entries."""
    piv={}
    for row in rows:
        a=row.copy()
        for k,r in sorted(piv.items()):
            if k in a: a=combine(a,r,-a[k])
        if a:
            k=min(a); d=a[k]; piv[k]={j:v/d for j,v in a.items()}
    return dict(sorted(piv.items()))

def exact_kernel(v,piv,union):
    # Rationalize free coordinates; solve pivot coordinates exactly.
    x={k:F(float(t)).limit_denominator(10**9) for k,t in zip(union,v) if k not in piv}
    for k,r in reversed(list(piv.items())): x[k]=-dot(r,x)
    amp=max(map(abs,x.values()))
    if not amp: raise ValueError('Zero witness')
    return {k:x.get(k,F(0))/amp for k in union}

def matrix(rows,union): return np.array([[float(r.get(k,0)) for k in union] for r in rows])

def basis(rows,union,rank):
    a=matrix(rows,union); a=a/np.linalg.norm(a,axis=1)[:,None]
    _,s,V=np.linalg.svd(a,full_matrices=False)
    if rank and s[rank-1]<1e-10: raise ValueError('Numerical row basis ill-conditioned')
    if rank<len(s) and s[rank]>1e-10: raise ValueError('Numerical/exact rank mismatch')
    return V[:rank].T,s

def operators(factors):
    cases={}; union=set()
    for key,g in factors.groupby(['W_lo','W_hi','q_stride','method'],sort=True):
        lo,hi,h,m=key; key=(int(lo),int(hi),int(h),m)
        qv={int(r.Q):F(r.q_factor) for r in g.itertuples()}; cell=(min(qv)+max(qv)-1)//2
        n=slope_coeff(*key[:2],cell,*key[2:]); wv=[1,-6,14,-14,0,14,-14,6,-1]
        expected={(w,q):F(wv[w-lo])*v for w in range(lo,hi+1) for q,v in qv.items() if wv[w-lo]*v}
        assert n==expected
        union.update(n); cases[key]=(cell,n)
    union=sorted(union); U=set(union); rows=[[],[],[]]; profiles={}
    for key,(cell,n) in cases.items():
        lo,hi,h,m=key
        y=[pcoeff(lo,hi,i,cell,h,m) for i in range(4)]
        z=[pcoeff(lo,hi,i,cell+1,h,m) for i in range(4)]
        s=[combine(b,a,-1) for a,b in zip(y,z)]
        profiles[key]=(y,s)
        restrict=lambda r:{k:v for k,v in r.items() if k in U}
        rows[0].append(n); rows[1].extend(map(restrict,s)); rows[2].extend(map(restrict,y+s))
    return cases,union,rows,profiles

def root_jac(key,cell,E,profiles,union):
    y,s=profiles[key]; Y=[dot(r,E) for r in y]; S=[dot(r,E) for r in s]
    M=matrix(y,union); L=matrix(s,union); Y=np.array(list(map(float,Y))); S=np.array(list(map(float,S)))
    K=np.outer(W,W)/132.; H=np.eye(4)-K
    def jac(a,b,A,B): return -A/b[:,None]+(a/b**2)[:,None]*B
    return np.vstack([jac(np.array([Y.sum()]),np.array([S.sum()]),M.sum(0)[None,:],L.sum(0)[None,:]),jac(Y,S,M,L),jac(H@Y,H@S,H@M,H@L)])

def normalized(v):
    n=np.linalg.norm(v)
    if n==0: raise ValueError('Degenerate frame')
    return v/n

def transport(t,u):
    # Minimal proper rotation carrying tangent t to u.
    v=np.cross(t,u); c=float(t@u)
    if c<=-1+1e-12: raise ValueError('Antipodal tangent')
    V=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    return np.eye(3)+V+V@V/(1+c)

def frame(E,w,q,scales):
    sw,sq,se=scales
    # Subtract exact energies before conversion, avoiding a large common offset.
    dq=float(E[w,q+1]-E[w,q-1])/2/se; dw=float(E[w+1,q]-E[w-1,q])/2/se
    t=normalized(np.array([0.,1/sq,dq])); v=np.array([1/sw,0.,dw]); b=normalized(v-t*(t@v)); return t,b

def roll(E,w,q,scales):
    t,b=frame(E,w,q,scales); u,d=frame(E,w,q+1,scales); p=transport(t,u)@b
    return math.atan2(float(u@np.cross(p,d)),float(p@d)),math.atan2(float(np.linalg.norm(np.cross(t,u))),float(t@u))

def eligible_edges(E):
    for w,q in sorted(E):
        if all(k in E for k in [(w,q-1),(w,q+1),(w,q+2),(w-1,q),(w+1,q),(w-1,q+1),(w+1,q+1)]): yield w,q

def angle_difference(a,b): return math.atan2(math.sin(a-b),math.cos(a-b))

def selftest():
    A=[{(0,0):F(1),(0,1):F(1)}]; U=[(0,0),(0,1),(0,2)]
    x=exact_kernel([1.,-1.,.4],echelon(A),U); assert dot(A[0],x)==0 and max(map(abs,x.values()))==1
    E={(w,q):F(2*w+3*q) for w in range(5) for q in range(6)}
    assert all(abs(roll(E,w,q,(4,5,20))[0])<1e-14 for w,q in eligible_edges(E))
    E={(w,q):F(w*q) for w in range(5) for q in range(6)}
    assert abs(roll(E,2,2,(4,5,20))[0])>1e-4
    print('SELF TEST PASS: exact kernel, planar zero roll, mixed energy surface nonzero roll',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent-v1',default='population_geometry_v1'); p.add_argument('--parent-v28',default='population_geometry_v28'); p.add_argument('--out-dir',default='population_geometry_v29'); p.add_argument('--self-test',action='store_true'); p.add_argument('--structure-only',action='store_true'); a=p.parse_args(); selftest()
    if a.self_test:return
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    keep=['separable_q_factors.csv','run_report.json','kappa_postselection.csv','kappa_new_postselection.csv']; b,hashes,manifest=authenticated(a.parent_v28,keep[0],keep); report=json.loads(b['run_report.json']); factors=pd.read_csv(io.BytesIO(b[keep[0]]),dtype={'q_factor':str})
    cases,U,rows,profiles=operators(factors); P=[echelon(r) for r in rows]; ranks=list(map(len,P)); assert len(U)==report['union_coordinates'] and ranks[0]==report['operator_rank']
    assert len(echelon(rows[0]+rows[1]))==ranks[1] and len(echelon(rows[1]+rows[2]))==ranks[2]
    bases=[basis(r,U,k)[0] for r,k in zip(rows,ranks)]; n=len(U); I=np.eye(n); R=[B@B.T for B in bases]
    strata=[R[1]-R[0],R[2]-R[1],I-R[2]]; names=['numerator_null_slope_active','slope_null_profile_active','profile_null']; dims=[ranks[1]-ranks[0],ranks[2]-ranks[1],n-ranks[2]]
    structure=[]
    for j in range(3):
        Z=strata[j]; err=float(np.linalg.norm(Z@Z-Z)); assert err<1e-7
        structure.append(dict(stratum=names[j],dimension=dims[j],projector_idempotence_error=err,trace=float(np.trace(Z)),kernel_dimension=n-ranks[j],exact_rank=ranks[j]))
    print('STRUCTURE PASS',n,ranks,dims,flush=True)
    pd.DataFrame(structure).to_csv(out/'nested_geometry.csv',index=False)
    if a.structure_only:return
    raw=source(a.parent_v1,'points_all.csv.gz'); assert sha(raw)==report['source_points_sha256']
    D=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status'],dtype={'E':str}); D=D[D.Type.eq('Converged')&D.geom_component.eq(4)&D.geom_branch.eq(0)&D.geom_status.eq('eligible')]; assert len(D)==15117
    E={(int(r.Winding),int(r.Numberline_Q)):F(r.E) for r in D.itertuples()}; assert len(E)==len(D) and set(U)<=set(E)
    # Verify all archived roots and compute analytic first-order response.
    nom={k:exact_case(*k,c,E,'raw') for k,(c,_) in cases.items()}; Js={k:root_jac(k,c,E,profiles,U) for k,(c,_) in cases.items()}; J=np.vstack(list(Js.values())); focus=[k for k in cases if k[2] in (4,7)]
    sv=[]; replay=[]; witnesses=[]; dirs={}; flags=[]; changes=[]; jnorm=float(np.linalg.norm(J,2))
    for j,Z in enumerate(strata):
        H=J@Z; _,s,V=np.linalg.svd(H,full_matrices=False)
        for i,v in enumerate(s):sv.append(dict(stratum=names[j],index=i+1,singular_value_Q_per_energy_l2=float(v),relative_to_full_jacobian=float(v/jnorm)))
        # Profile-null layer has zero root Jacobian by construction; choose a mixed-energy probe instead.
        seeds={'root_response':Z@V[0]} if j<2 else {}
        # Centered local mixed difference is a geometric probe, not a physical torque.
        mix={(11,551):F(1),(11,550):F(-1),(10,551):F(-1),(10,550):F(1)}
        mv=Z@matrix([mix],U)[0]
        if np.linalg.norm(mv)>1e-10:seeds['mixed_energy']=mv
        if not seeds:seeds['deterministic']=Z@np.sin(np.arange(n)+1.)
        for label,v in seeds.items():
            x=exact_kernel(v,P[j],U); assert all(dot(r,x)==0 for r in rows[j]); direction=np.array([float(x[k]) for k in U]); residual=float(np.linalg.norm(Z@direction-direction)/np.linalg.norm(direction)); assert residual<1e-5
            ident=names[j]+'__'+label; dirs[ident]=x
            active=[sum(dot(r,x)!=0 for r in rr) for rr in rows]
            for k,val in x.items(): witnesses.append(dict(witness=ident,W=k[0],Q=k[1],direction_exact=str(val),stratum_residual=residual,nonzero_numerators=active[0],nonzero_slopes=active[1],nonzero_profile_rows=active[2]))
            for amp in [F(1,10**12),F(1,10**10),F(1,10**8)]:
                pert=E.copy(); pert.update({k:E[k]+amp*val for k,val in x.items()})
                for k,(cell,cn) in cases.items():
                    rec=dict(W_lo=k[0],W_hi=k[1],q_stride=k[2],method=k[3],witness=ident,amplitude=float(amp),numerator_change_exact=str(amp*dot(cn,x)))
                    old=nom[k]; pred=Js[k]@direction*float(amp)
                    try:
                        new=exact_case(*k,cell,pert,'raw'); shift=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])]; df=np.array(list(map(float,shift)))
                        if j==2:assert not any(shift)
                        order=lambda z:tuple(sorted(range(4),key=lambda i:z[i]))
                        rec.update(cell_preserved=True,original_order=order(new['pair'])==order(old['pair']),projected_order=order(new['projected'])==order(old['projected']),collective_shift_Q=df[0],max_pair_shift_Q=float(max(abs(df[1:5]))),max_projected_shift_Q=float(max(abs(df[5:]))),linear_prediction_error_Q=float(max(abs(df-pred))),all_roots_unchanged=not any(shift),beta_change_exact=str(new['beta']-old['beta']))
                        for i,d in enumerate(shift):rec['shift_'+str(i)+'_exact']=str(d)
                    except (ValueError,ZeroDivisionError) as exc:rec.update(cell_preserved=False,reason=str(exc))
                    replay.append(rec)
    # Geometry of the archived energy graph on contiguous eligible converged points.
    sw=max(w for w,q in E)-min(w for w,q in E); sq=max(q for w,q in E)-min(q for w,q in E); se=float(max(E.values())-min(E.values())); assert min(sw,sq,se)>0
    edges=list(eligible_edges(E)); US=set(U)
    local=[(w,q) for w,q in edges if any(k in US for k in [(w,q-1),(w,q+1),(w,q),(w,q+2),(w-1,q),(w+1,q),(w-1,q+1),(w+1,q+1)])]
    setlocal=set(local)
    for f in [.5,1.,2.]:
        scales=(sw,sq,se*f); ref={}
        for w,q in edges:
            r,t=roll(E,w,q,scales); ref[w,q]=r; flags.append(dict(W=w,Q=q,energy_scale_factor=f,signed_roll_rad=r,tangent_turn_rad=t,local_support=(w,q) in setlocal))
        for ident,x in dirs.items():
            for amp in [F(1,10**12),F(1,10**10),F(1,10**8)]:
                pert=E.copy();pert.update({k:E[k]+amp*v for k,v in x.items()})
                for w,q in local:
                    r,t=roll(pert,w,q,scales); changes.append(dict(W=w,Q=q,energy_scale_factor=f,witness=ident,amplitude=float(amp),baseline_roll_rad=ref[w,q],perturbed_roll_rad=r,delta_roll_rad=angle_difference(r,ref[w,q])))
    for name,data in [('root_singular_values',sv),('root_replay',replay),('exact_witnesses',witnesses),('energy_flag_transport',flags),('energy_flag_perturbed_transport',changes)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    Ftab=pd.DataFrame(flags); Ctab=pd.DataFrame(changes)
    Ftab.groupby(['energy_scale_factor','W']).agg(edges=('signed_roll_rad','size'),mean_signed_roll=('signed_roll_rad','mean'),mean_absolute_roll=('signed_roll_rad',lambda x:abs(x).mean()),max_absolute_roll=('signed_roll_rad',lambda x:abs(x).max()),positive_roll_fraction=('signed_roll_rad',lambda x:(x>0).mean()),mean_tangent_turn=('tangent_turn_rad','mean')).reset_index().to_csv(out/'energy_flag_by_winding.csv',index=False)
    Ctab.groupby(['energy_scale_factor','witness','amplitude']).agg(edges=('delta_roll_rad','size'),rms_delta_roll=('delta_roll_rad',lambda x:float(np.sqrt(np.mean(x*x)))),max_absolute_delta_roll=('delta_roll_rad',lambda x:abs(x).max()),mean_signed_delta_roll=('delta_roll_rad','mean')).reset_index().to_csv(out/'energy_flag_response_summary.csv',index=False)
    for name in keep[-2:]:(out/name).write_bytes(b[name])
    result=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifest=manifest,parent_hashes_verified=len(hashes),source_points_sha256=sha(raw),coordinates=n,exact_ranks=ranks,stratum_dimensions=dims,witnesses=len(dirs),root_replays=len(replay),valid_root_replays=sum(r['cell_preserved'] for r in replay),energy_flag_edges=len(edges),local_flag_edges=len(local),full_root_jacobian_spectral_norm=jnorm,energy_graph_scales=[sw,sq,se],python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Raw fixed-cell local root geometry; no global or solver-admissibility certificate','Orthogonal strata and sensitivities use Euclidean coordinate metric; witnesses are exact kernel but approximately in the selected orthogonal stratum','Energy flag is explicitly a graph-frame proxy in scaled W,Q,E space, not assumed identical to historical plotted flag or physical torsion; Q is not time','Signed roll is metric and orientation dependent; three energy scales tested; small differences may reach floating resolution','No bridge across missing nodes; branch/component/eligibility restricted; kappa unchanged'])
    (out/'run_report.json').write_text(json.dumps(result,indent=2)+'\n'); (out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt')); print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
