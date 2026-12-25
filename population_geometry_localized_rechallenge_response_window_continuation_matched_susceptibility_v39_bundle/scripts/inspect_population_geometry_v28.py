#!/usr/bin/env python3
"""Exact structured energy probes and joint fixed-cell cancellation."""
import argparse, io, json, math, sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
from energy_reference_v27 import source,slope_coeff,exact_case,sign,total

def dot(c,x): return total(v*x.get(k,F(0)) for k,v in c.items())
def norm1(c): return total(abs(v) for v in c.values())
def order(v):
    if len(set(v))!=len(v):return None
    return tuple(sorted(range(len(v)),key=lambda i:v[i]))
def rank_exact(rows):
    a=[list(r) for r in rows]; r=0
    for j in range(len(a[0])):
        p=next((k for k in range(r,len(a)) if a[k][j]),None)
        if p is None: continue
        a[r],a[p]=a[p],a[r]; u=a[r][j]; a[r]=[v/u for v in a[r]]
        for k in range(r+1,len(a)):
            if a[k][j]:
                u=a[k][j]; a[k]=[v-u*w for v,w in zip(a[k],a[r])]
        r+=1
        if r==len(a): break
    return r

def joint_zero(c,d,n,m):
    """Exact 2D zonotope gauge, dual facet and attaining primal."""
    cols={k:(c.get(k,F(0)),d.get(k,F(0))) for k in sorted(set(c)|set(d))}; target=(-n,-m)
    normals={(-y,x) for x,y in cols.values() if x or y}; candidates=[]
    for p,q in normals:
        den=total(abs(p*x+q*y) for x,y in cols.values())
        if den:candidates.append((abs(p*target[0]+q*target[1])/den,p,q))
    rad,p,q=max(candidates)
    if p*target[0]+q*target[1]<0:p,q=-p,-q
    z={k:rad*sign(p*x+q*y) for k,(x,y) in cols.items() if p*x+q*y}
    free=[k for k,(x,y) in cols.items() if not p*x+q*y]; axis=0 if any(cols[k][0] for k in free) else 1
    rem=target[axis]-total(cols[k][axis]*v for k,v in z.items()); cap=total(abs(cols[k][axis]) for k in free)
    if cap:
        assert abs(rem)<=rad*cap
        for k in free:z[k]=rem/cap*sign(cols[k][axis])
    else:assert rem==0
    assert dot(c,z)==-n and dot(d,z)==-m and max(map(abs,z.values()))==rad
    return rad,z,(p,q)

def common_cross(cs,ns):
    direction={}; conflicts=set()
    for c,n in zip(cs,ns):
        for k,v in c.items():
            s=-sign(n)*sign(v)
            if k in direction and direction[k]!=s:conflicts.add(k)
            direction[k]=s
    if conflicts:return None,None,len(conflicts)
    r=max(abs(n)/norm1(c) for c,n in zip(cs,ns)); z={k:r*F(101,100)*s for k,s in direction.items()}
    assert all(sign(n)*(n+dot(c,z))<0 for c,n in zip(cs,ns))
    return r,z,0

def metrics(key,cell,E,nom,delta):
    pert=E.copy();pert.update({k:E[k]+v for k,v in delta.items() if v})
    try:
        r=exact_case(*key,cell,pert,'raw')
        return dict(local_cell=True,original_order=order(r['pair'])==order(nom['pair']),projected_order=order(r['projected'])==order(nom['projected']),original_to_projected_order=order(r['pair'])==order(r['projected']),beta_after=float(r['beta']),beta_sign=sign(r['beta']),pair_shift=max(float(abs(x-y)) for x,y in zip(r['pair'],nom['pair'])),projected_shift=max(float(abs(x-y)) for x,y in zip(r['projected'],nom['projected'])),collective_shift=float(abs(r['root']-nom['root'])))
    except (ValueError,ZeroDivisionError) as e:return dict(local_cell=False,original_order=False,projected_order=False,original_to_projected_order=False,reason=str(e))

def selftest():
    c={0:F(1),1:F(1)};d={0:F(1),1:F(2)}
    r,z,_=joint_zero(c,d,F(1),F(1));assert r==1 and dot(c,z)==dot(d,z)==-1
    r,z,k=common_cross([c,d],[F(1),F(1)]);assert r==F(1,2) and k==0
    print('SELF TEST PASS: joint equality and crossing distinct; exact primal/dual witness',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v1',default='population_geometry_v1');p.add_argument('--parent-v27',default='population_geometry_v27');p.add_argument('--out-dir',default='population_geometry_v28');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    keep=['raw_energy_coefficients.csv','raw_energy_sign_margin.csv','run_report.json','kappa_postselection.csv','kappa_new_postselection.csv'];b,hashes,manifest=authenticated(a.parent_v27,keep[0],keep);report=json.loads(b['run_report.json']);raw=source(a.parent_v1,'points_all.csv.gz');assert sha(raw)==report['source_points_sha256']
    C=pd.read_csv(io.BytesIO(b[keep[0]]),dtype={'energy_decimal':str,'coefficient':str});M=csv(b[keep[1]]); fields=['W_lo','W_hi','q_stride','method']
    D=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status'],dtype={'E':str});D=D[D.Type.eq('Converged')&D.geom_component.eq(4)&D.geom_branch.eq(0)&D.geom_status.eq('eligible')];assert len(D)==15117
    E={(int(r.Winding),int(r.Numberline_Q)):F(r.E) for r in D.itertuples()}; assert len(E)==len(D)
    cs={};ns={};cells={};nom={};factors=[];mom=[];structured=[];fourier=[];witness=[];joint=[];directions=[];local=[];qvs={}
    wvec=[1,-6,14,-14,0,14,-14,6,-1]; keys_all=set()
    for key,g in C.groupby(fields,sort=True):
        lo,hi,h,method=key;key=(int(lo),int(hi),int(h),method);lo,hi,h,method=key
        c={(int(r.W),int(r.Q)):F(r.coefficient) for r in g.itertuples()};assert all(E[(int(r.W),int(r.Q))]==F(r.energy_decimal) for r in g.itertuples());cell=int(M[(M.W_lo==lo)&(M.W_hi==hi)&(M.q_stride==h)&(M.method==method)].iloc[0].cell)
        assert c==slope_coeff(lo,hi,cell,h,method);n=dot(c,E);cs[key]=c;ns[key]=n;cells[key]=cell;nom[key]=exact_case(*key,cell,E,'raw');assert n==total(w*s for w,s in zip((-5,9,-5,1),nom[key]['s']));keys_all.update(c)
        qvec={q:c.get((lo,q),F(0)) for _,q in c};qvs[key]=qvec;assert all(c.get((w,q),F(0))==wvec[w-lo]*v for w in range(lo,hi+1) for q,v in qvec.items())
        assert rank_exact([[c.get((w,q),F(0)) for q in sorted(qvec)] for w in range(lo,hi+1)])==1
        for q,v in sorted(qvec.items()):factors.append(dict(zip(fields,key),Q=q,q_factor=str(v)))
        for axis,weights,mid in [('W',dict(zip(range(lo,hi+1),map(F,wvec))),F(lo+hi,2)),('Q',qvec,F(2*cell+1,2))]:
            for k in range(10):mom.append(dict(zip(fields,key),axis=axis,degree=k,moment=str(total(v*(x-mid)**k for x,v in weights.items()))))
    # Richardson dependencies are exact on the shared cell.
    for h in range(1,5):
        ra,rb,rc=cs[(8,16,h,'five_point')],cs[(8,16,h,'three_point')],cs[(8,16,2*h,'three_point')]
        assert all(ra.get(k,0)==F(4,3)*rb.get(k,0)-F(1,3)*rc.get(k,0) for k in set(ra)|set(rb)|set(rc))
    union=sorted(keys_all);rank=rank_exact([[c.get(k,F(0)) for k in union] for c in cs.values()]);mid=12;qmid=F(1101,2);qspan=max(abs(q-qmid) for _,q in union)
    # Shared fields, normalized over the union of active coordinates.
    patterns={}
    for k in [0,1,2,3,4,5,6,8]:patterns[f'W_power_{k}_times_Q3']=lambda w,q,k=k:F(w-mid,4)**k*((q-qmid)/qspan)**3
    for k in [0,1,2,4]:patterns[f'W7_times_Q_power_{k}']=lambda w,q,k=k:F(w-mid,4)**7*((q-qmid)/qspan)**k
    patterns.update(W_Nyquist_Q3=lambda w,q:(-1)**w*((q-qmid)/qspan)**3,W7_Q_Nyquist=lambda w,q:F(w-mid,4)**7*(-1)**q,checkerboard=lambda w,q:F((-1)**(w+q)),constant=lambda w,q:F(1),W7_Q3=lambda w,q:F(w-mid,4)**7*((q-qmid)/qspan)**3)
    probes={}
    for name,fn in patterns.items():
        z={x:fn(*x) for x in union};amp=max(map(abs,z.values()));z={k:v/amp for k,v in z.items()} if amp else z;probes[name]=z
        for key,c in cs.items():
            response=dot(c,z);radius=abs(ns[key]/response) if response else None
            structured.append(dict(zip(fields,key),pattern=name,exact_response=str(response),annihilated=response==0,efficiency=float(abs(response)/norm1(c)),conditional_radius=float(radius) if radius is not None else math.nan))
    # Complex plane-wave transfer; separability makes the sweep lightweight.
    grid=np.linspace(0,.5,33);wf=abs(np.exp(2j*np.pi*np.outer(grid,np.arange(-4,5)))@np.array(wvec))/sum(map(abs,wvec))
    for key,qv in qvs.items():
        qf=abs(np.exp(2j*np.pi*np.outer(grid,np.array(list(qv))-float(qmid)))@np.array([float(v) for v in qv.values()]))/float(norm1(qv))
        for i,fw in enumerate(grid):
            for j,fq in enumerate(grid):fourier.append(dict(zip(fields,key),cycles_W=fw,cycles_Q=fq,efficiency=wf[i]*qf[j]))
    focus=[k for k in cs if k[2] in (4,7)]
    def save(group,label,ks,delta):
        for j,v in sorted(delta.items()):directions.append(dict(group=group,witness=label,W=j[0],Q=j[1],delta_exact=str(v)))
        for k in ks:
            nn=ns[k]+dot(cs[k],delta);witness.append(dict(zip(fields,k),group=group,witness=label,radius=float(max(map(abs,delta.values()))),numerator_after_exact=str(nn),numerator_sign=sign(nn),numerator_flip=sign(nn)==-sign(ns[k]),**metrics(k,cells[k],E,nom[k],delta)))
    for method in ['three_point','five_point']:
        ks=sorted(k for k in focus if k[3]==method);k,l=ks;c,d=cs[k],cs[l];n,m=ns[k],ns[l];rad,z,normal=joint_zero(c,d,n,m);cr,cz,conf=common_cross([c,d],[n,m]);assert conf==0
        joint.append(dict(method=method,radius_h4=float(abs(n)/norm1(c)),radius_h7=float(abs(m)/norm1(d)),joint_equality_radius=float(rad),joint_equality_exact=str(rad),joint_crossing_radius=float(cr),equality_over_crossing=float(rad/cr),dual_normal_1=str(normal[0]),dual_normal_2=str(normal[1]),shared=len(set(c)&set(d)),union=len(set(c)|set(d))))
        save(method,'exact_joint_zero',ks,z);save(method,'joint_zero_scaled_101',ks,{j:v*F(101,100) for j,v in z.items()});save(method,'common_cross_101',ks,cz)
    rad,z,conf=common_cross([cs[k] for k in focus],[ns[k] for k in focus])
    if z is not None:save('all_four','common_cross_101',focus,z)
    # Same finite support as the coefficient union; local roots may still move on null probes.
    for name in ['constant','W_power_1_times_Q3','W_power_6_times_Q3','W_Nyquist_Q3','W7_Q3','W7_Q_Nyquist']:
        for radius in [F(1,10**12),F(1,10**10),F(1,10**8)]:
            delta={k:v*radius for k,v in probes[name].items()}
            for k in focus:
                change=dot(cs[k],delta);local.append(dict(zip(fields,k),pattern=name,radius=float(radius),numerator_change_exact=str(change),numerator_unchanged=change==0,**metrics(k,cells[k],E,nom[k],delta)))
    outputs={'separable_q_factors':factors,'exact_moments':mom,'structured_response':structured,'fourier_response':fourier,'joint_geometry':joint,'joint_witness_replay':witness,'joint_witness_deltas':directions,'structured_local_replay':local}
    for name,rows in outputs.items():pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    for name in keep[-2:]:(out/name).write_bytes(b[name])
    W=pd.DataFrame(witness);L=pd.DataFrame(local);S=pd.DataFrame(structured)
    result=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifest=manifest,parent_hashes_verified=len(hashes),source_points_sha256=sha(raw),operators=len(cs),union_coordinates=len(union),operator_rank=rank,richardson_dependencies=4,nullity=len(union)-rank,separable_identities=len(cs),structured_tests=len(S),exact_annihilations=int(S.annihilated.sum()),fourier_tests=len(fourier),joint_witness_tests=len(W),joint_local_cell_preserved=int(W.local_cell.sum()),joint_original_order_preserved=int(W.original_order.sum()),joint_projected_order_preserved=int(W.projected_order.sum()),all_four_conflicting_coordinates=conf,all_four_crossing_radius=float(rad) if rad is not None else None,structured_local_tests=len(L),structured_local_cell_preserved=int(L.local_cell.sum()),structured_original_order_preserved=int(L.original_order.sum()),structured_projected_order_preserved=int(L.projected_order.sum()),python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Fixed-cell direct projector at W8-W16 only; correlated operators, no normalized-projector energy bound','Exact arithmetic on archived decimal strings, not solver precision','Joint equality certificate uses two-dimensional zonotope dual support and attaining primal; simultaneous crossing is distinct from equality','Perturbations restricted to union of nonzero coefficient coordinates; nullity concerns only these numerators, not all original data or global roots','Plane-wave efficiencies are floating diagnostics; polynomial and parity responses are exact','Local root/order tests are not global uniqueness or solver admissibility; failures retained','No physical time, new solver runs, or statistical independence; kappa unchanged'])
    (out/'run_report.json').write_text(json.dumps(result,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(result,indent=2));print(pd.DataFrame(joint).to_string(index=False));print(W[['group','witness','q_stride','method','local_cell','original_order','projected_order','numerator_sign','beta_sign']].to_string(index=False))
if __name__=='__main__':main()
