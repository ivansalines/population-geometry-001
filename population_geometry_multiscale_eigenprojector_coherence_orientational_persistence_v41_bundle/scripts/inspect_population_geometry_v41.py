#!/usr/bin/env python3
"""Frozen v40 replay; sign-free spatial projector averaging, not dynamics."""
import argparse, io, json, math
from collections import deque
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd
from auth_v36 import load
from parent_reference import authenticated,sha
from inspect_population_geometry_v29 import dot,echelon
from inspect_population_geometry_v34 import jet
from inspect_population_geometry_v35 import fields,area_field
from inspect_population_geometry_v36 import geometry_jet,white,spectral,square_index,classify
from inspect_population_geometry_v40 import unit,transport,selftest as parent_test
from inspect_population_geometry_v39 import grid
from summarize_v41_scales import contrasts

HALOS=(0,1,2,4,8)
ORDER_GATE=.5

def footprint(k,L,lookup):
    """Four-connected reachable derivative samples, inside the index-space halo."""
    w,q=k; box={(i,j) for i in range(w-L,w+2+L) for j in range(q-L,q+2+L) if (i,j) in lookup}
    if k not in box:return np.empty(0,int)
    seen={k}; queue=deque([k])
    while queue:
        i,j=queue.popleft()
        for p in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if p in box and p not in seen:seen.add(p);queue.append(p)
    return np.array([lookup[p] for p in sorted(seen)],int)

def projector_mean(V,N,n,e):
    """Unit-trace mean projector expressed in anchor's orthonormal tangent frame."""
    T=transport(V,N,np.broadcast_to(n,V.shape));f=np.cross(n,e)
    x=T@e;y=T@f
    c=float(np.mean(x*x-y*y));s=float(np.mean(2*x*y));R=min(1.,math.hypot(c,s))
    if R<=1e-12:return R,None
    a=.5*math.atan2(s,c);return R,math.cos(a)*e+math.sin(a)*f

def angle(a,b):return float(np.degrees(np.arccos(np.clip(abs(np.dot(a,b)),0,1))))

def selftest():
    parent_test(); n=np.array([0.,0.,1.]);e=np.array([1.,0.,0.]);V=np.array([[1.,0.,0.],[0.,1.,0.]]);N=np.broadcast_to(n,V.shape)
    R,m=projector_mean(V,N,n,e);assert R<1e-12 and m is None
    V=np.array([[1.,0.,0.],[-1.,0.,0.],[1.,0.,0.]]);N=np.broadcast_to(n,V.shape);R,m=projector_mean(V,N,n,e);assert abs(R-1)<1e-12 and angle(m,e)<1e-6
    a=np.deg2rad([0.,30.,60.]);V=np.stack([np.cos(a),np.sin(a),np.zeros(3)],axis=1);N=np.broadcast_to(n,V.shape);R,m=projector_mean(V,N,n,e);assert abs(R-2/3)<1e-12 and abs(angle(m,e)-30)<1e-10
    R2,m2=projector_mean(V*np.array([1,-1,1])[:,None],N,n,e);assert abs(R-R2)<1e-12 and angle(m,m2)<1e-6
    # A bent sheet with a transported common line has perfect order.
    N=unit(np.array([[0.,0.,1.],[.6,0.,.8],[.8,0.,.6]]));V=transport(np.broadcast_to(e,N.shape),np.broadcast_to(n,N.shape),N);R,m=projector_mean(V,N,n,e);assert abs(R-1)<1e-12
    look={(0,0):0,(0,1):1,(2,2):2};assert set(footprint((0,0),4,look))=={0,1}
    print('V41 SELF TEST PASS: sign gauge, isotropy, known angular mean, bent transport, disconnected support',flush=True)

def extract(ev,keys,ix,sc,r,t,selected):
    ok=np.all((ev['density'][ix]>0)&(ev['area_ratio'][ix]>0)&(ev['abs_holonomy'][ix]>0),axis=1)
    kk=[tuple(k) for k,b in zip(keys,ok) if b];ii=ix[ok];sq,ids=square_index(kk);look={k:i for i,k in enumerate(kk)};slook={tuple(k):i for i,k in enumerate(sq)}
    present=[k for k in selected if k in slook]
    if not present:return {},{}
    ids=ids[[slook[k] for k in present]];gj=geometry_jet(ev,ii,r,sc);df,H=white(*jet(area_field(ev,t),ii,r,*sc[:2]),gj);sp=spectral(df,H,gj);lam,_,U,S=sp;N=unit(np.column_stack((-gj[0],np.ones(len(U)))))
    old,cm,gm,co,nc,ref=classify(sp,ids,kk,ev,ii,sc)
    mag=np.max(abs(lam),axis=1);gap=lam[:,1]-lam[:,0];eligible=gap>1e-3*np.maximum(mag,ref*1e-12)
    # Lift the whitened gradient to the actual tangent plane, preserving its metric norm.
    gc=np.einsum('nji,nj->ni',gj[-1],df);G=np.column_stack((gc,np.sum(gc*gj[0],axis=1)))
    rows={};orient={}
    for i,k in enumerate(present):
        corners=ids[i];a=corners[0];n=N[a];e=U[a];base=None
        # All scales anchored at the same corner. Equal vertex weights, not area integration.
        for L in HALOS:
            jj=footprint(k,L,look);jj2=jj[eligible[jj]];expected=(2+2*L)**2
            d=dict(parent_status=int(old[i]),ambient_coherence=float(co[i]),concavity_margin=float(cm[i]),eigengap_margin=float(gm[i]),halo=L,expected_nodes=expected,reachable_nodes=len(jj),qualified_nodes=len(jj2),coverage=len(jj2)/expected,all_corners_qualified=bool(eligible[corners].all()))
            m=None
            if len(jj2):R,m=projector_mean(U[jj2],N[jj2],n,e);d['order']=R
            if m is not None:
                if L==0:base=m.copy()
                d['anchor_angle_deg']=angle(m,e);d['scale0_angle_deg']=angle(m,base) if base is not None else None
                back=transport(np.broadcast_to(m,(4,3)),np.broadcast_to(n,(4,3)),N[corners]);dots=np.clip(np.sum(back*U[corners],axis=1),-1,1);cos2=dots*dots
                d['corner_max_angle_deg']=float(np.max(np.degrees(np.arccos(abs(dots)))));d['corner_mean_alignment_sq']=float(np.mean(cos2));d['max_gap_normalized_eigen_residual']=float(np.max(np.sqrt(np.maximum(0,cos2*(1-cos2)))))
                # Independent check of the mean direction, NOT an eigenridge extractor.
                proj=np.sum(G[corners]*back,axis=1);tol=64*np.finfo(float).eps*max(float(np.max(abs(proj))),1e-300);strict=bool(np.all(abs(proj)>tol));cross=int(np.sum(proj*np.roll(proj,-1)<0));curv=lam[corners,0]*cos2+lam[corners,1]*(1-cos2)
                d.update(mean_projection_crossings=cross,mean_projection_strict=strict,mean_direction_concavity_margin=float(np.min(-curv-1e-6*ref)),mean_direction_proxy=bool(d['order']>=ORDER_GATE and d['all_corners_qualified'] and strict and cross==2 and np.all(curv<-1e-6*ref)))
                orient[k,L]=(m,n)
            else:d['mean_direction_proxy']=False
            rows[k,L]=d
    return rows,orient

def main():
    p=argparse.ArgumentParser()
    for i in (1,*range(28,41)):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v41');p.add_argument('--self-test',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--native-only',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    ctx=load(a);E,U,C,geos,scales,st,man,counts,raw,parentdata=[ctx[k] for k in ('E','U','C','geos','scales','st','man','counts','raw','parentdata')]
    for k,anchor,keep in [(36,'square_transitions.csv',['run_report.json']),(37,'front_summary.csv',['run_report.json']),(38,'matched_cells.csv',['run_report.json']),(39,'response_sequences.csv',['run_report.json']),(40,'sample_diagnostics.csv',['run_report.json','sample_diagnostics.csv','root_replay.csv','boundary_replay.csv','witness_norms.csv'])]:
        data,hh,m=authenticated(getattr(a,'parent_v'+str(k)),anchor,keep);rep=json.loads(data['run_report.json']);assert all(rep['parent_manifests'][str(i)]==man[i] for i in man) and rep['source_points_sha256']==sha(raw) and rep['scope']=='full';man[k]=m;counts[k]=len(hh);parentdata[k]=data
    print('AUTHENTICATED',counts,'points',len(E),flush=True)
    seq=pd.read_csv(io.BytesIO(data['sample_diagnostics.csv']),float_precision='round_trip');amps=grid();assert rep['amplitudes']==[float(x) for x in amps]
    wt=pd.read_csv(io.BytesIO(parentdata[33]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={name:{(int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()} for name,gg in wt.groupby('witness') if name.endswith(('_strong','_weak')) or name in ('left_support','right_support')}
    vecs={k:np.array([float(x[j]) for j in U]) for k,x in witnesses.items()};assert all(set(x)==set(U) and all(dot(c,x)==0 for c in C) for x in witnesses.values());normrows=pd.read_csv(io.BytesIO(data['witness_norms.csv']),dtype={'factor_exact':str});factors={(v.mode,v.witness):F(v.factor_exact) for v in normrows.itertuples()}
    if a.smoke:seq=seq[(seq.alpha==1)&(seq.h==1)&(seq.r==1)&seq.witness.str.endswith(('_strong','_weak'))&(seq.t==.675)&(seq.Q.between(543,546))]
    if a.native_only:seq=seq[seq['mode']=='native']
    groupcols=['mode','alpha','h','r','witness','sign'];samples=0;valid_samples=0;summary=[];first=True;fields_out=['mode','alpha','h','r','witness','sign','t','W','Q','role','amplitude','halo','valid','parent_status','parent_bracket','ambient_coherence','concavity_margin','eigengap_margin','expected_nodes','reachable_nodes','qualified_nodes','coverage','all_corners_qualified','order','anchor_angle_deg','scale0_angle_deg','corner_max_angle_deg','corner_mean_alignment_sq','max_gap_normalized_eigen_residual','mean_projection_crossings','mean_projection_strict','mean_direction_concavity_margin','mean_direction_proxy','baseline_angle_deg','previous_angle_deg']
    for group,grp in seq.groupby(groupcols):
        mode,alpha,h,r,name,sign=group;tag=dict(zip(groupcols,group));sc=(scales[0],scales[1],scales[2]/alpha);g=geos[h];keys,ix=st[h,r];ev0=fields(g,sc);fac=factors[mode,name];rows=[];prev={};baseline={}
        for amp in amps:
            ev=ev0 if not amp else fields(g,sc,vecs[name],float(sign*amp*fac));aa=grp[grp.amplitude==float(amp)]
            for t,gg in aa.groupby('t'):
                sel=[(int(z.W),int(z.Q)) for z in gg.itertuples()];results,orient=extract(ev,keys,ix,sc,r,t,sel)
                for z in gg.itertuples():
                    k=(int(z.W),int(z.Q));samples+=1;valid=bool(z.valid);valid_samples+=valid
                    assert ((k,0) in results)==valid,(tag,t,k,amp)
                    for L in HALOS:
                        d=results.get((k,L),{});assert not valid or (d['parent_status']==int(z.parent_status) and abs(d['ambient_coherence']-z.ambient_coherence)<2e-10),(tag,t,k,amp,L)
                        row=dict(**tag,t=t,W=k[0],Q=k[1],role=z.role,amplitude=float(amp),halo=L,valid=valid,parent_bracket=bool(z.ambient_bracket) if valid else None,**{j:v for j,v in d.items() if j!='halo'})
                        oid=(t,k,L);o=orient.get((k,L))
                        if o is not None:
                            m,n=o
                            if not amp:baseline[oid]=o
                            for label,store in [('baseline_angle_deg',baseline),('previous_angle_deg',prev)]:
                                if oid in store:
                                    u,no=store[oid];row[label]=angle(m,transport(u,no,n))
                            prev[oid]=o
                        else:prev.pop(oid,None)
                        rows.append(row)
        frame=pd.DataFrame(rows).reindex(columns=fields_out);frame.to_csv(out/'scale_samples.csv',mode='w' if first else 'a',header=first,index=False);first=False
        for (role,L),df in frame.groupby(['role','halo']):
            for cohort,dd in [('all',df),('incoherent_bracket',df[(df.parent_status==4)&df.parent_bracket.eq(True)]),('native_ridge',df[df.parent_status==0])]:
                ok=dd[dd.order.notna()];ordered=ok[ok.order>=ORDER_GATE];full=ok[ok.coverage==1];summary.append(dict(**tag,role=role,halo=int(L),cohort=cohort,samples=len(dd),defined_order=len(ok),full_coverage=len(full),ordered=int(len(ordered)),ordered_full=int((full.order>=ORDER_GATE).sum()),mean_direction_proxy=int(ok.mean_direction_proxy.eq(True).sum()),median_order=ok.order.median(),median_coverage=ok.coverage.median(),median_anchor_angle_deg=ok.anchor_angle_deg.median(),median_scale0_angle_deg=ok.scale0_angle_deg.median(),median_corner_max_angle_deg=ok.corner_max_angle_deg.median(),median_previous_angle_deg=ok.previous_angle_deg.median()))
        print('AUDIT',tag,'samples',len(grp),flush=True)
    pd.DataFrame(summary).to_csv(out/'group_summary.csv',index=False)
    contrasts(out/'scale_samples.csv').to_csv(out/'scale_contrast.csv',index=False)
    # Inherited exact replay provenance: no new energies; parent authenticated, same witness/factor/amplitudes.
    for k in ('root_replay.csv','boundary_replay.csv','witness_norms.csv'):(out/('inherited_v40_'+k)).write_bytes(data[k])
    lim=['Spatial index-space halos are not isotropic metric balls; W and Q are discrete coordinates, not time. Equal sample weights are not area quadrature.','Four-connected positive-field derivative support, then spectral-gap filtering; partial footprints may bias orientation. Full-coverage counts retained.','Minimal normal rotations along direct anchor paths are discrete approximations, not certified parallel transport. No path-independence claim.','The mean-direction proxy tests a distinct averaged direction; it is not the original eigenridge, topology, or physical opening. The residual and angular deviation quantify loss of local eigenline fidelity.','No physical relaxation, scar, or dynamical admissibility. Inherited exact root and boundary replays are authenticated v40 records, not newly executed v41 tests.']
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='smoke' if a.smoke else 'full',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),locked_exact_nullity=len(U)-len(echelon(C)),halos=HALOS,order_gate=ORDER_GATE,replayed_samples=samples,valid_samples=valid_samples,scale_rows=samples*len(HALOS),limitations=lim)
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'scientific_summary.json').write_text(json.dumps(dict(**report,source_tables=['scale_samples.csv','group_summary.csv','scale_contrast.csv','inherited_v40_root_replay.csv','inherited_v40_boundary_replay.csv','inherited_v40_witness_norms.csv']),indent=2)+'\n');(out/'SCIENTIFIC_REPORT.md').write_text('# Population Geometry v41 — Scientific report\n\n'+f"Scope: {report['scope']}; {report['classification']}. Replayed {samples} frozen v40 samples ({valid_samples} valid); {samples*len(HALOS)} scale rows.\n\n## Interpretation\nRead group_summary.csv by cohort and halo; compare order with local angular deviations and coverage. Mean-direction proxy is not a recovered eigenridge.\n\n## Limits\n"+'\n'.join('- '+x for x in lim)+'\n');(out/'csv_dictionary.json').write_bytes((Path(__file__).resolve().parent.parent/'csv_dictionary.json').read_bytes());(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
