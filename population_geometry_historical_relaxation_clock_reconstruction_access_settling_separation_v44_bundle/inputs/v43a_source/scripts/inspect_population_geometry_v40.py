#!/usr/bin/env python3
"""Replay v39 cells with discrete normal-rotation transport and coherence controls."""
import argparse, io, json, math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import pandas as pd
from auth_v36 import load
from parent_reference import authenticated,sha
from inspect_population_geometry_v29 import dot,echelon
from energy_reference_v27 import exact_case
from inspect_population_geometry_v34 import jet
from inspect_population_geometry_v35 import fields,area_field
from inspect_population_geometry_v36 import geometry_jet,white,spectral,square_index,classify
from inspect_population_geometry_v39 import grid,runs,selftest as parent_test

THRESH=(.25,.5,.75,.9)
MODES=('ambient','common_frame','edge_cycle')

def unit(v): return v/np.linalg.norm(v,axis=-1,keepdims=True)
def transport(v,n,m):
    # Minimal proper rotation taking source normal n to target normal m.
    k=np.cross(n,m); c=np.sum(n*m,axis=-1,keepdims=True)
    if np.any(c<=-1+1e-12): raise ValueError('Antipodal normals: transport undefined')
    return v+np.cross(k,v)+np.cross(k,np.cross(k,v))/(1+c)
def common(V,N):
    T=transport(V,N,np.broadcast_to(N[:,:1],N.shape));d=np.sum(T*T[:,:1],axis=2)
    s=np.where(d>=0,1.,-1.);T=T*s[:,:,None]
    return np.minimum(np.min(abs(d),axis=1),np.min(np.sum(T*np.roll(T,-1,axis=1),axis=2),axis=1)),s

def diagnostics(V,N):
    # All arrays shaped (squares,4,3), consistently ordered around each square.
    d=np.sum(V*V[:,:1],axis=2);sa=np.where(d>=0,1.,-1.);A=V*sa[:,:,None]
    ca=np.minimum(np.min(abs(d),axis=1),np.min(np.sum(A*np.roll(A,-1,axis=1),axis=2),axis=1))
    cc,sc=common(V,N)
    W=transport(V,N,np.roll(N,-1,axis=1));ed=np.sum(W*np.roll(V,-1,axis=1),axis=2);es=np.where(ed>=0,1.,-1.)
    cycle=np.prod(es,axis=1);se=np.column_stack((np.ones(len(V)),np.cumprod(es[:,:3],axis=1)))
    ce=np.min(abs(ed),axis=1)
    e=V[:,0].copy()
    for i in range(4):e=transport(e,N[:,i],N[:,(i+1)%4])
    hol=np.arctan2(np.sum(N[:,0]*np.cross(V[:,0],e),axis=1),np.sum(V[:,0]*e,axis=1))
    normal_angle=np.max(np.degrees(np.arccos(np.clip(np.sum(N*np.roll(N,-1,axis=1),axis=2),-1,1))),axis=1)
    return (ca,cc,ce),(sa,sc,se),cycle,hol,normal_angle

def extraction(ev,keys,ix,sc,r,t,selected):
    good=np.all((ev['density'][ix]>0)&(ev['area_ratio'][ix]>0)&(ev['abs_holonomy'][ix]>0),axis=1)
    kk=[k for k,g in zip(keys,good) if g];ii=ix[good];sq,ids=square_index(kk)
    lookup={tuple(k):i for i,k in enumerate(sq)}; present=[k for k in selected if k in lookup]
    if not present:return {}
    ids=ids[[lookup[k] for k in present]];gj=geometry_jet(ev,ii,r,sc);df,H=white(*jet(area_field(ev,t),ii,r,*sc[:2]),gj);sp=spectral(df,H,gj)
    old,cm,gm,co,nc,ref=classify(sp,ids,kk,ev,ii,sc)
    lam,_,U,S=sp;N=unit(np.column_stack((-gj[0],np.ones(len(U)))))
    V=U[ids];nn=N[ids];cs,signs,cycle,hol,na=diagnostics(V,nn)
    assert np.allclose(cs[0],co,rtol=0,atol=2e-14)
    spec=np.zeros(len(ids),int);spec[np.any(lam[ids,0]>=0,axis=1)]=1;spec[(spec==0)&(cm<=0)]=2;spec[(spec==0)&(gm<=0)]=3
    coords=np.column_stack((np.array(kk)/np.array(sc[:2]),ev['height'][ii[:,0]]));norm=ev['normal'][ii[:,0]]
    result={k:dict(parent_status=int(old[i]),concavity_margin=float(cm[i]),eigengap_margin=float(gm[i]),ambient_coherence=float(cs[0][i]),common_frame_coherence=float(cs[1][i]),edge_cycle_coherence=float(cs[2][i]),cycle_sign=int(cycle[i]),loop_holonomy_rad=float(hol[i]),max_normal_turn_deg=float(na[i])) for i,k in enumerate(present)}
    for mode,c,sg in zip(MODES,cs,signs):
        rr=S[ids]*sg; tol=64*np.finfo(float).eps*np.maximum(np.max(abs(rr),axis=1),1e-300);cross=rr*np.roll(rr,-1,axis=1)<0;count=cross.sum(axis=1)
        for threshold in THRESH:
            status=spec.copy();bad=c<threshold
            if mode=='edge_cycle':bad|=cycle<0
            status[(status==0)&bad]=4
            status[(status==0)&np.any(abs(rr)<=tol[:,None],axis=1)]=5
            status[(status==0)&(count==0)]=6;status[(status==0)&(count!=2)]=7
            for i in np.flatnonzero(status==0):
                ps=[];ns=[]
                for a in np.flatnonzero(cross[i]):
                    b=(a+1)%4;f=rr[i,a]/(rr[i,a]-rr[i,b]);ia,ib=ids[i,a],ids[i,b];ps.append((1-f)*coords[ia]+f*coords[ib]);ns.append(unit((1-f)*norm[ia]+f*norm[ib]))
                n=unit(ns[0]+ns[1]);v=ps[1]-ps[0];v-=n*np.dot(n,v)
                if np.linalg.norm(v)==0:status[i]=8
            if mode=='ambient' and threshold==.5:assert np.array_equal(status,old)
            col=f'{mode}_{threshold:g}';
            for i,k in enumerate(present):result[k][col]=int(status[i])
        for i,k in enumerate(present):result[k][mode+'_crossings']=int(count[i]);result[k][mode+'_bracket']=bool(rr[i].min()<0<rr[i].max())
    return result

def selftest():
    parent_test(); n=np.array([[[0.,0.,1.],[.6,0.,.8],[.8,0.,.6],[.6,0.,.8]]]);v=np.array([[[1.,0.,0.],[.8,0.,-.6],[.6,0.,-.8],[.8,0.,-.6]]]);c,s,cy,h,_=diagnostics(v,n);assert c[0][0]<.7 and np.allclose(c[1:],1) and cy[0]==1 and abs(h[0])<1e-12
    flip=np.array([[[1.],[-1.],[1.],[-1.]]]);cf,sf,cyf,hf,_=diagnostics(v*flip,n);assert np.allclose(cf,c) and np.array_equal(cyf,cy) and np.allclose(hf,h);assert np.allclose(transport(v,n,n),v)
    # A half-turn line field around a flat square has a negative sign cycle.
    a=np.deg2rad([0,45,90,135]);u=np.stack((np.cos(a),np.sin(a),np.zeros(4)),axis=1)[None];assert diagnostics(u,np.broadcast_to([0.,0.,1.],u.shape))[2][0]==-1
    print('V40 SELF TEST PASS: minimal rotation, gauge sign, flat frustrated cycle',flush=True)

def main():
    p=argparse.ArgumentParser();
    for i in (1,*range(28,40)):p.add_argument('--parent-v'+str(i),default='population_geometry_v'+str(i))
    p.add_argument('--out-dir',default='population_geometry_v40');p.add_argument('--smoke',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--native-only',action='store_true');p.add_argument('--smoke-both-witnesses',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    ctx=load(a);E,U,C,roots,cases,geos,scales,st,man,counts,raw,parentdata=[ctx[k] for k in ('E','U','C','roots','cases','geos','scales','st','man','counts','raw','parentdata')]
    for k,anchor,keep in [(36,'square_transitions.csv',['run_report.json']),(37,'front_summary.csv',['run_report.json']),(38,'matched_cells.csv',['run_report.json']),(39,'response_sequences.csv',['run_report.json','response_sequences.csv','matched_controls.csv'])]:
        data,hh,m=authenticated(getattr(a,'parent_v'+str(k)),anchor,keep);rep=json.loads(data['run_report.json']);assert all(rep['parent_manifests'][str(i)]==man[i] for i in man) and rep['source_points_sha256']==sha(raw) and rep['scope']=='full';man[k]=m;counts[k]=len(hh);parentdata[k]=data
    print('AUTHENTICATED',counts,'points',len(E),flush=True)
    seq=pd.read_csv(io.BytesIO(data['response_sequences.csv']),dtype={'bracket_sequence':str}); pairs=pd.read_csv(io.BytesIO(data['matched_controls.csv']));amps=grid();assert rep['amplitudes_exact']==[str(x) for x in amps]
    wt=pd.read_csv(io.BytesIO(parentdata[33]['exact_witnesses.csv']),dtype={'direction_exact':str});witnesses={name:{(int(t.W),int(t.Q)):F(t.direction_exact) for t in gg.itertuples()} for name,gg in wt.groupby('witness') if name.endswith(('_strong','_weak')) or name in ('left_support','right_support')}
    vecs={k:np.array([float(x[j]) for j in U]) for k,x in witnesses.items()};norms={k:float(np.linalg.norm(v)) for k,v in vecs.items()};ref=next(v for k,v in norms.items() if k.endswith('_strong'));factors={k:F(str(ref/v)) for k,v in norms.items()}
    if a.smoke:seq=seq[(seq.alpha==1)&(seq.h==1)&(seq.r==1)&seq.witness.str.endswith(('_strong','_weak') if a.smoke_both_witnesses else '_strong')&(seq.t==.675)]
    modes=['native'] if a.native_only else ['native','matched_l2']; rows=[];wins=[];checks=[];rr=[];bd=[];normrows=[]
    for mode in modes:
        for name in sorted(seq.witness.unique()):
            factor=F(1) if mode=='native' else factors[name];x=witnesses[name];assert set(x)==set(U) and all(dot(c,x)==0 for c in C);normrows.append(dict(mode=mode,witness=name,factor_exact=str(factor),coordinate_l2=norms[name]*float(factor),coordinate_linf=float(np.max(abs(vecs[name])))*float(factor)))
            for amp in amps[1:]:
                for sign in (-1,1):
                    ep={**E,**{k:E[k]+sign*amp*factor*x[k] for k in U}}
                    for key,(cell,_) in cases.items():
                        old=roots[key];new=exact_case(*key,cell,ep,'raw');sh=[new['root']-old['root']]+[u-v for u,v in zip(new['pair'],old['pair'])]+[u-v for u,v in zip(new['projected'],old['projected'])];assert not any(sh) and new['beta']==old['beta'];rr.append(dict(mode=mode,witness=name,amplitude=float(amp),sign=sign,W_lo=key[0],W_hi=key[1],q_stride=key[2],method=key[3],all_nine_roots_exact=True,beta_change_exact=0))
        for (alpha,h,r,name,sign),grp in seq.groupby(['alpha','h','r','witness','sign']):
            sc=(scales[0],scales[1],scales[2]/alpha);g=geos[h];keys,ix=st[h,r];ev0=fields(g,sc);fac=F(1) if mode=='native' else factors[name];tag=dict(mode=mode,alpha=alpha,h=h,r=r,witness=name,sign=sign)
            groups={t:gg.set_index(['W','Q']) for t,gg in grp.groupby('t')};hist={(t,k):[] for t,gg in groups.items() for k in gg.index}
            for ai,amp in enumerate(amps):
                ev=ev0 if not amp else fields(g,sc,vecs[name],float(sign*amp*fac));bn=np.unique(g['bd'][:,1:]);nd=float(np.max(abs(ev['node_normal'][bn]-ev0['node_normal'][bn])));assert h!=1 or nd<1e-14;bd.append(dict(**tag,amplitude=float(amp),boundary_normal_max=nd))
                for t,gg in groups.items():
                    results=extraction(ev,keys,ix,sc,r,t,list(gg.index))
                    for k,z in gg.iterrows():
                        d=results.get(k,{});parent=int(z.status_sequence.split(';')[ai]);actual=d.get('parent_status',-1)
                        if mode=='native':
                            assert actual==parent,(tag,t,k,ai,actual,parent)
                            if actual>=0:assert d['ambient_bracket']==(str(z.bracket_sequence).zfill(20)[ai]=='1')
                        row=dict(**tag,t=t,W=k[0],Q=k[1],role=z.role,amplitude=float(amp),coordinate_l2=float(amp)*norms[name]*float(fac),v39_status=parent,valid=bool(d),**d);rows.append(row);hist[t,k].append(row)
            for (t,k),histrows in hist.items():
                z=groups[t].loc[k];valid=[v['valid'] for v in histrows]
                for method in MODES:
                    for threshold in THRESH:
                        col=f'{method}_{threshold:g}';hit=[v.get(col,-1)==0 for v in histrows];wr=runs(hit,valid)
                        for j,(i,l,lc,rc) in enumerate(wr):wins.append(dict(**tag,t=t,W=k[0],Q=k[1],role=z.role,method=method,threshold=threshold,window=j,first_positive=float(amps[i]),last_positive=float(amps[l]),lower_negative=float(amps[i-1]) if lc=='bounded' else None,upper_negative=float(amps[l+1]) if rc=='bounded' else None,left_status=lc,right_status=rc,positive_samples=l-i+1))
                        checks.append(dict(**tag,t=t,W=k[0],Q=k[1],role=z.role,method=method,threshold=threshold,valid_all=all(valid),hits=sum(hit),windows=len(wr),first_hit=float(amps[wr[0][0]]) if wr else None,first_loss_status=histrows[wr[0][1]+1].get(col,-1) if wr and wr[0][1]+1<len(amps) else None,ends_open=bool(hit[-1])))
            print('AUDIT',tag,'scans',len(hist),flush=True)
    df=pd.DataFrame(rows);w=pd.DataFrame(wins);s=pd.DataFrame(checks);summary=s.groupby(['mode','alpha','h','r','witness','sign','role','method','threshold']).agg(scans=('hits','size'),hit_scans=('hits',lambda x:int((x>0).sum())),multiple_windows=('windows',lambda x:int((x>1).sum())),ends_open=('ends_open','sum'),valid_scans=('valid_all','sum')).reset_index()
    # Evaluate original fixed pairs without rematching on outcomes or changed extractor.
    pairout=[];idx=s.set_index(['mode','alpha','h','r','witness','sign','t','W','Q','method','threshold']);
    for p0 in pairs.itertuples():
        for mode in modes:
            for method in MODES:
                for threshold in THRESH:
                    k=(mode,p0.alpha,p0.h,p0.r,p0.witness,p0.sign,p0.t);x=k+(p0.W,p0.Q,method,threshold);y=k+(p0.control_W,p0.control_Q,method,threshold)
                    if x not in idx.index or y not in idx.index:continue
                    l=idx.loc[x];v=idx.loc[y];pairout.append(dict(mode=mode,alpha=p0.alpha,h=p0.h,r=p0.r,witness=p0.witness,sign=p0.sign,t=p0.t,W=p0.W,Q=p0.Q,control_W=p0.control_W,control_Q=p0.control_Q,control_class=p0.control_class,max_delta_W=p0.max_delta_W,method=method,threshold=threshold,valid_pair=bool(l.valid_all and v.valid_all),recent_hit=bool(l.hits),control_hit=bool(v.hits)))
    # Strong/weak comparison on identical cells, weight, resolution and sign, not just marginal rates.
    basecols=['mode','alpha','h','r','sign','t','W','Q','role','method','threshold']
    strong=s[s.witness.str.endswith('_strong')];weak=s[s.witness.str.endswith('_weak')];comp=strong.merge(weak,on=basecols,suffixes=('_strong','_weak'),validate='one_to_one')
    comp=comp[basecols+['valid_all_strong','valid_all_weak','hits_strong','hits_weak','windows_strong','windows_weak','first_hit_strong','first_hit_weak','ends_open_strong','ends_open_weak']]
    tables={'witness_pair_comparison':comp,'sample_diagnostics':df,'response_windows':w,'scan_summary':s,'group_summary':summary,'paired_controls':pd.DataFrame(pairout),'root_replay':pd.DataFrame(rr),'boundary_replay':pd.DataFrame(bd),'witness_norms':pd.DataFrame(normrows)}
    for k,v in tables.items():
        if len(v):v.to_csv(out/(k+'.csv'),index=False)
    recent=df[(df['mode']=='native')&(df.role=='recent')];lost=recent[(recent.parent_status==4)&recent.ambient_bracket.eq(True)];finding=dict(native_samples=len(recent),native_incoherent_bracket_samples=len(lost),common_frame_recovered_at_half=int((lost['common_frame_0.5']==0).sum()),edge_cycle_recovered_at_half=int((lost['edge_cycle_0.5']==0).sum()),negative_cycle_samples=int((lost.cycle_sign<0).sum()))
    half=lost['ambient_0.25']==0
    finding.update(ambient_recovered_at_quarter=int(half.sum()),common_frame_recovered_at_quarter=int((lost['common_frame_0.25']==0).sum()),edge_cycle_recovered_at_quarter=int((lost['edge_cycle_0.25']==0).sum()),median_ambient_coherence=float(lost.ambient_coherence.median()) if len(lost) else None,median_common_frame_coherence=float(lost.common_frame_coherence.median()) if len(lost) else None,median_edge_cycle_coherence=float(lost.edge_cycle_coherence.median()) if len(lost) else None,median_max_normal_turn_deg=float(lost.max_normal_turn_deg.median()) if len(lost) else None,median_abs_loop_holonomy_rad=float(lost.loop_holonomy_rad.abs().median()) if len(lost) else None)
    lim=['Minimal normal rotations are discrete transport approximations, not certified Levi-Civita convergence. Common frame uses direct anchor path; edge cycle uses consecutive edge rotations, with sign-frustration rejection. Different gates have different meanings.','Only the v39 selected squares are replayed; no global feature continuation or continuous amplitude certificate. Invalid support is not closure.','L2 matching is on the 272 raw energy coordinates, not physical work or kinetic norm; scale factors rational approximations. Witness comparison uses the intersection of selected cells and same sign; it does not imply a common physical forcing.','Static t is not time; no scar, solver admissibility, or physical relaxation inferred. h1 boundary lock only.']
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='smoke' if a.smoke else 'full',source_points_sha256=sha(raw),parent_manifests=man,parent_hashes_verified=counts,points=len(E),locked_exact_nullity=len(U)-len(echelon(C)),amplitudes=[float(x) for x in amps],thresholds=THRESH,methods=MODES,modes=modes,rows={k:len(v) for k,v in tables.items()},findings=finding,limitations=lim)
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'scientific_summary.json').write_text(json.dumps(dict(**report,groups=json.loads(summary.to_json(orient='records')),source_tables=[k+'.csv' for k,v in tables.items() if len(v)]),indent=2)+'\n');(out/'SCIENTIFIC_REPORT.md').write_text('# Population Geometry v40 — Scientific report\n\n'+f"Scope: {report['scope']}; {report['classification']}\n\n## Native replay and compatibility\n"+'\n'.join(f'- {k}: {v}' for k,v in finding.items())+'\n\n## Grouped results\nSee group_summary.csv (same frozen v39 selection, repeated observations).\n\n## Limits\n'+'\n'.join('- '+x for x in lim)+'\n');(out/'csv_dictionary.json').write_bytes((Path(__file__).resolve().parent.parent/'csv_dictionary.json').read_bytes());(out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
