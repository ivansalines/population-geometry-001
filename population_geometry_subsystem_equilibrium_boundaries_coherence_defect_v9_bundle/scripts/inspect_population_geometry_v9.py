#!/usr/bin/env python3
"""Subsystem equilibrium boundaries and coherence defects on authenticated v8 support."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated, csv, sha, roots
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']
COLS=KEY+['Q']

def fields(L,R,Z):
    P=L+R; D=R-L; SL=L.sum(axis=1); SR=R.sum(axis=1)
    AP=np.abs(P).sum(axis=1); AD=np.abs(D).sum(axis=1)
    CP=AP-np.abs(SL+SR); CD=AD-np.abs(SR-SL)
    B0=np.abs(SR-SL)-np.abs(SR+SL); B=B0-np.abs(Z)
    G=AD-AP-np.abs(Z)
    return dict(SL=SL,SR=SR,Z=Z,CP=CP,CD=CD,defect=CD-CP,G_half=B0,G_coarse=B,G=G,G_rebuilt=B+CD-CP)

def at(q,y,x): return float(np.interp(x,q,y))

def piecewise_roots(q,L,R,Z,i,j):
    # Roots of the exact absolute-value expression for piecewise-linear primitive terms.
    # Split at each zero of P, D and Z; do not interpolate across missing samples.
    cand=[]
    for k in range(i,j):
        if q[k+1]-q[k]!=1: raise ValueError('Gap inside event bracket')
        V=np.r_[L[k]+R[k],R[k]-L[k],Z[k]]
        W=np.r_[L[k+1]+R[k+1],R[k+1]-L[k+1],Z[k+1]]
        cut=np.unique(np.r_[0.,1.,-V[V*W<0]/(W-V)[V*W<0]])
        X=V[None,:]+cut[:,None]*(W-V)[None,:]; n=L.shape[1]
        Y=abs(X[:,n:2*n]).sum(1)-abs(X[:,:n]).sum(1)-abs(X[:,-1])
        for a,b,y,z in zip(cut[:-1],cut[1:],Y[:-1],Y[1:]):
            if y*z<0: cand.append((float(q[k]+a-y*(b-a)/(z-y)),int(np.sign(z))))
            elif y==0 and z!=0: cand.append((float(q[k]+a),int(np.sign(z))))
            elif z==0 and y!=0: cand.append((float(q[k]+b),int(-np.sign(y))))
    return sorted(set(cand))

def selftest():
    L=np.array([[-3.,-1.],[-3.,2.],[1.,2.]])
    R=np.array([[1.,3.],[1.,2.],[1.,2.]])
    for Z in [np.zeros(3),np.array([.5,-1.,2.])]:
        f=fields(L,R,Z); assert np.allclose(f['G'],f['G_rebuilt']); assert np.min(f['CP'])>=0 and np.min(f['CD'])>=0
    q=np.arange(3); l=np.array([[-2.],[-1.],[0.]]);r=np.array([[-1.],[1.],[2.]])
    assert piecewise_roots(q,l,r,np.zeros(3),0,1)==[(.5,1)]
    assert not roots(np.array([0,2]),np.array([-1.,1.]),np.zeros(2))
    # Mixed signs: a nonzero coherence defect changes the coarse margin.
    assert fields(L,R,np.zeros(3))['CP'][0]>0
    print('SELF TEST PASS: even/odd identity, mixed-sign defect, primitive kink, gap exclusion')

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v8');p.add_argument('--parent-v3');p.add_argument('--out-dir',default='population_geometry_v9');p.add_argument('--summary-only',action='store_true');p.add_argument('--no-plots',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    if not a.parent_v8 or not a.parent_v3:p.error('Both authenticated parents required')
    b8,h8,m8=authenticated(a.parent_v8,'aggregate_fields.csv.gz',['aggregate_fields.csv.gz','pair_fields.csv.gz','sign_events.csv','root_replay.csv','run_report.json'])
    b3,h3,m3=authenticated(a.parent_v3,'third_order_fields.csv.gz',['third_order_fields.csv.gz','run_report.json'])
    r8=json.loads(b8['run_report.json']); r3=json.loads(b3['run_report.json'])
    if r8['v3_manifest_sha256']!=m3:raise ValueError('v8/v3 genealogy mismatch')
    ag=csv(b8['aggregate_fields.csv.gz'],True); pa=csv(b8['pair_fields.csv.gz'],True); ev=csv(b8['sign_events.csv']); rr=csv(b8['root_replay.csv']); v3=csv(b3['third_order_fields.csv.gz'],True)
    if len(ag)!=r8['aggregate_rows'] or len(pa)!=r8['pair_rows'] or len(v3)!=r3['field_rows'] or len(rr)!=r8['root_rows'] or ag.duplicated(COLS).any() or pa.duplicated(COLS+['radius']).any():raise ValueError('Invalid parent counts or keys')
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    prim=v3[v3.w_stride==1].set_index(['q_stride','W_lo','Q']); del v3,b3,b8
    pg=pa.groupby(KEY,sort=False); eg=ev[ev.field=='G'].groupby(KEY,sort=False); rg=rr.set_index(KEY)
    events=[]; summaries=[]; replay=[]; fieldout=[]; halfout=[]; kap=[]; maxerr=0.; maxpair=0.; maxscreen=0.
    for key,g in ag.groupby(KEY,sort=False):
        g=g.sort_values('Q');q=g.Q.to_numpy();lo,hi,h,method,rid,seg=key;w=int(hi-lo);c=(lo+hi)/2;base=dict(zip(KEY,key),width=w,center=c,root_segment=bool(g.root_segment.iloc[0]))
        if np.any(np.diff(q)!=1):raise ValueError('Noncontiguous segment')
        z=pg.get_group(key).sort_values(['Q','radius']);n=w//2
        if len(z)!=len(q)*n or not np.array_equal(z.Q.to_numpy().reshape(-1,n),np.repeat(q[:,None],n,axis=1)):raise ValueError('Pair support mismatch')
        L=z.L.to_numpy().reshape(-1,n);R=z.R.to_numpy().reshape(-1,n); LF=z.L_screen.to_numpy().reshape(-1,n);RF=z.R_screen.to_numpy().reshape(-1,n)
        column='J' if method=='three_point' else 'J_five_point';mult=1 if method=='three_point' else 4
        # Replay every primitive directly from the v3 parent, including the odd singleton.
        X=[]; XF=[]
        for k in range(lo,hi):
            v=prim.loc[(h,k),:].reindex(q);X.append(v[column].to_numpy());XF.append(v.arithmetic_floor.to_numpy()*mult)
        X=np.column_stack(X);XF=np.column_stack(XF)
        if not np.isfinite(X).all() or not np.isfinite(XF).all():raise ValueError('Incomplete primitive support')
        maxpair=max(maxpair,float(np.max(abs(L-X[:,:n][:,::-1]))),float(np.max(abs(R-X[:,-n:]))))
        maxscreen=max(maxscreen,float(np.max(abs(LF-XF[:,:n][:,::-1]))),float(np.max(abs(RF-XF[:,-n:]))))
        Z=X[:,n] if w%2 else np.zeros(len(q));ZF=XF[:,n] if w%2 else np.zeros(len(q));F=XF.sum(1); f=fields(L,R,Z);G=f['G'];gs=2*F; B=f['G_coarse'];B0=f['G_half'];E=f['defect']
        err=max(float(np.max(abs(G-g.G))),float(np.max(abs(f['G_rebuilt']-G))),float(np.max(abs(f['SL']+f['SR']+Z-g.S))),float(np.max(abs(gs-g.G_screen))))
        maxerr=max(maxerr,err)
        if max(maxerr,maxpair,maxscreen)>1e-15:raise ValueError('Parent replay mismatch')
        actual=roots(q,G,gs); coarse=roots(q,B,gs); halves=roots(q,B0,gs)
        # Half sums have their own primitive screens. Coarse G uses same conservative screen as full G.
        lroots=roots(q,f['SL'],LF.sum(1)); rroots=roots(q,f['SR'],RF.sum(1))
        for name,rs in [('left',lroots),('right',rroots),('half_margin',halves),('coarse_margin',coarse)]:
            for i,j,t,d in rs:halfout.append(dict(base,field=name,Q_event=t,direction=d,Q_left=q[i],Q_right=q[j]))
        old=eg.get_group(key).sort_values('Q_event') if key in eg.groups else ev.iloc[:0]
        if len(actual)!=len(old):raise ValueError('G event count replay mismatch')
        for (i,j,t,d),o in zip(actual,old.itertuples(index=False)):
            if abs(t-o.Q_event)>1e-7 or d!=o.direction or q[i]!=o.Q_left or q[j]!=o.Q_right:raise ValueError('G event replay mismatch')
            replay.append(dict(base,Q_event=t,delta=abs(t-o.Q_event)))
            # Match only when the ordered crossing topology is identical. No nearest-root claim if it is not.
            k=len([e for e in actual if e[2]<t]); same=len(actual)==len(coarse) and [e[3] for e in actual]==[e[3] for e in coarse]
            b=coarse[k] if same else None
            nearhalf=min([(abs(v[2]-t),name,v[2]) for name,rs in [('left',lroots),('right',rroots)] for v in rs],default=(np.nan,'none',np.nan))
            row=dict(base,Q_event=t,direction=d,Q_left=q[i],Q_right=q[j],match_status='ORDERED_MATCH' if same else 'TOPOLOGY_MISMATCH',Q_coarse=np.nan,shift=np.nan,predicted_shift=np.nan,prediction_abs_error=np.nan,baseline_slope=np.nan,defect_at_baseline=np.nan,same_unit_segment=False,nearest_half=nearhalf[1],nearest_half_Q=nearhalf[2],nearest_half_distance=nearhalf[0])
            half_same=len(actual)==len(halves) and [v[3] for v in actual]==[v[3] for v in halves]
            t_half=halves[k][2] if half_same else np.nan
            row.update(Q_half_margin=t_half,half_match_status='ORDERED_MATCH' if half_same else 'TOPOLOGY_MISMATCH',singleton_shift=(b[2]-t_half) if b else np.nan)
            for name in ['CP','CD','defect','Z','G_coarse','G_half','SL','SR']:row[name+'_at_event']=at(q,f[name],t)
            row['defect_at_event_screen']=at(q,4*F,t);row['defect_resolved']=abs(row['defect_at_event'])>row['defect_at_event_screen']
            # Primitive-interpolated reconstruction tests noncommutation of abs and interpolation.
            ii=np.array([np.interp(t,q,L[:,k]) for k in range(n)])[None,:]; jj=np.array([np.interp(t,q,R[:,k]) for k in range(n)])[None,:]; zz=np.array([at(q,Z,t)])
            pv=fields(ii,jj,zz);row['primitive_G_at_event']=float(pv['G'][0]);row['primitive_CP_at_event']=float(pv['CP'][0]);row['primitive_CD_at_event']=float(pv['CD'][0])
            pr=[v for v in piecewise_roots(q,L,R,Z,i,j) if v[1]==d];row['primitive_root_count_same_direction']=len(pr);row['primitive_root_nearest']=min(pr,key=lambda v:abs(v[0]-t))[0] if pr else np.nan
            if b:
                bi,bj,t0,bd=b; ix=min(len(q)-2,max(0,int(np.searchsorted(q,t0,side='right')-1))); slope=(G[ix+1]-G[ix])/(q[ix+1]-q[ix]); de=at(q,E,t0); actual0=at(q,G,t0)
                pred=-actual0/slope if slope!=0 else np.nan
                row.update(Q_coarse=t0,shift=t-t0,predicted_shift=pred,prediction_abs_error=abs(pred-(t-t0)),baseline_slope=slope,defect_at_baseline=de,coarse_residual_at_baseline=at(q,B,t0),same_unit_segment=bool(q[ix]<=t<=q[ix+1]))
            events.append(row)
        if base['root_segment']:
            ro=rg.loc[key]; t=float(ro.Q_root)
            if not(q[0]<=t<=q[-1]):raise ValueError('Collective root outside segment')
            r=dict(base,Q_root=t)
            for name,y in f.items():r[name+'_sample_interp']=at(q,y,t)
            ll=np.array([at(q,L[:,k],t) for k in range(n)])[None,:]; re=np.array([at(q,R[:,k],t) for k in range(n)])[None,:];zr=np.array([at(q,Z,t)])
            for name,y in fields(ll,re,zr).items():r[name+'_primitive_interp']=float(y[0])
            r['parent_root_G_error']=abs(r['G_primitive_interp']-ro.G)
            summaries.append(r)
        if not a.summary_only:fieldout.append(pd.DataFrame(dict(base,Q=q,**f,screen=F,G_screen=gs,defect_screen=4*F)))
    e=pd.DataFrame(events);s=pd.DataFrame(summaries);rp=pd.DataFrame(replay);he=pd.DataFrame(halfout)
    if len(e)!=r8['event_counts']['G'] or len(s)!=r8['root_rows'] or s.parent_root_G_error.max()>1e-15:raise ValueError('Incomplete event/root replay')
    for kind,table,col in [('observed_boundary',e,'Q_event'),('coarse_boundary',e.dropna(subset=['Q_coarse']),'Q_coarse'),('collective_root',s,'Q_root')]:
        for r in table.itertuples(index=False):
            t=getattr(r,col)
            for formula,C in [('constant',None),('11_over_12',11/12),('4pi_minus_1',1-1/(4*np.pi))]:
                for anchor,n in [('lower',r.W_lo),('center',r.center),('upper',r.W_hi)]:kap.append(dict(kind=kind,**{k:getattr(r,k) for k in KEY},Q=t,formula=formula,anchor=anchor,n=n,kappa=1/6 if C is None else 10*C*n/t,reference=1/6,implied_anchor=np.nan if C is None else t/(60*C)))
    for name,t in [('boundary_defects',e),('collective_root_defects',s),('parent_event_replay',rp),('subsystem_events',he),('kappa_postselection',pd.DataFrame(kap))]:t.to_csv(out/(name+'.csv'),index=False)
    if not a.summary_only:pd.concat(fieldout,ignore_index=True).to_csv(out/'coherence_fields.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
    if not a.no_plots and not a.summary_only:
        import plotly.express as px
        sel=e[(e.q_stride==1)&(e.method=='three_point')];px.scatter(sel,x='center',y='Q_event',color='width',symbol='direction',hover_data=['shift','CP_at_event','CD_at_event','Z_at_event','match_status'],title='Observed subsystem boundaries and coherence defects').write_html(str(out/'boundary_defects.html'))
    matched=e[e.match_status=='ORDERED_MATCH']; even=e[e.width%2==0]; odd=e[e.width%2==1]; nontriv=matched[~matched.same_unit_segment]
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v3_manifest_sha256=m3,v8_hashes_verified=len(h8),v3_hashes_verified=len(h3),aggregate_rows=len(ag),pair_rows=len(pa),event_rows=len(e),root_rows=len(s),max_field_replay_error=maxerr,max_primitive_replay_error=maxpair,max_screen_replay_error=maxscreen,max_event_replay_error=float(rp.delta.max()),max_collective_root_replay_error=float(s.parent_root_G_error.max()),even_events=len(even),odd_events=len(odd),even_half_coincident_own_screens=int((even.nearest_half_distance<1e-7).sum()),even_coarse_coincident_common_screen=int((even['shift'].abs()<1e-7).sum()),odd_coarse_coincident_common_screen=int((odd['shift'].abs()<1e-7).sum()),ordered_matches=len(matched),topology_mismatch=len(e)-len(matched),resolved_defect_events=int(e.defect_resolved.sum()),max_primitive_interpolation_root_shift=float((e.primitive_root_nearest-e.Q_event).abs().max()),median_shift_prediction_error=float(matched.prediction_abs_error.median()),max_shift_prediction_error=float(matched.prediction_abs_error.max()),non_same_segment_predictions=len(nontriv),non_same_segment_median_prediction_error=float(nontriv.prediction_abs_error.median()),primitive_bracket_unique_count=int((e.primitive_root_count_same_direction==1).sum()),summary_only=a.summary_only,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Same solver population and v7/v8 windows only; no independent solver error bound or dynamic stability claim','Defect identity is algebraic; G screen 2F, defect screen 4F conservative for inherited primitive arithmetic screens','Odd singleton included explicitly in coarse margin; odd coarse boundary need not be a half equilibrium','Ordered matching only for equal crossing counts and directions; not a physical continuation certificate','Local shift uses full sampled G slope at coarse root; same-segment interpolation is tautological; other predictions descriptive','Primitive piecewise-linear roots are interpolation diagnostics, not continuous physical roots','Kappa postselection only; no privileged anchor'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2));print(e[(e.W_lo==4)&(e.W_hi==12)][['q_stride','method','direction','Q_event','Q_coarse','shift','predicted_shift','defect_at_event','primitive_G_at_event']].to_string(index=False))
if __name__=='__main__':main()
