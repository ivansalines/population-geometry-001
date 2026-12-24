#!/usr/bin/env python3
"""Signed threshold contact geometry on authenticated v8 and v11 populations."""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']
EX=KEY+['i','j']
CHANNELS=['pp','pn','np','nn']
def sign(x,f):return np.where(x>f,1,np.where(x<-f,-1,0))
def intervals(a,b):
    lo=np.minimum(a,b);hi=np.maximum(a,b)
    return [(np.maximum(lo,0),np.maximum(hi,0)),(np.maximum(-hi,0),np.maximum(-lo,0))]
def geometry(a,b,c,d,fa,fb,fc,fd):
    # Endpoint bounds follow from monotonicity of min/max and clipping.
    l=intervals(a,b);r=intervals(c,d)
    ll=intervals(a-fa,b-fb);lh=intervals(a+fa,b+fb)
    rl=intervals(c-fc,d-fd);rh=intervals(c+fc,d+fd)
    # Negative half reverses the order of the endpoint bounds.
    lb=[ll[0],lh[1]];ub=[lh[0],ll[1]];rb=[rl[0],rh[1]];ru=[rh[0],rl[1]]
    gaps=[];ovs=[];lower=[];upper=[];eligible=[];poss=[];poss_gaps=[]
    for i,j in itertools.product(range(2),repeat=2):
        x,y=l[i];u,v=r[j];gap=np.minimum(y,v)-np.maximum(x,u);valid=(y>x)&(v>u)
        gaps.append(np.where(valid,gap,np.nan));ovs.append(np.where(valid,np.maximum(gap,0),0));eligible.append(valid)
        xl,yl=lb[i];xh,yh=ub[i];ul,vl=rb[j];uh,vh=ru[j]
        glo=np.minimum(yl,vl)-np.maximum(xh,uh);ghi=np.minimum(yh,vh)-np.maximum(xl,ul)
        pv=(yh>xl)&(vh>ul);poss.append(pv);poss_gaps.append(np.where(pv,ghi,-np.inf))
        lower.append(np.maximum(glo,0));upper.append(np.where(pv,np.maximum(ghi,0),0))
    gaps=np.stack(gaps,axis=-1);ovs=np.stack(ovs,axis=-1);eligible=np.stack(eligible,axis=-1)
    n=eligible.sum(-1);mx=np.max(np.where(eligible,gaps,-np.inf),axis=-1);mx=np.where(n>0,mx,np.nan)
    ov=ovs.sum(-1);low=np.stack(lower,axis=-1).sum(-1);high=np.stack(upper,axis=-1).sum(-1)
    possible=np.stack(poss,axis=-1).sum(-1);pg=np.stack(poss_gaps,axis=-1).max(-1)
    # 0 absent, 1 separated, 2 exact nominal contact, 3 overlapping.
    state=np.where(n==0,0,np.where(mx<0,1,np.where(mx==0,2,3)))
    # robust 0 absent support, 1 separated, 2 ambiguous (including contact), 3 overlap
    robust=np.where(low>0,3,np.where(possible==0,0,np.where(pg<0,1,2)))
    return dict(gaps=gaps,ovs=ovs,eligible=eligible,chi=mx,overlap=ov,overlap_lower=low,overlap_upper=high,state=state,robust=robust,possible_pairs=possible,n_pairs=n)
def exact_pwl(x0,x1):
    """All affine breakpoints for the folded signed intervals within one cell."""
    dx=x1-x0; bp=[0.,1.]
    for a,b in [(i,None) for i in range(4)]+list(itertools.combinations(range(4),2)):
        for s in ([1] if b is None else [-1,1]):
            v=x0[a]+(0 if b is None else s*x0[b]);d=dx[a]+(0 if b is None else s*dx[b])
            if d!=0:
                t=-v/d
                if 0<t<1:bp.append(float(t))
    bp=np.unique(bp); mid=(bp[:-1]+bp[1:])/2
    x=x0[None,:]+mid[:,None]*dx[None,:]
    g=geometry(*x.T,*np.zeros_like(x).T); active=g['overlap']>0
    # Midpoint classifications are exact within each nominal affine cell, up to float arithmetic.
    return bp,active

def runs(mask):
    starts=np.r_[0,np.flatnonzero(mask[1:]!=mask[:-1])+1];ends=np.r_[starts[1:]-1,len(mask)-1];return zip(starts,ends)
def selftest():
    def g(x):return geometry(*x,*[0.]*4)
    assert g([1.,2.,3.,4.])['state']==1
    assert g([1.,2.,2.,4.])['state']==2
    assert g([1.,3.,2.,4.])['overlap']==1
    assert g([-3.,2.,-2.,3.])['overlap']==9
    assert g([1.,1.,1.,4.])['state']==0
    bp,ac=exact_pwl(np.array([1.,2.,3.,4.]),np.array([1.,3.,2.,4.]));assert np.allclose(bp,[0,.5,1]) and list(ac)==[False,True]
    z=geometry(1.,2.,3.,4.,.1,.1,.1,.1);assert z['robust']==1 and z['overlap_upper']==0
    z=geometry(1.,3.,2.,4.,.1,.1,.1,.1);assert z['overlap_lower']<=1<=z['overlap_upper'] and z['robust']==3
    rng=np.random.default_rng(42);x=rng.normal(size=(200,4));f=rng.uniform(0,.3,size=x.shape);bnd=geometry(*x.T,*f.T)
    for _ in range(10):
        y=x+rng.uniform(-1,1,size=x.shape)*f;v=geometry(*y.T,*np.zeros_like(y).T)['overlap'];assert np.all(v>=bnd['overlap_lower']-1e-14) and np.all(v<=bnd['overlap_upper']+1e-14)
    print('SELF TEST PASS: separation, contact, absent support, folded overlap, bounds, primitive cell',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v8');p.add_argument('--parent-v11');p.add_argument('--out-dir',default='population_geometry_v12');p.add_argument('--summary-only',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--no-plots',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    if not a.parent_v8 or not a.parent_v11:p.error('Both authenticated parents required')
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz','aggregate_fields.csv.gz','sign_events.csv','run_report.json']);b11,h11,m11=authenticated(a.parent_v11,'exchange_fields.csv.gz',['exchange_fields.csv.gz','root_exchanges.csv','root_exchange_summary.csv','run_report.json','kappa_postselection.csv'])
    r8=json.loads(b8['run_report.json']);r11=json.loads(b11['run_report.json']);assert r11['v8_manifest_sha256']==m8,'Parent genealogy mismatch'
    pa=csv(b8['pair_fields.csv.gz'],True);ag=csv(b8['aggregate_fields.csv.gz'],True);ge=csv(b8['sign_events.csv']);ex=csv(b11['exchange_fields.csv.gz'],True);re=csv(b11['root_exchanges.csv']);rt=csv(b11['root_exchange_summary.csv']);kap=csv(b11['kappa_postselection.csv']);del b8,b11
    assert len(pa)==r8['pair_rows'] and len(ag)==r8['aggregate_rows'] and len(ex)==r11['exchange_evaluations'] and len(re)==r11['root_exchange_rows'] and len(rt)==r11['root_rows']
    for d,k in [(pa,KEY+['Q','radius']),(ag,KEY+['Q']),(ex,EX+['Q']),(re,EX),(rt,KEY)]:assert not d.duplicated(k).any(),'Duplicate parent key'
    pg=pa.groupby(KEY,sort=False);eg=ex.groupby(KEY,sort=False);rg=re.set_index(EX);rts=rt.set_index(KEY);gg={k:g.Q_event.to_numpy() for k,g in ge[ge.field=='G'].groupby(KEY,sort=False)}
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    fields=[];events=[];aruns=[];roots=[];sr=[];effective=[];example=[];counts={};errors={};nc=0;separation=[]
    def check(k,v):errors[k]=max(errors.get(k,0.),float(np.max(abs(v))))
    def count(**kw):
        for k,v in kw.items():counts[k]=counts.get(k,0)+int(np.sum(v))
    def flatten(g):return {**{k:g[k] for k in ['chi','overlap','overlap_lower','overlap_upper','state','robust','n_pairs','possible_pairs']},**{f'gap_{s}':g['gaps'][...,k] for k,s in enumerate(CHANNELS)},**{f'overlap_{s}':g['ovs'][...,k] for k,s in enumerate(CHANNELS)}}
    for key,agp in ag.groupby(KEY,sort=False):
        agp=agp.sort_values('Q');q=agp.Q.to_numpy();lo,hi,h,method,rid,seg=key;n=int(hi-lo)//2;bb=dict(zip(KEY,key),width=int(hi-lo),center=(lo+hi)/2,root_segment=bool(agp.root_segment.iloc[0]));z=pg.get_group(key).sort_values(['Q','radius']);ep=eg.get_group(key);assert np.all(np.diff(q)==1) and len(z)==len(q)*n and np.array_equal(z.Q.to_numpy().reshape(-1,n),np.repeat(q[:,None],n,axis=1))
        L,R,LF,RF=[z[k].to_numpy().reshape(-1,n) for k in ['L','R','L_screen','R_screen']];G=agp.G.to_numpy();GS=agp.G_sign.to_numpy();gf=agp.G_screen.to_numpy();edges=gg.get(key,np.array([]))
        for i,j in itertools.combinations(range(n),2):
            e=ep[(ep.i==i+1)&(ep.j==j+1)].sort_values('Q');assert np.array_equal(e.Q,q);X=e.X.to_numpy();F=e.X_screen.to_numpy();XS=e.X_sign.to_numpy();xx=np.column_stack([L[:,i],L[:,j],R[:,i],R[:,j]]);ff=np.column_stack([LF[:,i],LF[:,j],RF[:,i],RF[:,j]]);g=geometry(*xx.T,*ff.T);ov=g['overlap'];st=g['state'];rob=g['robust'];act=ov>0;res=XS!=0
            check('overlap',ov-e.threshold_overlap.to_numpy());check('exchange',X-2*np.sign(xx[:,0]-xx[:,1])*np.sign(xx[:,2]-xx[:,3])*ov);check('screen',F-2*gf);assert np.all(g['overlap_lower']<=ov+1e-18) and np.all(g['overlap_upper']>=ov-1e-18)
            count(samples=len(q),nominal_absent=st==0,nominal_separated=st==1,nominal_contact=st==2,nominal_overlap=st==3,robust_absent=rob==0,robust_separated=rob==1,robust_ambiguous=rob==2,robust_overlap=rob==3,resolved_exchange=res,positive_overlap_unresolved=act&~res,robust_overlap_unresolved=(rob==3)&~res,resolved_without_robust_overlap=res&(rob!=3),same_side_overlap=(g['ovs'][:,0]+g['ovs'][:,3])>0,cross_side_overlap=(g['ovs'][:,1]+g['ovs'][:,2])>0,both_channel_types=((g['ovs'][:,0]+g['ovs'][:,3])>0)&((g['ovs'][:,1]+g['ovs'][:,2])>0))
            for k,name in enumerate(CHANNELS):count(**{f'{name}_active':g['ovs'][:,k]>0})
            ib=dict(bb,i=i+1,j=j+1,radius_i=float(z.radius.iloc[i]),radius_j=float(z.radius.iloc[j]));separation.append(-g['chi'][st==1]);
            for k in np.flatnonzero(XS[:-1]!=XS[1:]):
                effective.append(dict(ib,Q_left=q[k],Q_right=q[k+1],X_sign_left=int(XS[k]),X_sign_right=int(XS[k+1]),overlap_left=ov[k],overlap_right=ov[k+1],geometry_left=int(st[k]),geometry_right=int(st[k+1]),G_sign_left=int(GS[k]),G_sign_right=int(GS[k+1])))
            if lo==3 and hi==7 and h==1 and method=='three_point':
                example.append(pd.DataFrame(dict(ib,Q=q,X=X,X_screen=F,X_sign=XS,G=G,G_sign=GS,**flatten(g))))
            sr.append(dict(ib,samples=len(q),nominal_overlap=int(act.sum()),resolved_exchange=int(res.sum()),robust_overlap=int((rob==3).sum()),nominal_contact=int((st==2).sum()),nominal_absent=int((st==0).sum()),nominal_separated=int((st==1).sum())))
            for s,t in runs(act):
                if not act[s]:continue
                idx=np.flatnonzero(res[s:t+1]);aruns.append(dict(ib,Q_first=q[s],Q_last=q[t],samples=int(t-s+1),left_censored=s==0,right_censored=t==len(q)-1,resolved_samples=len(idx),Q_first_resolved=q[s+idx[0]] if len(idx) else np.nan,Q_last_resolved=q[s+idx[-1]] if len(idx) else np.nan,leading_unresolved=int(idx[0]) if len(idx) else np.nan,trailing_unresolved=int(t-s-idx[-1]) if len(idx) else np.nan,peak_overlap=float(ov[s:t+1].max())))
            # Search all adjacent cells where endpoint order of x or |x| can change,
            # plus every observed overlap transition. Other cells have affine overlap.
            a0=xx[:-1];a1=xx[1:];cand=act[:-1]!=act[1:]
            for k in range(4):
                v=a0[:,k];w=a1[:,k];cand|=(np.sign(v)!=np.sign(w))
                for l in range(k+1,4):
                    for sgn in [-1,1]:cand|=np.sign(v+sgn*a0[:,l])!=np.sign(w+sgn*a1[:,l])
            for k in np.flatnonzero(cand):
                bp,ac=exact_pwl(xx[k],xx[k+1]);nc+=1
                # Record transitions across subcells including sample endpoints. Isolated
                # zero touches between active cells are separately checked at breakpoints.
                seq=np.r_[act[k],ac,act[k+1]];idx=np.flatnonzero(seq[1:]!=seq[:-1]);cell_events=[]
                for j0 in idx:
                    t0=bp[j0];direction=1 if seq[j0+1] else -1;cell_events.append((t0,direction,'ACTIVATION' if direction==1 else 'DEACTIVATION'))
                for j0 in range(1,len(bp)-1):
                    if ac[j0-1] and ac[j0]:
                        x=xx[k]+bp[j0]*(xx[k+1]-xx[k]);v=geometry(*x,*[0.]*4)['overlap'];scale=max(abs(x));
                        if v<=32*np.finfo(float).eps*scale:cell_events.append((bp[j0],0,'NOMINAL_ISOLATED_TOUCH_CANDIDATE'))
                for t0,direction,kind in cell_events:
                    qe=float(q[k]+t0);x=xx[k]+t0*(xx[k+1]-xx[k]);v=geometry(*x,*[0.]*4);gap=v['chi'];scale=max(abs(x));eps=32*np.finfo(float).eps*scale;gv=float(G[k]+t0*(G[k+1]-G[k]));fs=float(gf[k]+t0*(gf[k+1]-gf[k]));near=float(edges[np.argmin(abs(edges-qe))]) if len(edges) else np.nan
                    # One-sided slopes inside the neighboring affine subcells, not physical rates.
                    jbp=int(np.argmin(abs(bp-t0)));slopes=[]
                    for jn in [jbp-1,jbp+1]:
                        if 0<=jn<len(bp):
                            tm=(bp[jn]+t0)/2;xm=xx[k]+tm*(xx[k+1]-xx[k]);om=float(geometry(*xm,*[0.]*4)['overlap']);slopes.append((om-float(v['overlap']))/(tm-t0))
                        else:slopes.append(np.nan)
                    events.append(dict(ib,overlap_slope_left=slopes[0],overlap_slope_right=slopes[1],Q_left=q[k],Q_right=q[k+1],Q_contact=qe,direction=direction,kind=kind,endpoint_overlap_left=bool(act[k]),endpoint_overlap_right=bool(act[k+1]),endpoint_state_left=int(st[k]),endpoint_state_right=int(st[k+1]),endpoint_X_sign_left=int(XS[k]),endpoint_X_sign_right=int(XS[k+1]),hidden_cell=bool(act[k]==act[k+1]),contact_class='NONDEGENERATE_TOUCH' if np.isfinite(gap) and abs(gap)<=eps else ('DEGENERATE_OR_MIXED' if not np.isfinite(gap) else 'NUMERIC_OR_OTHER'),chi_at_contact=gap,overlap_at_contact=float(v['overlap']),G_interpolated=gv,G_sign_interpolated=int(sign(gv,fs)),nearest_G_event=near,delta_Q_G=qe-near))
            if not a.summary_only:fields.append(pd.DataFrame(dict(ib,Q=q,X=X,X_screen=F,X_sign=XS,G=G,G_sign=GS,**flatten(g))))
            if bb['root_segment']:
                t=float(rts.loc[key].Q_root);x=np.array([np.interp(t,q,k) for k in xx.T]);f0=np.array([np.interp(t,q,k) for k in ff.T]);v=geometry(*x,*f0);old=rg.loc[(*key,i+1,j+1)];xv=2*np.sign(x[0]-x[1])*np.sign(x[2]-x[3])*v['overlap'];check('root_X',xv-float(old.X));roots.append(dict(ib,Q_root=t,X=float(old.X),X_screen=float(old.X_screen),X_sign=int(old.X_sign),**{k:np.asarray(val).item() for k,val in flatten(v).items()}))
    assert counts['samples']==len(ex) and len(roots)==len(re) and max(errors.values())<1e-15,errors
    assert counts['nominal_absent']+counts['nominal_separated']+counts['nominal_contact']+counts['nominal_overlap']==len(ex)
    assert counts['nominal_absent']+counts['nominal_separated']+counts['nominal_contact']==r11['field_counts']['geometric_zero_overlap']
    assert counts['positive_overlap_unresolved']==r11['field_counts']['nonzero_overlap_unresolved']
    dfs={k:pd.DataFrame(v) for k,v in [('contact_events',events),('overlap_runs',aruns),('root_contact_geometry',roots),('segment_summary',sr),('resolved_exchange_transitions',effective)]}
    if example:dfs['w3_w7_contact_profile']=pd.concat(example,ignore_index=True)
    for k,d in dfs.items():d.to_csv(out/(k+'.csv'),index=False)
    kap.to_csv(out/'kappa_postselection.csv',index=False)
    if not a.summary_only:pd.concat(fields,ignore_index=True).to_csv(out/'contact_fields.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
    if not a.no_plots and not a.summary_only:
        import plotly.express as px
        d=dfs['contact_events'];d=d[(d.q_stride==1)&(d.method=='three_point')];px.scatter(d,x='Q_contact',y='center',color='kind',symbol='contact_class',hover_data=['W_lo','W_hi','i','j','G_sign_interpolated'],title='Nominal threshold contacts (parameter space)').write_html(str(out/'threshold_contact_geometry.html'))
    e=dfs['contact_events'];r=dfs['overlap_runs'];report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v11_manifest_sha256=m11,v8_hashes_verified=len(h8),v11_hashes_verified=len(h11),field_counts=counts,root_exchange_rows=len(roots),root_states=dfs['root_contact_geometry'].state.value_counts().sort_index().to_dict(),separation_quantiles=dict(zip(['min','p05','median','p95','max'],np.quantile(np.concatenate(separation),[0,.05,.5,.95,1]).tolist())),resolved_exchange_transitions=len(effective),candidate_cells_examined=nc,event_rows=len(e),event_kinds=e.kind.value_counts().to_dict(),event_contact_classes=e.contact_class.value_counts().to_dict(),event_G_sign=e.G_sign_interpolated.value_counts().to_dict(),hidden_cell_events=int(e.hidden_cell.sum()),overlap_runs=len(r),runs_without_resolved_exchange=int((r.resolved_samples==0).sum()),runs_left_censored=int(r.left_censored.sum()),runs_right_censored=int(r.right_censored.sum()),replay_max_errors=errors,summary_only=a.summary_only,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Fixed halves and inherited windows; parameter-space geometry, not physical activation or time','Four folded threshold intersections; zero-length intervals excluded from nominal contact','Endpoint bounds conditional on inherited arithmetic screens, not solver uncertainty bounds; independent interval enclosure conservative','Contact events are nominal piecewise-linear primitive interpolation; floating-point isolated touches are candidates, not certificates','Only adjacent Q cells within existing contiguous support; no extrapolation; event G is interpolated aggregate, not a primitive reconstruction','Events may be duplicated across neighboring cells and overlapping windows; censored runs retained','One-sided overlap slopes are nominal affine-cell derivatives with respect to Q; resolved exchange transitions are sampled brackets','Kappa copied unchanged, postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
