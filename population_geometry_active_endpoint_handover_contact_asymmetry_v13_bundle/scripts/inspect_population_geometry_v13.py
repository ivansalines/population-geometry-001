#!/usr/bin/env python3
"""Active endpoint handovers and exact slope-moment decomposition of nominal affine lobes."""
import argparse,itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
from parent_v12_reference import geometry,KEY,EX,CHANNELS
NAMES={0:'ZERO',1:'Li',2:'Lj',3:'Ri',4:'Rj',-1:'-Li',-2:'-Lj',-3:'-Ri',-4:'-Rj'}
# Label 0 is the structural clipping endpoint, not a primitive.
COEF=np.zeros((9,4));
for j in range(1,5):COEF[j,j-1]=1;COEF[-j,j-1]=-1

def selectors(x):
    n=len(x); ends=[]
    for i,j in [(0,1),(2,3)]:
        sides=[]
        for s in [1,-1]:
            a=s*x[:,i];b=s*x[:,j];lo=np.minimum(a,b);hi=np.maximum(a,b)
            l=np.where(lo>0,np.where(a<=b,s*(i+1),s*(j+1)),0)
            h=np.where(hi>0,np.where(a>=b,s*(i+1),s*(j+1)),0)
            sides.append((np.maximum(lo,0),np.maximum(hi,0),l,h))
        ends.append(sides)
    lower=[];upper=[];ov=[]
    for l,r in itertools.product(*ends):
        lo=np.maximum(l[0],r[0]);hi=np.minimum(l[1],r[1]);active=hi>lo
        lower.append(np.where(l[0]>=r[0],l[2],r[2]));upper.append(np.where(l[1]<=r[1],l[3],r[3]));ov.append(np.maximum(hi-lo,0))
    low=np.stack(lower,axis=1);high=np.stack(upper,axis=1);ov=np.stack(ov,axis=1);act=ov>0
    c=(COEF[high]-COEF[low])*act[:,:,None]
    return low,high,ov,act,c

def subdivide(q,x):
    x0=x[:-1];dx=np.diff(x,axis=0);n=len(dx);cuts=[np.zeros(n),np.ones(n)]
    for i,j in [(i,None) for i in range(4)]+list(itertools.combinations(range(4),2)):
        for s in ([1] if j is None else [-1,1]):
            v=x0[:,i]+(0 if j is None else s*x0[:,j]);d=dx[:,i]+(0 if j is None else s*dx[:,j]);t=np.divide(-v,d,out=np.full(n,2.),where=d!=0);cuts.append(np.where((t>0)&(t<1),t,1.))
    bp=np.sort(np.stack(cuts,axis=1),axis=1);w=np.diff(bp,axis=1);k,j=np.nonzero(w>1e-13);left=bp[k,j];right=bp[k,j+1];mid=(left+right)/2
    X=x0[k]+mid[:,None]*dx[k];lo,hi,ov,act,c=selectors(X);rates=dx[k]/np.diff(q)[k,None];s=np.einsum('nci,ni->nc',c,rates);ql=q[k]+left*np.diff(q)[k];qr=q[k]+right*np.diff(q)[k]
    return dict(k=k,ql=ql,qr=qr,mid=(ql+qr)/2,lo=lo,hi=hi,ov=ov,act=act,c=c,rates=rates,s=s,skipped=int(((w>0)&(w<=1e-13)).sum()))

def jumps(d):
    c=d['c'];r=d['rates'];a=d['act'];dc=c[1:]-c[:-1];dr=r[1:]-r[:-1];meanr=(r[1:]+r[:-1])/2;meanc=(c[1:]+c[:-1])/2
    sel=np.einsum('nci,ni->nc',dc,meanr);prim=np.einsum('nci,ni->nc',meanc,dr);persist=a[1:]&a[:-1];handover=sel*persist;birth=sel*~persist;actual=np.diff(d['s'],axis=0)
    return handover,birth,prim,actual

def labels(lo,hi,act):return ';'.join(f'{CHANNELS[j]}:{NAMES[int(lo[j])]}>{NAMES[int(hi[j])]}' for j in range(4) if act[j])
def selftest():
    q=np.arange(3.);x=np.array([[1.,4.,3.,5.],[1.,5.,2.,4.],[1.,3.,2.,4.]])
    d=subdivide(q,x);h,b,p,a=jumps(d);assert np.max(abs(a-h-b-p))<1e-14
    lo,hi,o,ac,c=selectors(x);assert np.allclose(o,geometry(*x.T,*np.zeros_like(x).T)['ovs'])
    # Triangular asymmetric lobe: zero endpoints, slopes +2 and -1.
    t=np.array([0.,1.,3.]);ds=-3.;assert abs(-2/(t[-1]-t[0])*(t[1]-1.5)*ds-(1-2))<1e-14
    rng=np.random.default_rng(42);x=rng.normal(size=(500,4));assert np.allclose(selectors(x)[2],geometry(*x.T,*np.zeros_like(x).T)['ovs'])
    print('SELF TEST PASS: folded endpoint selectors, symmetric slope split, asymmetric moment identity',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v8');p.add_argument('--parent-v12');p.add_argument('--out-dir',default='population_geometry_v13');p.add_argument('--self-test',action='store_true');p.add_argument('--summary-only',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    if not a.parent_v8 or not a.parent_v12:p.error('Authenticated v8 and v12 required')
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz','run_report.json']);b12,h12,m12=authenticated(a.parent_v12,'contact_fields.csv.gz',['contact_fields.csv.gz','contact_events.csv','run_report.json','kappa_postselection.csv']);r12=json.loads(b12['run_report.json']);assert r12['v8_manifest_sha256']==m8
    pa=csv(b8['pair_fields.csv.gz'],True);f=csv(b12['contact_fields.csv.gz'],True);ev=csv(b12['contact_events.csv']);kap=csv(b12['kappa_postselection.csv']);del b8,b12
    assert not pa.duplicated(KEY+['Q','radius']).any() and not f.duplicated(EX+['Q']).any()
    assert len(f)==r12['field_counts']['samples'] and len(ev)==r12['event_rows']
    pg=pa.groupby(KEY,sort=False);fg=f.groupby(EX,sort=False);eg={k:g for k,g in ev.groupby(EX,sort=False)}
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    events=[];lobes=[];contacts=[];summary=[];examples=[];fields=[];err={};counts={}
    def ck(k,x):err[k]=max(err.get(k,0.),float(np.max(np.abs(x))) if np.size(x) else 0.)
    def cnt(**kw):
        for k,v in kw.items():counts[k]=counts.get(k,0)+int(v)
    for key,g in fg:
        g=g.sort_values('Q');q=g.Q.to_numpy();assert np.all(np.diff(q)==1);i,j=key[-2:];z=pg.get_group(key[:-2]).sort_values(['Q','radius']);n=int(key[1]-key[0])//2;assert len(z)==len(q)*n and np.array_equal(z.Q.to_numpy().reshape(-1,n),np.repeat(q[:,None],n,axis=1));L,R=[z[c].to_numpy().reshape(-1,n) for c in ['L','R']];x=np.column_stack([L[:,i-1],L[:,j-1],R[:,i-1],R[:,j-1]]);bb=dict(zip(EX,key),center=(key[0]+key[1])/2,width=int(key[1]-key[0]));lo,hi,ov,ac,c=selectors(x);ck('sample_channel_overlap',ov-g[['overlap_'+ch for ch in CHANNELS]].to_numpy());ck('sample_total_overlap',ov.sum(1)-g.overlap.to_numpy());cnt(samples=len(q))
        if len(q)<2:continue
        d=subdivide(q,x);h,b,p0,actual=jumps(d);s=d['s'].sum(1);active=d['act'].any(1);jumpsum=actual.sum(1);ck('jump_split',actual-h-b-p0);ck('subcell_contiguity',d['ql'][1:]-d['qr'][:-1]);cnt(subcells=len(s),skipped_tiny_subcells=d['skipped'])
        # Endpoint changes only on persistent positive channels. Changes on zero channels are excluded.
        persist=d['act'][1:]&d['act'][:-1];lc=(d['lo'][1:]!=d['lo'][:-1])&persist;uc=(d['hi'][1:]!=d['hi'][:-1])&persist;sw=lc|uc;chchange=d['act'][1:]!=d['act'][:-1];knot=d['k'][1:]!=d['k'][:-1];boundary=d['ql'][1:];ratechange=np.any(d['rates'][1:]!=d['rates'][:-1],axis=1);internal=active[1:]&active[:-1];cnt(handover_boundaries=np.sum(sw.any(1)),handover_channels=np.sum(sw),lower_handovers=lc.sum(),upper_handovers=uc.sum(),handover_inside_cell=np.sum(sw.any(1)&~knot),handover_at_sample_knot=np.sum(sw.any(1)&knot),channel_change_internal=np.sum(chchange.any(1)&internal),primitive_only_internal=np.sum(internal&ratechange&~sw.any(1)&~chchange.any(1)))
        # Contact transitions in continuous nominal interpolant, compared to v12.
        pe=eg.get(key,pd.DataFrame());touch=pe[pe.direction==0] if len(pe) else pe;trans=np.flatnonzero(active[1:]!=active[:-1]);used=set()
        for t in trans:
            direction=1 if active[t+1] else -1;Q=float(boundary[t]);side=t+1 if direction==1 else t;old=pe[pe.direction==direction] if len(pe) else pe;match=None
            if len(old):
                k0=int(np.argmin(abs(old.Q_contact.to_numpy()-Q)));row=old.iloc[k0];dist=abs(float(row.Q_contact)-Q)
                if dist<1e-8:match=row;used.add(row.name);ck('contact_Q',dist);ck('contact_active_slope',s[side]-float(row.overlap_slope_right if direction==1 else row.overlap_slope_left))
            contacts.append(dict(bb,Q_contact=Q,direction=direction,active_labels=labels(d['lo'][side],d['hi'][side],d['act'][side]),active_slope=s[side],parent_matched=match is not None,parent_class=match.contact_class if match is not None else 'UNMATCHED'))
        cnt(parent_directed_contacts=int((pe.direction!=0).sum()) if len(pe) else 0,matched_directed_contacts=len(used),reconstructed_directed_contacts=len(trans),parent_isolated_candidates=len(touch))
        # Store all effective selector changes, channel changes, and sample-knot rate changes in active region.
        for t in np.flatnonzero(internal&(sw.any(1)|chchange.any(1)|ratechange)):
            events.append(dict(bb,Q_event=boundary[t],sample_knot=bool(knot[t]),lower_switches=int(lc[t].sum()),upper_switches=int(uc[t].sum()),channel_changes=int(chchange[t].sum()),before=labels(d['lo'][t],d['hi'][t],d['act'][t]),after=labels(d['lo'][t+1],d['hi'][t+1],d['act'][t+1]),slope_before=s[t],slope_after=s[t+1],handover_jump=h[t].sum(),channel_jump=b[t].sum(),primitive_jump=p0[t].sum(),total_jump=jumpsum[t]))
        starts=np.r_[0,np.flatnonzero(active[1:]!=active[:-1])+1];ends=np.r_[starts[1:]-1,len(s)-1]
        for st,en in zip(starts,ends):
            if not active[st]:continue
            left=float(d['ql'][st]);right=float(d['qr'][en]);W=right-left;op=float(s[st]);cl=float(-s[en]);censored=st==0 or en==len(s)-1;isolated=bool(len(touch) and ((touch.Q_contact>left)&(touch.Q_contact<right)).any());valid=not censored and not isolated and op>0 and cl>0 and W>0
            # Moment identity follows from integral of the slope being zero on a closed lobe.
            sl=slice(st,en);weights=-2*(boundary[sl]-(left+right)/2)/W;hm=float(weights@h[sl].sum(1));bm=float(weights@b[sl].sum(1));pm=float(weights@p0[sl].sum(1));area=float(np.dot(s[st:en+1],d['qr'][st:en+1]-d['ql'][st:en+1]));res=cl-op-hm-bm-pm
            if valid:ck('closed_lobe_slope_moment',res);ck('closed_lobe_integral_of_slope',area)
            lobes.append(dict(bb,Q_open=left,Q_close=right,width_Q=W,left_censored=st==0,right_censored=en==len(s)-1,isolated_touch_candidate=isolated,valid_moment=valid,opening_slope=op,closing_slope=cl,asymmetry_ratio=cl/op if op>0 else np.nan,slope_difference=cl-op,moment_handover=hm,moment_channel=bm,moment_primitive=pm,moment_residual=res,integral_slope=area,handovers=int(sw[sl].any(1).sum()),lower_handovers=int(lc[sl].sum()),upper_handovers=int(uc[sl].sum()),channel_changes=int(chchange[sl].any(1).sum()),primitive_knots=int(ratechange[sl].sum()),opening_labels=labels(d['lo'][st],d['hi'][st],d['act'][st]),closing_labels=labels(d['lo'][en],d['hi'][en],d['act'][en])))
        summary.append(dict(bb,samples=len(q),subcells=len(s),active_subcells=int(active.sum()),handover_boundaries=int(sw.any(1).sum()),inside_cell=int((sw.any(1)&~knot).sum()),at_sample_knot=int((sw.any(1)&knot).sum()),internal_channel_changes=int((chchange.any(1)&internal).sum())))
        if key[0:2]==(3,7):
            for k in np.flatnonzero(active):examples.append(dict(bb,Q_left=d['ql'][k],Q_right=d['qr'][k],overlap_mid=d['ov'][k].sum(),slope=s[k],labels=labels(d['lo'][k],d['hi'][k],d['act'][k])))
        if not a.summary_only:
            m=np.flatnonzero(active);fields.append(pd.DataFrame(dict(bb,Q_left=d['ql'][m],Q_right=d['qr'][m],overlap_mid=d['ov'][m].sum(1),slope=s[m],**{f'lower_{ch}':d['lo'][m,k] for k,ch in enumerate(CHANNELS)},**{f'upper_{ch}':d['hi'][m,k] for k,ch in enumerate(CHANNELS)},**{f'active_{ch}':d['act'][m,k] for k,ch in enumerate(CHANNELS)})))
    assert counts['samples']==len(f) and err['sample_channel_overlap']<1e-18 and err['jump_split']<1e-18
    frames={k:pd.DataFrame(v) for k,v in [('endpoint_handovers',events),('lobe_asymmetry',lobes),('contact_endpoint_replay',contacts),('segment_summary',summary),('w3_w7_active_subcells',examples)]}
    for k,d in frames.items():d.to_csv(out/(k+'.csv'),index=False)
    kap.to_csv(out/'kappa_postselection.csv',index=False)
    if not a.summary_only:
        pd.concat(fields,ignore_index=True).to_csv(out/'active_subcells.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
        import plotly.express as px
        d=frames['lobe_asymmetry'];d=d[d.valid_moment];px.scatter(d,x='Q_open',y='asymmetry_ratio',color='handovers',hover_data=['W_lo','W_hi','q_stride','method','Q_close','moment_handover','moment_channel','moment_primitive'],log_y=True,title='Nominal contact asymmetry and endpoint handovers').write_html(str(out/'endpoint_handover_geometry.html'))
    l=frames['lobe_asymmetry'];v=l[l.valid_moment];report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v12_manifest_sha256=m12,v8_hashes_verified=len(h8),v12_hashes_verified=len(h12),counts=counts,lobes=len(l),valid_closed_lobes=len(v),closed_with_handover=int((v.handovers>0).sum()),closed_with_channel_changes=int((v.channel_changes>0).sum()),isolated_touch_lobes=int(l.isolated_touch_candidate.sum()),replay_max_errors=err,summary_only=a.summary_only,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Nominal piecewise-linear interpolation of v8 primitives, not physical rates or independent solver validation','Fixed windows and pairings; tied endpoints use deterministic labels, handovers are nominal not certified','Subcells of fractional length <=1e-13 omitted; isolated-touch candidates excluded from closed moment budget','Symmetric product split is a convention, not a causal counterfactual; signed contributions may cancel','Only complete uncensored lobes with positive opening and closing slopes enter moment identity; no extrapolation','Kappa copied unchanged, postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
