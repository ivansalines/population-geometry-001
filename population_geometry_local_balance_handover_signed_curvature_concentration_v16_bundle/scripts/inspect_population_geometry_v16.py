#!/usr/bin/env python3
"""Local balance handover and signed curvature concentration; nominal affine population."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha
from primitive_reference_v15 import KEY,EX,interp,overlap
QTOL=1e-8 # coordinate matching only, not a physical uncertainty

def zero_crossings(q,p):
    # Return isolated sign-changing roots only; exclude zero intervals and tangencies.
    a,b=p[:-1],p[1:]; idx=np.flatnonzero(a*b<0)
    roots=list(q[idx]-a[idx]*(q[idx+1]-q[idx])/(b[idx]-a[idx]))
    for k in np.flatnonzero(p==0):
        if 0<k<len(p)-1 and p[k-1]*p[k+1]<0: roots.append(q[k])
    return np.array(sorted(roots),float)

def nearest(x,r):
    if not len(r):return np.full(len(x),np.nan),np.full(len(x),np.inf)
    j=np.argmin(abs(x[:,None]-r[None,:]),axis=1);return r[j],abs(x-r[j])

def branch(v):
    # L_i,L_j,R_i,R_j. Opposite halves, same orientation, ordered magnitudes.
    a,b,c,d=v.T; P=np.column_stack([a+c,b+d]); D=np.column_stack([c-a,d-b]); gap=abs(abs(D[:,1])-abs(D[:,0]));
    valid=(a*c<0)&(b*d<0)&(a*b>0)&((abs(b)-abs(a))*(abs(d)-abs(c))>=0)
    return valid,P,D,gap,(gap-abs(P[:,0])-abs(P[:,1]))/2

def selftest():
    v=np.array([[-1,-4,2,5],[-2,-5,1,4],[1,4,-2,-5],[-1,-4,5,2]],float)
    ok,p,d,g,y=branch(v);assert ok.tolist()==[True,True,True,False];assert np.allclose(overlap(v).sum(1)[ok],np.maximum(y[ok],0))
    assert np.allclose(zero_crossings(np.arange(5.),np.array([-1.,0.,1.,-1.,0.])),[1,2.5])
    assert len(zero_crossings(np.arange(4.),np.array([-1.,0.,0.,1.])))==0
    # A single isolated P crossing produces a negative slope jump -|P'|.
    v=np.array([[-1.5,-4,2.5,4.5],[-2.5,-4,1.5,4.5]])
    # Synthetic local identity and cusp slope checked with an explicit symmetric pair.
    v=np.array([[-1.,-4.,3.,5.],[-2.,-4.,2.,5.],[-3.,-4.,1.,5.]])
    ok,p,d,g,y=branch(v);assert ok.all() and np.allclose(overlap(v).sum(1),y) and np.isclose(np.diff(y,2)[0],-2)
    print('SELF TEST PASS: sign/order domain, overlap identity, isolated balance roots, cusp jump',flush=True)

def main():
    ap=argparse.ArgumentParser();
    for k in [8,13,15]:ap.add_argument(f'--parent-v{k}')
    ap.add_argument('--out-dir',default='population_geometry_v16');ap.add_argument('--self-test',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()),'Output must be empty'
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz'])
    b13,h13,m13=authenticated(a.parent_v13,'active_subcells.csv.gz',['active_subcells.csv.gz','endpoint_handovers.csv','run_report.json'])
    b15,h15,m15=authenticated(a.parent_v15,'lobe_triangle_geometry.csv',['lobe_triangle_geometry.csv','matched_lobe_persistence.csv','kappa_postselection.csv','run_report.json'])
    assert json.loads(b13['run_report.json'])['v8_manifest_sha256']==m8
    rep=json.loads(b15['run_report.json']);assert rep['v8_manifest_sha256']==m8 and rep['v13_manifest_sha256']==m13
    pa=csv(b8['pair_fields.csv.gz'],True);cells=csv(b13['active_subcells.csv.gz'],True);ev=csv(b13['endpoint_handovers.csv']);f=csv(b15['lobe_triangle_geometry.csv']);assert f.lobe_id.is_unique
    pg=pa.groupby(KEY,sort=False);cg=cells.groupby(EX,sort=False);eg=ev.groupby(EX,sort=False);cache={};rows=[];events=[];balance=[];err={}
    def ck(k,v):err[k]=max(err.get(k,0.),float(abs(v)))
    for r in f.itertuples(index=False):
        key=tuple(getattr(r,k) for k in KEY);ex=key+(r.i,r.j);A,B=r.Q_open,r.Q_close;W=B-A
        if key not in cache:
            z=pg.get_group(key).sort_values(['Q','radius']);n=int(r.width)//2;q=z.Q.to_numpy().reshape(-1,n)[:,0];assert np.all(np.diff(q)==1)
            L=z.L.to_numpy().reshape(-1,n);R=z.R.to_numpy().reshape(-1,n);roots=[zero_crossings(q,L[:,j]+R[:,j]) for j in range(n)];cache[key]=(q,L,R,roots)
        q,L,R,roots=cache[key];p=np.column_stack([L[:,r.i-1],L[:,r.j-1],R[:,r.i-1],R[:,r.j-1]])
        ri,rj=roots[r.i-1],roots[r.j-1];ri=ri[(ri>A+QTOL)&(ri<B-QTOL)];rj=rj[(rj>A+QTOL)&(rj<B-QTOL)]
        c=cg.get_group(ex);c=c[(c.Q_left>=A)&(c.Q_right<=B)].sort_values('Q_left');assert len(c)>0 and c.Q_left.iloc[0]==A and c.Q_right.iloc[-1]==B
        l=c.Q_left.to_numpy();u=c.Q_right.to_numpy();d=u-l;s=c.slope.to_numpy();mid=c.overlap_mid.to_numpy();scale=max(mid.max(),1e-30);k=np.r_[l,u[-1]];y=np.r_[mid-s*d/2,(mid+s*d/2)[-1]];assert np.max(abs(y[[0,-1]]))/scale<1e-8
        # All selector subcells are affine. Check branch eligibility at midpoint, and identity at both endpoints.
        vl,vu,vm=interp(q,p,l),interp(q,p,u),interp(q,p,(l+u)/2)
        ok,_,_,_,_=branch(vm);_,pl,dl,gl,fl=branch(vl);_,pu,du,gu,fu=branch(vu)
        # v13 partitions at signed primitive crossings, skipping tiny cuts; check affine consistency.
        # Midpoint domain must also hold at quarter points; require endpoint linearity of |P| and |D| gap.
        o1,*_=branch(interp(q,p,l+d*.25));o2,*_=branch(interp(q,p,l+d*.75));ok &= o1&o2
        _,pm,dm,gm,fm=branch(vm)
        ae=np.maximum(abs(pl)+abs(pu),1e-30);linear=(np.all(abs((abs(pl)+abs(pu))/2-abs(pm))<=1e-9*ae,axis=1)) & (abs((gl+gu)/2-gm)<=1e-9*np.maximum(gl+gu,1e-30))
        ok &= linear
        exact=np.maximum(np.maximum(abs(np.maximum(fl,0)-(mid-s*d/2)),abs(np.maximum(fu,0)-(mid+s*d/2))),abs(np.maximum(fm,0)-mid))/scale
        if ok.any():ck('admissible_profile_rel',exact[ok].max());assert exact[ok].max()<1e-8
        terms=np.column_stack([(gu-gl)/(2*d),-(abs(pu[:,0])-abs(pl[:,0]))/(2*d),-(abs(pu[:,1])-abs(pl[:,1]))/(2*d)])
        # Very short subcells can amplify endpoint roundoff; use a relative slope screen for derivative attribution.
        slope_err=abs(terms.sum(1)-s);sscale=max(abs(s).max(),1e-30);stable=ok&(slope_err<=1e-7*sscale)
        if stable.any():ck('admissible_slope_rel',slope_err[stable].max()/sscale)
        loc=u[:-1];jumps=np.diff(s);act=abs(jumps);neg=np.maximum(-jumps,0);pos=np.maximum(jumps,0);tot=act.sum();nt=neg.sum();pt=pos.sum();_,di=nearest(loc,ri);_,dj=nearest(loc,rj);hit=(di<=QTOL)|(dj<=QTOL);both=stable[:-1]&stable[1:];dt=np.diff(terms,axis=0);errj=abs(dt.sum(1)-jumps)
        if both.any():ck('jump_split_rel',errj[both].max()/sscale)
        # Authenticate event metadata against independently differenced cell slopes.
        hand=np.zeros(len(loc),bool);channel=hand.copy();hk=np.zeros(len(loc));ch=hk.copy();pr=hk.copy();seen=hand.copy()
        if ex in eg.groups:
            e=eg.get_group(ex);e=e[(e.Q_event>A)&(e.Q_event<B)]
            for v in e.itertuples(index=False):
                j=int(np.argmin(abs(loc-v.Q_event))) if len(loc) else -1
                assert j>=0 and abs(loc[j]-v.Q_event)<=QTOL and not seen[j];seen[j]=True;hand[j]=v.lower_switches+v.upper_switches>0;channel[j]=v.channel_changes>0;hk[j]=v.handover_jump;ch[j]=v.channel_jump;pr[j]=v.primitive_jump
                ck('parent_event_jump_rel',(v.total_jump-jumps[j])/sscale)
        assert np.max(abs(hk+ch+pr-jumps),initial=0)/sscale<1e-8
        # Peak matching is nominal geometry; all tied knots retained with a separate height tolerance.
        peak=y.max();pk=k[abs(y-peak)<=1e-10*peak];allr=np.unique(np.r_[ri,rj]);_,pd0=nearest(pk,allr);peak_hit=bool(np.any(pd0<=QTOL));strict_peak=(s[:-1]>0)&(s[1:]<0)
        cusp=hit&both&~((di<=QTOL)&(dj<=QTOL))&(abs(loc-np.round(loc))>QTOL)
        # Single-root, non-sample-knot cusp: background = gap derivative + other residual derivative.
        for j in np.flatnonzero(cusp):
            which=1 if di[j]<=QTOL else 2;other=3-which;bg=terms[j,0]+terms[j,other];amp=abs(terms[j,which]);pred=abs(bg)<amp
            # Three-state classifier: equality is a marginal/flat side, not a strict peak.
            tol=1e-8*sscale; margin=amp-abs(bg); predicted="MARGINAL" if abs(margin)<=tol else ("MAXIMUM" if margin>0 else "NON_MAXIMUM"); observed="MAXIMUM" if s[j]>tol and s[j+1]<-tol else ("MARGINAL" if s[j]>=-tol and s[j+1]<=tol else "NON_MAXIMUM")
            ck('isolated_cusp_jump_rel',(jumps[j]+2*amp)/sscale)
            balance.append(dict(lobe_id=r.lobe_id,Q_event=loc[j],pair='i' if which==1 else 'j',background_slope=bg,cusp_half_jump=amp,background_over_cusp=abs(bg)/amp if amp else np.nan,predicted_local_max=bool(pred),observed_strict_local_max=bool(strict_peak[j]),prediction_agrees=bool(pred==strict_peak[j]),margin=margin,slope_before=s[j],slope_after=s[j+1],slope_tolerance=tol,predicted_class=predicted,observed_class=observed,class_agrees=predicted==observed))
        for j in range(len(loc)):
            events.append(dict(lobe_id=r.lobe_id,Q_event=loc[j],x=(loc[j]-A)/W,jump=jumps[j],balance_i=di[j]<=QTOL,balance_j=dj[j]<=QTOL,handover=hand[j],channel_change=channel[j],sample_knot=abs(loc[j]-round(loc[j]))<=QTOL,strict_local_max=strict_peak[j],global_peak=bool(abs(y[j+1]-peak)<=1e-10*peak),branch_both=both[j],gap_jump=dt[j,0] if both[j] else np.nan,Pi_jump=dt[j,1] if both[j] else np.nan,Pj_jump=dt[j,2] if both[j] else np.nan,handover_jump=hk[j],channel_jump=ch[j],primitive_jump=pr[j]))
        def frac(v,m):return float(v[m].sum()/v.sum()) if v.sum()>0 else np.nan
        qneg=float(loc@neg/nt) if nt else np.nan;qpos=float(loc@pos/pt) if pt else np.nan
        row=r._asdict();row.update(balance_i_roots=len(ri),balance_j_roots=len(rj),balance_i_Q=';'.join(map(str,ri)),balance_j_Q=';'.join(map(str,rj)),peak_tied_knots=len(pk),peak_balance_match=peak_hit,peak_balance_distance=float(pd0.min()) if len(pd0) and len(allr) else np.nan,peak_all_ties_match=bool(len(allr) and np.all(pd0<=QTOL)),branch_width_fraction=float(d[ok].sum()/W),branch_area_fraction=frac(mid*d,ok),stable_branch_width_fraction=float(d[stable].sum()/W),negative_jump=nt,positive_jump=pt,Q_negative=qneg,Q_positive=qpos,negative_balance_fraction=frac(neg,hit),positive_balance_fraction=frac(pos,hit),negative_handover_fraction=frac(neg,hand),negative_balance_handover_fraction=frac(neg,hit&hand),negative_branch_fraction=frac(neg,both),negative_central_fraction=frac(neg,abs((loc-A)/W-.5)<=.1),positive_central_fraction=frac(pos,abs((loc-A)/W-.5)<=.1),balance_handover_events=int((hit&hand).sum()),handover_events=int(hand.sum()),balance_events=int(hit.sum()),strict_local_maxima=int(strict_peak.sum()),balance_strict_local_maxima=int((hit&strict_peak).sum()),negative_gap_jump_sum=float(np.maximum(-dt[both,0],0).sum()),negative_P_jump_sum=float(np.maximum(-dt[both,1:],0).sum()),positive_gap_jump_sum=float(np.maximum(dt[both,0],0).sum()),positive_P_jump_sum=float(np.maximum(dt[both,1:],0).sum()))
        rows.append(row)
    F=pd.DataFrame(rows);E=pd.DataFrame(events);C=pd.DataFrame(balance);F.to_csv(out/'lobe_balance_geometry.csv',index=False);E.to_csv(out/'signed_curvature_events.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1});C.to_csv(out/'isolated_balance_cusps.csv',index=False)
    G=[]
    for key,g in F[F.root_inside].groupby(KEY,sort=False):
        n=int(g.width.iloc[0])//2;expected=n*(n-1)//2;allroots=sorted(set(float(t) for c in ['balance_i_Q','balance_j_Q'] for v in g[c] for t in v.split(';') if t));row=dict(zip(KEY,key));row.update(center=g.center.iloc[0],width=g.width.iloc[0],Q_root=g.Q_root.iloc[0],coverage=len(g),expected_pairs=expected,complete=len(g)==expected,distinct_balance_positions=len(allroots),balance_span=max(allroots)-min(allroots) if allroots else np.nan,Q50_span=g.Q50.max()-g.Q50.min(),peak_span=g.Qpeak.max()-g.Qpeak.min(),negative_centroid_span=g.Q_negative.max()-g.Q_negative.min(),peak_balance_matches=int(g.peak_balance_match.sum()),negative_balance_fraction_median=g.negative_balance_fraction.median());G.append(row)
    G=pd.DataFrame(G);G.to_csv(out/'root_balance_concentration.csv',index=False)
    M=[];ix=F.set_index('lobe_id')
    for m in csv(b15['matched_lobe_persistence.csv']).itertuples(index=False):
        g=ix.loc[[int(x) for x in m.lobe_ids.split(';')]];row=dict(W_lo=m.W_lo,W_hi=m.W_hi,i=m.i,j=m.j,ordinal=m.ordinal,lobe_ids=m.lobe_ids,peak_match_count=int(g.peak_balance_match.sum()),root_inside_count=int(g.root_inside.sum()))
        for col in ['negative_balance_fraction','positive_balance_fraction','branch_width_fraction','negative_handover_fraction','peak_balance_distance']:
            row[col+'_min']=g[col].min();row[col+'_max']=g[col].max();row[col+'_range']=g[col].max()-g[col].min()
        M.append(row)
    pd.DataFrame(M).to_csv(out/'matched_balance_persistence.csv',index=False)
    S=[]
    for center,g in F.groupby('center'):
        h=g[g.root_inside];row=dict(center=center,lobes=len(g),root_inside=len(h),peak_matches=int(g.peak_balance_match.sum()),containing_peak_matches=int(h.peak_balance_match.sum()))
        for col in ['branch_width_fraction','negative_balance_fraction','positive_balance_fraction','negative_handover_fraction','negative_central_fraction','positive_central_fraction','peak_balance_distance']:
            row[col+'_median']=g[col].median();row['containing_'+col+'_median']=h[col].median()
        S.append(row)
    pd.DataFrame(S).to_csv(out/'center_balance_summary.csv',index=False)
    (out/'kappa_postselection.csv').write_bytes(b15['kappa_postselection.csv'])
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v13_manifest_sha256=m13,v15_manifest_sha256=m15,hashes_verified={'v8':len(h8),'v13':len(h13),'v15':len(h15)},lobes=len(F),root_containing_lobes=int(F.root_inside.sum()),events=len(E),peak_matches=int(F.peak_balance_match.sum()),containing_peak_matches=int(F.loc[F.root_inside,'peak_balance_match'].sum()),fully_eligible_lobes=int((F.branch_width_fraction>1-1e-9).sum()),isolated_cusps=len(C),cusp_prediction_agreements=int(C.prediction_agrees.sum()),cusp_screened_class_agreements=int(C.class_agrees.sum()),cusp_predicted_classes=C.predicted_class.value_counts().to_dict(),matched_families=len(M),max_replay_errors=err,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Nominal affine interpolants, not physical time or physical curvature','Only v15 closed lobes; isolated P sign changes, not zero intervals or tangencies','Coordinate match tolerance 1e-8 Q, peak ties relative 1e-10; no physical uncertainty implied','Branch identity restricted to opposed halves and coherent order, plus affine subcell checks; unstable slope splits excluded','Cusp test conditioned on observed primitive slopes, not independent prediction; marginal band 1e-8 times maximum absolute lobe slope','Root spans use distinct observed roots within selected lobes, not all roots over segment; stencil and windows correlated','Kappa copied unchanged, postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(pd.DataFrame(S).to_string(index=False),flush=True)
if __name__=='__main__':main()
