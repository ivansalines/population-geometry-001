#!/usr/bin/env python3
"""Discrete signed modes, blocked prediction and neutral kappa references on v3/v4."""
import argparse, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd


def sha(b): return hashlib.sha256(b).hexdigest()


def authenticated(path, anchor, keep):
    p=Path(path); z=zipfile.ZipFile(p) if p.is_file() else None
    try:
        prefix=''
        if z:
            hits=[n for n in z.namelist() if n==anchor or n.endswith('/'+anchor)]
            if len(hits)!=1: raise ValueError('Missing/ambiguous parent anchor '+anchor)
            prefix=hits[0][:-len(anchor)]
        def read(n): return z.read(prefix+n) if z else (p/n).read_bytes()
        manifest=read('output_sha256.txt'); entries={}; data={}
        for line in manifest.decode().splitlines():
            if not line.strip(): continue
            digest,name=line.split(None,1); name=name.strip()
            if name in entries or Path(name).name!=name: raise ValueError('Unsafe/duplicate manifest entry')
            entries[name]=digest; b=read(name)
            if sha(b)!=digest: raise ValueError('Hash mismatch '+name)
            if name in keep: data[name]=b
        if set(keep)!=set(data): raise ValueError('Required file absent from manifest')
        return data, entries, sha(manifest)
    finally:
        if z: z.close()


def csv(b,gzip=False): return pd.read_csv(io.BytesIO(b),compression='gzip' if gzip else None,float_precision='round_trip')


def basis(m):
    # Ordered discrete polynomials; endpoints positive for every nonconstant mode.
    x=np.linspace(-1,1,m); b=[]
    for k in range(m):
        v=x**k
        for u in b: v=v-np.dot(v,u)*u
        for u in b: v=v-np.dot(v,u)*u
        v=v/np.linalg.norm(v)
        if v[-1]<0: v=-v
        b.append(v)
    return np.column_stack(b)


def modal(X,F,U):
    X=np.atleast_2d(X); F=np.atleast_2d(F); c=X@U; activity=np.abs(X).sum(1)
    norm=np.linalg.norm(c[:,1:],axis=1); defect=np.linalg.norm(c[:,2:],axis=1)
    even=np.linalg.norm(c[:,2::2],axis=1); err=np.linalg.norm(F,axis=1)
    def div(a,b): return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)
    return c,dict(activity=activity,centered_norm=norm,linear_fraction=div(c[:,1]**2,norm**2),linear_defect=div(defect,norm),even_fraction=div(even**2,norm**2),linear_defect_lower=div(np.maximum(defect-err,0),norm+err),linear_defect_upper=np.minimum(1,div(defect+err,norm-err)),signed_linear_l1=div(c[:,1],activity),constant_l1=div(c[:,0],activity),screen_l2=err)


def roots(q,y,f):
    out=[]; prev=None
    for k,s in enumerate(np.where(y>f,1,np.where(y<-f,-1,0))):
        if k and q[k]-q[k-1]!=1: prev=None
        if not s: continue
        if prev is not None and np.sign(y[prev])!=s:
            i=prev; t=-y[i]/(y[k]-y[i]); out.append((i,k,float(q[i]+t*(q[k]-q[i])),int(s)))
        prev=k
    return out


def predict_blocks(q,X,F,base,block=32):
    # Fixed lattice independent of observed root coordinates; fit each unit term
    # on both flanks, never use held-out samples in the predictor.
    rows=[]; qmap={int(v):i for i,v in enumerate(q)}
    guard=base.get('q_stride',0)*(4 if base.get('method')=='five_point' else 2)
    actual=roots(q,X.sum(1),F.sum(1))
    for start in range(int(q.min())//block*block,int(q.max())+1,block):
        end=start+block; test=np.arange(start,end+1); train=np.r_[np.arange(start-guard-block,start-guard),np.arange(end+guard+1,end+guard+block+1)]
        # Record support-limited blocks only if they contain an observed root.
        observed=[r for r in actual if start<=r[2]<end]
        if not all(v in qmap for v in np.r_[test,train]):
            if observed:
                rows.append(dict(base,block_start=start,block_end=end,guard=guard,degree=0,status='SUPPORT_LIMITED',observed_count=len(observed),predicted_count=np.nan,observed_Q=observed[0][2] if len(observed)==1 else np.nan))
            continue
        ti=np.array([qmap[v] for v in test]); tr=np.array([qmap[v] for v in train]); z=(train-start)/block; zz=(test-start)/block
        for deg in (1,2,3):
            coef=np.polynomial.polynomial.polyfit(z,X[tr],deg); pred=np.polynomial.polynomial.polyval(zz,coef).T
            sy=pred.sum(1); pr=[r for r in roots(test,sy,np.zeros(len(test))) if start<=r[2]<end]
            status='MATCH_ONE' if len(pr)==len(observed)==1 and pr[0][3]==observed[0][3] else ('EMPTY_BOTH' if not pr and not observed else 'COUNT_OR_DIRECTION_MISMATCH')
            oq=observed[0][2] if len(observed)==1 else np.nan; pq=pr[0][2] if len(pr)==1 else np.nan
            rows.append(dict(base,block_start=start,block_end=end,guard=guard,degree=deg,status=status,observed_count=len(observed),predicted_count=len(pr),observed_Q=oq,predicted_Q=pq,abs_Q_error=abs(pq-oq) if status=='MATCH_ONE' else np.nan,heldout_sum_rmse=float(np.sqrt(np.mean((sy-X[ti].sum(1))**2))),heldout_term_rmse=float(np.sqrt(np.mean((pred-X[ti])**2)))))
    return rows


def selftest():
    for m in range(2,9):
        u=basis(m); assert np.allclose(u.T@u,np.eye(m),atol=1e-12)
        assert np.allclose(u[::-1],u*((-1.)**np.arange(m)),atol=1e-12)
        x=np.arange(m)-(m-1)/2; c,d=modal(x,np.zeros(m),u)
        assert np.isclose(d['linear_fraction'][0],1) and d['linear_defect'][0]<1e-12
    q=np.arange(0,193); X=np.column_stack([q-80.,2*(q-80.)+3]); f=np.zeros_like(X)
    r=predict_blocks(q,X,f,{},32); match=[v for v in r if v['status']=='MATCH_ONE']; assert len(match)==3 and max(v['abs_Q_error'] for v in match)<1e-9
    assert not roots(np.array([1,3]),np.array([-1.,1.]),np.zeros(2))
    print('SELF TEST PASS: orthonormal parity, pure linear mode, blocked prediction, gap exclusion')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent-v3',default='population_geometry_v3'); p.add_argument('--parent-v4',default='population_geometry_v4'); p.add_argument('--out-dir',default='population_geometry_v5'); p.add_argument('--no-plots',action='store_true'); p.add_argument('--self-test',action='store_true'); args=p.parse_args(); selftest()
    if args.self_test: return
    a,ha,ma=authenticated(args.parent_v3,'third_order_fields.csv.gz',['third_order_fields.csv.gz','run_report.json']); b,hb,mb=authenticated(args.parent_v4,'balance_profiles.csv.gz',['root_contributions.csv','root_balance.csv','run_report.json'])
    r3=json.loads(a['run_report.json']); r4=json.loads(b['run_report.json'])
    if (r4['parent_manifest_sha256'],r4['parent_fields_sha256'],r4['parent_report_sha256'])!=(ma,ha['third_order_fields.csv.gz'],ha['run_report.json']): raise ValueError('v4/v3 genealogy mismatch')
    fields=csv(a['third_order_fields.csv.gz'],True); old=csv(b['root_balance.csv']); terms=csv(b['root_contributions.csv'])
    if len(fields)!=r3['field_rows'] or len(old)!=r4['root_rows'] or fields.duplicated(['W_lo','W_hi','q_stride','Q']).any(): raise ValueError('Parent count or key mismatch')
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Output directory must be empty')
    modes=[]; coeff=[]; contributions=[]; support=[]; predictions=[]; common=[]; kappa=[]; replay=[]
    keys=['W_lo','W_hi','q_stride','method']; oldgroups={k:g for k,g in old.groupby(keys)}; termgroups={k:g for k,g in terms.groupby(keys)}
    for h in sorted(fields.q_stride.unique()):
      unit=fields[(fields.w_stride==1)&(fields.q_stride==h)]
      for method,col,mult in [('three_point','J',1),('five_point','J_five_point',4)]:
        grid=unit.pivot(index='Q',columns='W_lo',values=col).sort_index(); floor=unit.pivot(index='Q',columns='W_lo',values='arithmetic_floor').reindex_like(grid)*mult
        for m in range(2,9):
          U=basis(m); windows={}
          for lo in range(int(grid.columns.min()),int(grid.columns.max())-m+2):
            hi=lo+m; cols=list(range(lo,hi)); base=dict(W_lo=lo,W_hi=hi,width=m,q_stride=int(h),method=method)
            if not set(cols)<=set(grid.columns): continue
            X=grid[cols].to_numpy(); F=floor[cols].to_numpy(); valid=np.isfinite(X).all(1)&np.isfinite(F).all(1); q=grid.index.to_numpy()[valid]; X=X[valid]; F=F[valid]
            support.append(dict(base,n_Q=len(q),Q_min=int(q.min()) if len(q) else None,Q_max=int(q.max()) if len(q) else None,gaps=int(np.sum(np.diff(q)!=1))))
            if not len(q): continue
            windows[lo]=(q,X,F); roots_found=roots(q,X.sum(1),F.sum(1)); predictions.extend(predict_blocks(q,X,F,base))
            # Parent v4 brackets are replayed separately, because its screen is on
            # the direct collective field rather than the sum of unit screens.
            k=(lo,hi,h,method)
            if k in oldgroups:
                qmap={int(v):i for i,v in enumerate(q)}
                for rr in oldgroups[k].itertuples(index=False):
                    if rr.Q_left not in qmap or rr.Q_right not in qmap: raise ValueError('Missing v4 bracket')
                    i,j=qmap[rr.Q_left],qmap[rr.Q_right]; t=(rr.Q_root-rr.Q_left)/(rr.Q_right-rr.Q_left); v=(1-t)*X[i]+t*X[j]
                    orig=termgroups[k]; orig=orig[orig.root_id==rr.root_id].sort_values('unit_W_lo').J.to_numpy()
                    if len(orig)!=m: raise ValueError('Invalid v4 contribution count')
                    replay.append(dict(base,root_id=rr.root_id,Q_root=rr.Q_root,max_abs_error=float(np.max(abs(v-orig)))))
            for rid,(i,j,qr,sg) in enumerate(roots_found):
                t=(qr-q[i])/(q[j]-q[i]); v=(1-t)*X[i]+t*X[j]; vf=(1-t)*F[i]+t*F[j]; c,d=modal(v,vf,U); c=c[0]; a0=d['activity'][0]
                row=dict(base,root_id=rid,Q_root=qr,Q_left=int(q[i]),Q_right=int(q[j]),direction=sg,nontrivial=m>=3,**{n:float(y[0]) for n,y in d.items()})
                row.update(quadratic_l1=float(c[2]/a0) if m>=3 and a0 else np.nan,quadratic_sign_resolved=bool(abs(c[2])>np.dot(abs(U[:,2]),vf)) if m>=3 else False,cubic_l1=float(c[3]/a0) if m>=4 and a0 else np.nan)
                modes.append(row)
                for j0 in range(m):
                    coeff.append(dict(base,root_id=rid,Q_root=qr,degree=j0,coefficient=float(c[j0]),coefficient_l1=float(c[j0]/a0) if a0 else np.nan,screen=float(np.dot(abs(U[:,j0]),vf))))
                    contributions.append(dict(base,root_id=rid,Q_root=qr,unit_W_lo=lo+j0,J=float(v[j0]),screen=float(vf[j0]),signed_share=float(v[j0]/a0) if a0 else np.nan))
                # No coordinate selection: endpoints, midpoint and implied anchor interval.
                for formula,C in [('11_12',11/12),('4pi',(4*np.pi-1)/(4*np.pi))]:
                    implied=qr/(60*C)
                    for label,n in [('lower',lo),('midpoint',(lo+hi)/2),('upper',hi)]:
                        kval=10*C*n/qr; kappa.append(dict(base,root_id=rid,Q_root=qr,formula=formula,coordinate=label,n_coordinate=n,kappa=kval,constant_reference=1/6,abs_delta=abs(kval-1/6),implied_n_at_reference=implied,implied_fraction=(implied-lo)/m,reference_inside_span=lo<=implied<=hi))
          # Equal-Q comparison across every window of a given width in W3..W17.
          chosen={lo:v for lo,v in windows.items() if lo>=3 and lo+m<=17}
          if len(chosen)<2: continue
          cq=np.array(sorted(set.intersection(*(set(v[0]) for v in chosen.values()))))
          if not len(cq): continue
          for lo,(q,X,F) in chosen.items():
            ix=np.searchsorted(q,cq); c,d=modal(X[ix],F[ix],U); base=dict(W_lo=lo,W_hi=lo+m,width=m,q_stride=int(h),method=method)
            for z,Q in enumerate(cq):
                common.append(dict(base,Q=int(Q),common_n=len(cq),linear_defect=d['linear_defect'][z],linear_fraction=d['linear_fraction'][z],even_fraction=d['even_fraction'][z],signed_linear_l1=d['signed_linear_l1'][z],constant_l1=d['constant_l1'][z],quadratic_l1=c[z,2]/d['activity'][z] if m>=3 and d['activity'][z] else np.nan))
    M=pd.DataFrame(modes); P=pd.DataFrame(predictions); C=pd.DataFrame(common); R=pd.DataFrame(replay)
    if len(R)!=len(old) or R.max_abs_error.max()>1e-18: raise ValueError('v4 replay failed')
    # Parity crossing in root space: adjacent integer windows only; no bridge.
    parity=[]
    for (m,h,method),g in M[M.width>=3].groupby(['width','q_stride','method']):
        g=g.sort_values('W_lo'); g=g[~g.W_lo.duplicated(False)]; records=list(g.itertuples(index=False))
        for u,v in zip(records,records[1:]):
            if v.W_lo-u.W_lo==1 and u.quadratic_l1*v.quadratic_l1<0:
                parity.append(dict(width=m,q_stride=h,method=method,W_left=u.W_lo,W_right=v.W_lo,center_left=u.W_lo+m/2,center_right=v.W_lo+m/2,coefficient_left=u.quadratic_l1,coefficient_right=v.quadratic_l1,both_resolved=u.quadratic_sign_resolved and v.quadratic_sign_resolved,center_interpolated=u.W_lo+m/2-u.quadratic_l1/(v.quadratic_l1-u.quadratic_l1)))
    best=[]
    for key,g in M[(M.width>=3)&(M.signed_linear_l1>0)].groupby(['width','q_stride','method']):
        best.append(g.loc[g.linear_defect.idxmin()].to_dict())
    tables={'root_modes.csv':M,'mode_coefficients.csv':pd.DataFrame(coeff),'root_contributions.csv':pd.DataFrame(contributions),'support.csv':pd.DataFrame(support),'blocked_predictions.csv':P,'common_support_modes.csv.gz':C,'quadratic_sign_crossings.csv':pd.DataFrame(parity),'best_linear_windows.csv':pd.DataFrame(best),'kappa_postselection.csv':pd.DataFrame(kappa),'v4_replay.csv':R}
    for name,tab in tables.items(): tab.to_csv(out/name,index=False,compression='gzip' if name.endswith('.gz') else None)
    if not args.no_plots:
        import plotly.graph_objects as go
        fig=go.Figure()
        for m,g in M[(M.q_stride==1)&(M.method=='three_point')&(M.width>=3)].groupby('width'):
            g=g.sort_values('W_lo'); fig.add_trace(go.Scatter(x=g.W_lo+m/2,y=g.linear_defect,mode='lines+markers',name='width '+str(m)))
        fig.update_layout(title='Nonlinear mode residual at collective cancellation',xaxis_title='Geometric center',yaxis_title='Centered nonlinear L2 fraction'); fig.write_html(str(out/'root_mode_defect.html'))
        fig=go.Figure(); pp=P[(P.status=='MATCH_ONE')&(P.q_stride==1)&(P.method=='three_point')]
        for deg,g in pp.groupby('degree'): fig.add_trace(go.Scatter(x=g.observed_Q,y=g.predicted_Q,mode='markers',name='degree '+str(deg)))
        fig.update_layout(title='Blocked prediction versus held-out root',xaxis_title='Observed Q',yaxis_title='Predicted Q'); fig.write_html(str(out/'blocked_prediction.html'))
    match=P[P.status=='MATCH_ONE']; stats={str(int(d)):dict(n=len(g),median_abs_Q_error=float(g.abs_Q_error.median()),max_abs_Q_error=float(g.abs_Q_error.max())) for d,g in match.groupby('degree')}
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v3_manifest_sha256=ma,v4_manifest_sha256=mb,v3_hashes_verified=len(ha),v4_hashes_verified=len(hb),v4_replay_rows=len(R),v4_replay_max_abs_error=float(R.max_abs_error.max()),widths=list(range(2,9)),root_rows=len(M),nontrivial_root_rows=int(M.nontrivial.sum()),root_directions=M.direction.value_counts().to_dict(),common_support_rows=len(C),quadratic_crossings=len(parity),prediction_status=P.status.value_counts().to_dict(),prediction_matched_stats=stats,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Unit-pair fields from v3 only; wider spans are sums of complete adjacent unit pairs, not independent solver calculations.','Root screen is sum of unit arithmetic screens; v4 direct collective screen may differ.','Width two is tautologically linear after centering.','Polynomial modes are discrete parameter-space descriptions, not physical modes.','Arithmetic screen is not a solver error bound; root interpolation is not certification.','Blocked holdout uses fixed Q lattice and two flanks with nonoverlapping stencil footprints, but same parent dataset; no independent physical validation.','Common support uses identical samples across windows of each width.','Kappa postselection uses all anchors, implied anchor is a diagnostic not a fitted or physical winding.'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)); (out/'output_sha256.txt').write_text(''.join(sha(v.read_bytes())+'  '+v.name+'\n' for v in sorted(out.iterdir()) if v.is_file() and v.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2)); print(pd.DataFrame(best).query('q_stride==1 and method=="three_point"')[['width','W_lo','W_hi','Q_root','linear_defect','quadratic_l1']].to_string(index=False))

if __name__=='__main__': main()
