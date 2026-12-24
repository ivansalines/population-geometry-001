#!/usr/bin/env python3
"""Exhaustive pairing counterfactual on authenticated v8/v9 data."""
import argparse,itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha,roots
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']; COLS=KEY+['Q']
def margins(L,R,Z):
    p=list(itertools.permutations(range(L.shape[1])));M=[];err=0.
    for t in p:
        T=R[:,t];g=(abs(T-L)-abs(T+L)).sum(1)-abs(Z)
        a=(-2*np.sign(L)*np.sign(T)*np.minimum(abs(L),abs(T))).sum(1)-abs(Z)
        err=max(err,float(np.max(abs(g-a))));M.append(g)
    return p,np.column_stack(M),err
def sign(g,f):return np.where(g>f,1,np.where(g<-f,-1,0))
def stats(M,F):
    s=sign(M,F[:,None]);o=M[:,0];lo=M.min(1);hi=M.max(1)
    return dict(G_original=o,G_min=lo,G_max=hi,G_span=hi-lo,original_sign=s[:,0],n_positive=(s==1).sum(1),n_negative=(s==-1).sum(1),n_unresolved=(s==0).sum(1),n_better=(M>o[:,None]+2*F[:,None]).sum(1),n_worse=(M<o[:,None]-2*F[:,None]).sum(1),original_position=np.divide(o-lo,hi-lo,out=np.full_like(o,np.nan),where=hi-lo>2*F),max_index=M.argmax(1),min_index=M.argmin(1))
def selftest():
    p,M,e=margins(np.array([[-3.,2.]]),np.array([[3.,-2.]]),np.zeros(1));assert p==[(0,1),(1,0)] and np.allclose(M[0],[10,-8]) and e==0
    assert stats(M,np.zeros(1))['n_positive'][0]==1
    assert not roots(np.array([0,2]),np.array([-1.,1.]),np.zeros(2))
    print('SELF TEST PASS: permutation, weighted identity, strict signs, gap exclusion',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v8');p.add_argument('--parent-v9');p.add_argument('--out-dir',default='population_geometry_v10');p.add_argument('--summary-only',action='store_true');p.add_argument('--no-plots',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    if not a.parent_v8 or not a.parent_v9:p.error('Both authenticated parents required')
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz','aggregate_fields.csv.gz','root_replay.csv','sign_events.csv','run_report.json']);b9,h9,m9=authenticated(a.parent_v9,'coherence_fields.csv.gz',['coherence_fields.csv.gz','collective_root_defects.csv','run_report.json']);r8=json.loads(b8['run_report.json']);r9=json.loads(b9['run_report.json'])
    if r9['v8_manifest_sha256']!=m8 or r8['v3_manifest_sha256']!=r9['v3_manifest_sha256']:raise ValueError('Parent genealogy mismatch')
    pa=csv(b8['pair_fields.csv.gz'],True);ag=csv(b8['aggregate_fields.csv.gz'],True);co=csv(b9['coherence_fields.csv.gz'],True);rr=csv(b8['root_replay.csv']);cr=csv(b9['collective_root_defects.csv']);old=csv(b8['sign_events.csv']);old=old[old.field=='G'];del b8,b9
    if len(pa)!=r8['pair_rows'] or len(ag)!=r8['aggregate_rows'] or len(co)!=len(ag) or len(rr)!=r8['root_rows'] or len(cr)!=len(rr) or pa.duplicated(COLS+['radius']).any() or ag.duplicated(COLS).any() or co.duplicated(COLS).any() or rr.duplicated(KEY).any() or cr.duplicated(KEY).any():raise ValueError('Parent count/key mismatch')
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    pg=pa.groupby(KEY,sort=False);cg=co.groupby(KEY,sort=False);rg=rr.set_index(KEY);crg=cr.set_index(KEY);eg=old.groupby(KEY);del pa,co
    fields=[];rt=[];pr=[];ps=[];ev=[];ss=[];kap=[];counts={};errors={};ne=0;nf=0
    def check(k,v):errors[k]=max(errors.get(k,0.),float(np.max(abs(v))))
    for key,g in ag.groupby(KEY,sort=False):
        g=g.sort_values('Q');q=g.Q.to_numpy();lo,hi,h,method,rid,seg=key;w=int(hi-lo);n=w//2;bb=dict(zip(KEY,key),width=w,center=(lo+hi)/2,root_segment=bool(g.root_segment.iloc[0]));z=pg.get_group(key).sort_values(['Q','radius']);c=cg.get_group(key).sort_values('Q')
        if np.any(np.diff(q)!=1) or not np.array_equal(c.Q,q) or len(z)!=len(q)*n or not np.array_equal(z.Q.to_numpy().reshape(-1,n),np.repeat(q[:,None],n,axis=1)):raise ValueError('Support mismatch')
        L=z.L.to_numpy().reshape(-1,n);R=z.R.to_numpy().reshape(-1,n);Z=c.Z.to_numpy();F=c.G_screen.to_numpy();S=L.sum(1)+R.sum(1)+Z
        check('S',S-g.S);check('halves',np.c_[L.sum(1)-c.SL,R.sum(1)-c.SR]);check('screen',F-g.G_screen)
        perms,M,e=margins(L,R,Z);check('weighted_identity',e);check('G',np.c_[M[:,0]-g.G,M[:,0]-c.G]);met=stats(M,F);ne+=M.size;nf+=len(q)
        ls=np.sort(L,axis=1);rs=np.sort(R,axis=1);mn=(abs(rs-ls)-abs(rs+ls)).sum(1)-abs(Z);rs=rs[:,::-1];mx=(abs(rs-ls)-abs(rs+ls)).sum(1)-abs(Z);check('sorted_extrema',np.c_[mn-met['G_min'],mx-met['G_max']])
        sg=sign(M,F[:,None]);N=len(perms);o=sg[:,0];fl=dict(all_negative=(sg==-1).all(1),all_positive=(sg==1).all(1),both_signs=(sg==1).any(1)&(sg==-1).any(1),negative_alt_positive=(o==-1)&(sg==1).any(1),positive_alt_negative=(o==1)&(sg==-1).any(1))
        for k,v in fl.items():counts[k]=counts.get(k,0)+int(v.sum())
        ss.append(dict(bb,n_samples=len(q),n_permutations=N,**{k:int(v.sum()) for k,v in fl.items()}))
        if not a.summary_only:fields.append(pd.DataFrame(dict(bb,Q=q,n_permutations=N,G_screen=F,**met,**fl)))
        for i,perm in enumerate(perms):
            v=sg[:,i];rs0=roots(q,M[:,i],F);pb=dict(bb,permutation='-'.join(str(j+1) for j in perm),is_original=i==0,displacement=sum(abs(j-k) for j,k in enumerate(perm)),n_samples=len(q))
            if i==0:
                prior=eg.get_group(key).sort_values('Q_event') if key in eg.groups else old.iloc[:0]
                if len(prior)!=len(rs0):raise ValueError('Event count mismatch')
                for (j,k,t,d),v0 in zip(rs0,prior.itertuples(index=False)):
                    if d!=v0.direction or q[j]!=v0.Q_left or q[k]!=v0.Q_right:raise ValueError('Event topology mismatch')
                    check('event_Q',np.array([t-v0.Q_event]))
            ps.append(dict(pb,n_positive=int((v==1).sum()),n_negative=int((v==-1).sum()),n_unresolved=int((v==0).sum()),n_crossings=len(rs0)))
            for j,k,t,d in rs0:ev.append(dict(pb,Q_event=t,direction=d,Q_left=q[j],Q_right=q[k]))
        if bb['root_segment']:
            ro=rg.loc[key];rc=crg.loc[key];t=float(ro.Q_root)
            if abs(t-rc.Q_root)>1e-8 or not q[0]<=t<=q[-1]:raise ValueError('Root genealogy mismatch')
            l=np.array([[np.interp(t,q,v) for v in L.T]]);r=np.array([[np.interp(t,q,v) for v in R.T]]);zz=np.array([np.interp(t,q,Z)]);ff=np.array([np.interp(t,q,F)]);_,mm,er=margins(l,r,zz);check('weighted_identity',er);check('root_G',np.array([mm[0,0]-ro.G,mm[0,0]-rc.G_primitive_interp]));mt=stats(mm,ff);rb=dict(bb,Q_root=t,n_permutations=N,G_screen=ff[0]);rt.append(dict(rb,**{k:v[0] for k,v in mt.items()}))
            for i,perm in enumerate(perms):
                R0=r[0,list(perm)];L0=l[0];weights=np.minimum(abs(L0),abs(R0));dis=2*weights[L0*R0<0].sum();con=2*weights[L0*R0>0].sum();pr.append(dict(rb,permutation='-'.join(str(j+1) for j in perm),is_original=i==0,displacement=sum(abs(j-k) for j,k in enumerate(perm)),G=mm[0,i],sign=int(sign(mm[0,i],ff[0])),discordant_weight=dis,concordant_weight=con,singleton_penalty=abs(zz[0]),n_discordant=int((L0*R0<0).sum()),n_concordant=int((L0*R0>0).sum())))
            for formula,C in [('constant',None),('11_over_12',11/12),('4pi_minus_1',1-1/(4*np.pi))]:
                for anchor,nn in [('lower',lo),('center',(lo+hi)/2),('upper',hi)]:kap.append(dict(rb,formula=formula,anchor=anchor,n=nn,kappa=1/6 if C is None else 10*C*nn/t,reference=1/6,implied_anchor=np.nan if C is None else t/(60*C)))
    rt=pd.DataFrame(rt);pr=pd.DataFrame(pr);ps=pd.DataFrame(ps);ev=pd.DataFrame(ev);ss=pd.DataFrame(ss)
    if len(rt)!=len(rr) or nf!=len(ag) or max(v for k,v in errors.items() if k!='event_Q')>1e-15 or errors.get('event_Q',0)>1e-8:raise ValueError('Replay failed '+str(errors))
    for name,t in [('root_pairing_extrema',rt),('root_permutations',pr),('fixed_permutation_summary',ps),('fixed_permutation_events',ev),('segment_summary',ss),('kappa_postselection',pd.DataFrame(kap))]:t.to_csv(out/(name+'.csv'),index=False)
    if not a.summary_only:pd.concat(fields,ignore_index=True).to_csv(out/'pairing_fields.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
    if not a.no_plots and not a.summary_only:
        import plotly.express as px
        sel=rt[(rt.q_stride==1)&(rt.method=='three_point')];px.scatter(sel,x='center',y='original_position',color='width',hover_data=['W_lo','W_hi','Q_root','n_positive','n_negative','G_min','G_max'],title='Original pairing within exact permutation range (resolved spans only)').write_html(str(out/'pairing_geometry.html'))
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v9_manifest_sha256=m9,v8_hashes_verified=len(h8),v9_hashes_verified=len(h9),aggregate_rows=nf,pair_rows=r8['pair_rows'],permutation_evaluations=ne,root_rows=len(rt),root_permutation_rows=len(pr),segments=len(ss),fixed_permutation_segments=len(ps),original_events=len(ev[ev.is_original]),all_fixed_permutation_events=len(ev),replay_max_errors=errors,field_counts=counts,root_counts=dict(original_positive=int((rt.original_sign==1).sum()),original_negative=int((rt.original_sign==-1).sum()),all_positive=int((rt.n_positive==rt.n_permutations).sum()),all_negative=int((rt.n_negative==rt.n_permutations).sum()),negative_alt_positive=int(((rt.original_sign==-1)&(rt.n_positive>0)).sum()),positive_alt_negative=int(((rt.original_sign==1)&(rt.n_negative>0)).sum()),original_below_max=int((rt.n_better>0).sum()),original_above_min=int((rt.n_worse>0).sum())),summary_only=a.summary_only,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['All bijections between fixed halves only; no within-half reassignment or singleton movement','Pointwise extrema may switch permutation; fixed-permutation events are separate','Inherited arithmetic screens not solver error bounds; 2F_G for comparing margins is conservative','Counterfactual pairing changes perturbation grouping, not the physical system or collective sum','Primitive interpolation at roots; sampled crossings not continuous certificates','Same selected windows and correlated parent data; kappa postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2));print(rt[(rt.q_stride==1)&(rt.method=='three_point')&(rt.center.isin([6,6.5,7,12]))][['W_lo','W_hi','Q_root','G_original','G_min','G_max','n_positive','n_negative','n_permutations']].to_string(index=False))
if __name__=='__main__':main()
