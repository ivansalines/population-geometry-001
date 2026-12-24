#!/usr/bin/env python3
"""Elementary exchange audit on authenticated v8/v10 numerical populations."""
import argparse,itertools,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated,csv,sha,roots
KEY=['W_lo','W_hi','q_stride','method','root_id','segment']
def sign(x,f):return np.where(x>f,1,np.where(x<-f,-1,0))
def cost(l,r):return abs(r-l)-abs(r+l)
def threshold_overlap(a,b,c,d):
    # Signed threshold difference = signed sum of two positive interval indicators.
    # Their overlaps may add when an interval crosses zero.
    u=np.minimum(a,b);v=np.maximum(a,b);x=np.minimum(c,d);y=np.maximum(c,d)
    li=[(np.maximum(u,0),np.maximum(v,0)),(np.maximum(-v,0),np.maximum(-u,0))]
    ri=[(np.maximum(x,0),np.maximum(y,0)),(np.maximum(-y,0),np.maximum(-x,0))]
    overlap=sum(np.maximum(0,np.minimum(b1,d1)-np.maximum(a1,c1)) for a1,b1 in li for c1,d1 in ri)
    return overlap

def matrices(L,R):return cost(L[:,:,None],R[:,None,:])
def exchanges(C):
    pairs=list(itertools.combinations(range(C.shape[1]),2))
    return pairs,np.column_stack([C[:,i,j]+C[:,j,i]-C[:,i,i]-C[:,j,j] for i,j in pairs])
def path(l,r,z,target):
    # Fix signed L ordering and insertion-sort the assigned R values.
    order=np.argsort(l,kind='stable'); p=np.arange(len(l)); C=cost(l[:,None],r[None,:]); steps=[]
    def val():return float(C[np.arange(len(l)),p].sum()-z)
    for k in range(1,len(l)):
        j=k
        while j>0:
            a,b=order[j-1],order[j]; x,y=r[p[a]],r[p[b]]
            if not (x>y if target=='min' else x<y):break
            before=val(); old=p.copy(); p[a],p[b]=p[b],p[a]; after=val()
            steps.append((a,b,before,after,after-before,'-'.join(str(i+1) for i in old),'-'.join(str(i+1) for i in p)));j-=1
    return val(),steps

def selftest():
    L=np.array([[-3.,2.,4.]]);R=np.array([[3.,-2.,1.]])
    C=matrices(L,R);p,X=exchanges(C);base=C[0].trace()
    for k,(i,j) in enumerate(p):
        t=np.arange(3);t[i],t[j]=t[j],t[i];assert X[0,k]==C[0,np.arange(3),t].sum()-base
    vals=[C[0,np.arange(3),t].sum() for t in itertools.permutations(range(3))]
    for target,want in [('min',min(vals)),('max',max(vals))]:
        v,s=path(L[0],R[0],0,target);assert v==want;assert all((x[4]<=0 if target=='min' else x[4]>=0) for x in s)
    assert threshold_overlap(-3.,2.,-2.,3.)==9.
    assert threshold_overlap(1.,2.,3.,4.)==0.
    assert roots(np.array([1,3]),np.array([-1.,1.]),np.zeros(2))==[]
    print('SELF TEST PASS: exchange identity, monotone signed-order paths, gap exclusion',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v8');p.add_argument('--parent-v10');p.add_argument('--out-dir',default='population_geometry_v11');p.add_argument('--summary-only',action='store_true');p.add_argument('--no-plots',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    if not a.parent_v8 or not a.parent_v10:p.error('Both authenticated parents required')
    b8,h8,m8=authenticated(a.parent_v8,'pair_fields.csv.gz',['pair_fields.csv.gz','aggregate_fields.csv.gz','run_report.json']);b10,h10,m10=authenticated(a.parent_v10,'pairing_fields.csv.gz',['pairing_fields.csv.gz','root_pairing_extrema.csv','root_permutations.csv','run_report.json','kappa_postselection.csv']);r8=json.loads(b8['run_report.json']);r10=json.loads(b10['run_report.json'])
    if r10['v8_manifest_sha256']!=m8:raise ValueError('Parent genealogy mismatch')
    pa=csv(b8['pair_fields.csv.gz'],True);ag=csv(b8['aggregate_fields.csv.gz'],True);fg=csv(b10['pairing_fields.csv.gz'],True);rt=csv(b10['root_pairing_extrema.csv']);rp=csv(b10['root_permutations.csv']);kap=csv(b10['kappa_postselection.csv']);del b8,b10
    if len(pa)!=r8['pair_rows'] or len(ag)!=r8['aggregate_rows'] or len(fg)!=len(ag) or len(rt)!=r10['root_rows'] or len(rp)!=r10['root_permutation_rows']:raise ValueError('Parent count mismatch')
    for d,k in [(pa,KEY+['Q','radius']),(ag,KEY+['Q']),(fg,KEY+['Q']),(rt,KEY),(rp,KEY+['permutation'])]:
        if d.duplicated(k).any():raise ValueError('Duplicate parent keys')
    pg=pa.groupby(KEY,sort=False);fgp=fg.groupby(KEY,sort=False);rg=rt.set_index(KEY);rpg=rp.groupby(KEY,sort=False)
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    fields=[];rex=[];rr=[];ev=[];runs=[];ss=[];paths=[];ps=[];errors={};counts={};rootcounts={};nfield=0
    def check(k,v):errors[k]=max(errors.get(k,0.),float(np.max(abs(v))))
    def count(dst,**kw):
        for k,v in kw.items():dst[k]=dst.get(k,0)+int(np.sum(v))
    for key,g in ag.groupby(KEY,sort=False):
        g=g.sort_values('Q');q=g.Q.to_numpy();lo,hi,h,method,rid,seg=key;w=int(hi-lo);n=w//2;bb=dict(zip(KEY,key),width=w,center=(lo+hi)/2,root_segment=bool(g.root_segment.iloc[0]));z=pg.get_group(key).sort_values(['Q','radius']);f=fgp.get_group(key).sort_values('Q')
        if np.any(np.diff(q)!=1) or not np.array_equal(q,f.Q) or len(z)!=len(q)*n or not np.array_equal(z.Q.to_numpy().reshape(-1,n),np.repeat(q[:,None],n,axis=1)):raise ValueError('Support mismatch')
        L=z.L.to_numpy().reshape(-1,n);R=z.R.to_numpy().reshape(-1,n);LF=z.L_screen.to_numpy().reshape(-1,n);RF=z.R_screen.to_numpy().reshape(-1,n);F=g.G_screen.to_numpy();check('screen',F-f.G_screen)
        # Singleton magnitude from aggregate common activity; it cancels from exchanges.
        Z=np.maximum(0,g.common_activity.to_numpy()-abs(L+R).sum(1));C=matrices(L,R);base=np.trace(C,axis1=1,axis2=2)-Z;check('original_G',base-f.G_original)
        pp,X=exchanges(C);nfield+=X.size;sg=sign(X,2*F[:,None]);pos=(sg==1).sum(1);neg=(sg==-1).sum(1);loc=(pos>0)&(neg>0);glob=(f.n_better.to_numpy()>0)&(f.n_worse.to_numpy()>0)
        perms=list(itertools.permutations(range(n)));M=np.column_stack([C[:,np.arange(n),t].sum(1)-Z for t in perms]);check('min',M.min(1)-f.G_min);check('max',M.max(1)-f.G_max)
        for k,(i,j) in enumerate(pp):
            t=list(range(n));t[i],t[j]=t[j],t[i];check('exchange_replay',X[:,k]-(M[:,perms.index(tuple(t))]-base))
        count(counts,samples=len(q),mixed_local=loc,mixed_global=glob,global_mixed_not_local=glob&~loc,local_mixed_not_global=loc&~glob,no_resolved_ascent_but_global=(pos==0)&(f.n_better.to_numpy()>0),no_resolved_descent_but_global=(neg==0)&(f.n_worse.to_numpy()>0),positive_exchanges=sg==1,negative_exchanges=sg==-1,unresolved_exchanges=sg==0)
        ss.append(dict(bb,samples=len(q),mixed_local=int(loc.sum()),mixed_global=int(glob.sum()),positive_exchanges=int((sg==1).sum()),negative_exchanges=int((sg==-1).sum()),unresolved_exchanges=int((sg==0).sum())))
        for k,(i,j) in enumerate(pp):
            dl=L[:,i]-L[:,j];dr=R[:,i]-R[:,j];fl=LF[:,i]+LF[:,j];fr=RF[:,i]+RF[:,j];sl=sign(dl,fl);sr=sign(dr,fr);order=sl*sr;v=sg[:,k];bad=(v!=0)&(order!=0)&(v!=order);count(counts,order_contradictions=bad,resolved_order_zero_exchange=(order!=0)&(v==0),exchange_resolved_order_unresolved=(v!=0)&(order==0))
            ov=threshold_overlap(L[:,i],L[:,j],R[:,i],R[:,j]);check('threshold_overlap',X[:,k]-2*np.sign(dl)*np.sign(dr)*ov)
            count(counts,geometric_zero_overlap=ov==0,nonzero_overlap_unresolved=(ov>0)&(v==0),zero_overlap_resolved_order=(ov==0)&(order!=0))
            if bad.any():raise ValueError('Signed ordering contradiction')
            ib=dict(bb,i=i+1,j=j+1,radius_i=float(z.radius.iloc[i]),radius_j=float(z.radius.iloc[j]));
            for field,y,screen in [('X',X[:,k],2*F),('L_order',dl,fl),('R_order',dr,fr)]:
                state=sign(y,screen);starts=np.r_[0,np.flatnonzero(state[1:]!=state[:-1])+1];ends=np.r_[starts[1:]-1,len(q)-1]
                for s,t in zip(starts,ends):runs.append(dict(ib,field=field,state=int(state[s]),Q_min=q[s],Q_max=q[t],samples=int(t-s+1)))
                for s,t,root,d in roots(q,y,screen):ev.append(dict(ib,field=field,Q_event=root,Q_left=q[s],Q_right=q[t],direction=d,unresolved_gap=int(t-s-1)))
            if not a.summary_only:fields.append(pd.DataFrame(dict(ib,Q=q,X=X[:,k],X_screen=2*F,X_sign=v,L_order=dl,R_order=dr,L_order_sign=sl,R_order_sign=sr,order_product=order,threshold_overlap=ov)))
        if bb['root_segment']:
            r=rg.loc[key];t=float(r.Q_root);l=np.array([np.interp(t,q,x) for x in L.T]);rv=np.array([np.interp(t,q,x) for x in R.T]);lf=np.array([np.interp(t,q,x) for x in LF.T]);rf=np.array([np.interp(t,q,x) for x in RF.T]);ff=float(r.G_screen);old=rpg.get_group(key).set_index('permutation');zz=float(old.singleton_penalty.iloc[0]);c=matrices(l[None,:],rv[None,:]);_,xx=exchanges(c);xx=xx[0];sg0=sign(xx,2*ff);vals=np.array([c[0,np.arange(n),p].sum()-zz for p in perms]);names=['-'.join(str(j+1) for j in p) for p in perms];check('root_permutations',vals-old.loc[names].G.to_numpy());check('root_extrema',np.array([vals.min()-r.G_min,vals.max()-r.G_max,vals[0]-r.G_original]));pos0=int((sg0==1).sum());neg0=int((sg0==-1).sum());gb=int(r.n_better);gw=int(r.n_worse);rb=dict(bb,Q_root=t,G_screen=ff);rr.append(dict(rb,positive_exchanges=pos0,negative_exchanges=neg0,unresolved_exchanges=int((sg0==0).sum()),n_better=gb,n_worse=gw,eta=r.original_position,G_original=r.G_original,G_min=r.G_min,G_max=r.G_max));count(rootcounts,roots=1,mixed_local=pos0>0 and neg0>0,mixed_global=gb>0 and gw>0,no_resolved_ascent_but_global=pos0==0 and gb>0,no_resolved_descent_but_global=neg0==0 and gw>0)
            for k,(i,j) in enumerate(pp):
                dl=l[i]-l[j];dr=rv[i]-rv[j];op=int(sign(dl,lf[i]+lf[j])*sign(dr,rf[i]+rf[j]));rex.append(dict(rb,i=i+1,j=j+1,radius_i=float(z.radius.iloc[i]),radius_j=float(z.radius.iloc[j]),X=xx[k],X_screen=2*ff,X_sign=int(sg0[k]),L_order=dl,R_order=dr,order_product=op))
            for target,want in [('min',r.G_min),('max',r.G_max)]:
                final,steps=path(l,rv,zz,target);check('path_endpoint',np.array([final-want]));check('path_telescoping',np.array([final-vals[0]-sum(s[4] for s in steps)]));bad=sum((s[4]>2*ff if target=='min' else s[4]<-2*ff) for s in steps)
                if bad:raise ValueError('Nonmonotone path')
                ps.append(dict(rb,target=target,steps=len(steps),resolved_steps=sum(abs(s[4])>2*ff for s in steps),flat_steps=sum(abs(s[4])<=2*ff for s in steps),G_start=vals[0],G_end=final,endpoint_error=abs(final-want)))
                for k,s in enumerate(steps):paths.append(dict(rb,target=target,step=k+1,i=s[0]+1,j=s[1]+1,G_before=s[2],G_after=s[3],delta=s[4],resolved=abs(s[4])>2*ff,permutation_before=s[5],permutation_after=s[6]))
    if len(rr)!=len(rt) or counts['samples']!=len(ag) or max(errors.values())>1e-15:raise ValueError('Replay failed '+str(errors))
    dfs={name:pd.DataFrame(rows) for name,rows in [('root_exchange_summary',rr),('root_exchanges',rex),('exchange_events',ev),('exchange_state_runs',runs),('segment_summary',ss),('root_sort_paths',paths),('root_path_summary',ps)]}
    for name,d in dfs.items():d.to_csv(out/(name+'.csv'),index=False)
    kap.to_csv(out/'kappa_postselection.csv',index=False)
    if not a.summary_only:pd.concat(fields,ignore_index=True).to_csv(out/'exchange_fields.csv.gz',index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
    if not a.no_plots and not a.summary_only:
        import plotly.express as px
        r=dfs['root_exchange_summary'];s=r[(r.q_stride==1)&(r.method=='three_point')];px.scatter(s,x='center',y='eta',color='width',hover_data=['W_lo','W_hi','positive_exchanges','negative_exchanges'],title='Original pairing position and resolved elementary exchanges').write_html(str(out/'exchange_geometry.html'))
    ec=dfs['exchange_events'].groupby('field').size().to_dict();pc=dfs['root_path_summary'];report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',v8_manifest_sha256=m8,v10_manifest_sha256=m10,v8_hashes_verified=len(h8),v10_hashes_verified=len(h10),aggregate_rows=len(ag),exchange_evaluations=nfield,root_rows=len(rr),root_exchange_rows=len(rex),field_counts=counts,root_counts=rootcounts,event_counts=ec,state_runs=len(runs),paths=len(ps),path_steps=len(paths),path_flat_steps=int(pc.flat_steps.sum()),replay_max_errors=errors,summary_only=a.summary_only,python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Fixed halves and singleton; exchanges change pairing of perturbation groups, not physical dynamics','Signed ordering and monotone sorting are algebraic; nonzero exchange also requires overlap of signed threshold supports','2 G_screen for margin differences is conservative inherited arithmetic screen, not solver bound','Opposite resolved samples can enclose unresolved plateaus; event interpolation descriptive only, no time ordering','Local extrema are threshold dependent; flat exchanges need not exclude better multi-step permutations','Same selected windows and correlated data; kappa copied postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2));r=dfs['root_exchange_summary'];print(r[(r.q_stride==1)&(r.method=='three_point')&r.center.isin([6,8,8.5,12])][['W_lo','W_hi','Q_root','positive_exchanges','negative_exchanges','unresolved_exchanges','eta']].to_string(index=False))
if __name__=='__main__':main()
