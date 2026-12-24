#!/usr/bin/env python3
"""Sign topology and susceptibility inversion on authenticated discrete support."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from parent_v7_reference import authenticated,csv,sha,roots,interp
KEY=['W_lo','W_hi','q_stride','method','root_id']
def sign(x,f):return np.where(x>f,1,np.where(x<-f,-1,0))
def runs(q,s):
    cuts=np.r_[0,np.flatnonzero((np.diff(q)!=1)|(np.diff(s)!=0))+1,len(q)]
    return [(a,b-1,int(s[a])) for a,b in zip(cuts[:-1],cuts[1:]) if b>a]
def selftest():
    q=np.arange(7); l=q-2.; r=q-4.; f=np.full(7,.1)
    assert (sign(l,f)*sign(r,f)).tolist()==[1,1,0,-1,0,1,1]
    assert roots(q,l,f)[0][2]==2
    assert not roots(np.array([0,2]),np.array([-1.,1.]),np.zeros(2))
    assert len(runs(np.array([0,2]),np.ones(2)))==2
    for a in [-.1,.1]:
        for b in [-.2,.2]:
            assert abs((abs(4+b-a)-abs(-2+a+b))-2)<=.6+1e-14
    print('SELF TEST PASS: sign resolution, gap exclusion, crossings, margin screen')
def main():
    p=argparse.ArgumentParser();p.add_argument('--parent-v3');p.add_argument('--parent-v7');p.add_argument('--out-dir',default='population_geometry_v8');p.add_argument('--no-plots',action='store_true');p.add_argument('--summary-only',action='store_true',help='Preflight: omit large pointwise exports and plots');p.add_argument('--self-test',action='store_true');a=p.parse_args();selftest()
    if a.self_test:return
    if not a.parent_v3 or not a.parent_v7:p.error('Both authenticated parents required')
    b3,h3,m3=authenticated(a.parent_v3,'third_order_fields.csv.gz',['third_order_fields.csv.gz','run_report.json'])
    b7,h7,m7=authenticated(a.parent_v7,'v6_radius_replay.csv',['root_channels.csv','shell_channels.csv','run_report.json'])
    r3=json.loads(b3['run_report.json']);r7=json.loads(b7['run_report.json'])
    if r7['v3_manifest_sha256']!=m3:raise ValueError('v7/v3 genealogy mismatch')
    f=csv(b3['third_order_fields.csv.gz'],True); old=csv(b7['root_channels.csv']); oshell=csv(b7['shell_channels.csv'])
    if len(f)!=r3['field_rows'] or f.duplicated(['W_lo','W_hi','Q','q_stride']).any() or len(old)!=r7['root_rows'] or old.duplicated(KEY).any() or oshell.duplicated(KEY+['radius']).any():raise ValueError('Invalid parent keys/counts')
    prev=oshell.set_index(KEY+['radius']);out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    rrout=[];srout=[];events=[];runout=[];summ=[];af=[];pf=[];widthout=[];kap=[]
    for h in sorted(f.q_stride.unique()):
      unit=f[(f.w_stride==1)&(f.q_stride==h)]
      for method,col,mult in [('three_point','J',1),('five_point','J_five_point',4)]:
        g=unit.pivot(index='Q',columns='W_lo',values=col).sort_index();floor=unit.pivot(index='Q',columns='W_lo',values='arithmetic_floor').reindex_like(g)*mult
        for rr in old[(old.q_stride==h)&(old.method==method)].itertuples(index=False):
          lo=int(rr.W_lo);hi=int(rr.W_hi);w=hi-lo;c=(lo+hi)/2;key=(lo,hi,h,method,rr.root_id);base=dict(zip(KEY,key),width=w,center=c)
          cols=list(range(lo,hi));X=g[cols].to_numpy();F0=floor[cols].to_numpy();q=g.index.to_numpy();mask=np.isfinite(X).all(1)&np.isfinite(F0).all(1)&(F0>=0).all(1);X=X[mask];F0=F0[mask];q=q[mask]
          cut=np.r_[0,np.flatnonzero(np.diff(q)!=1)+1,len(q)];hit=0
          for seg,(start,end) in enumerate(zip(cut[:-1],cut[1:])):
            if start==end:continue
            x=X[start:end];ff=F0[start:end];qs=q[start:end];F=ff.sum(1);S=x.sum(1);A=np.zeros(len(qs));B=np.zeros(len(qs));counts=np.zeros((len(qs),3),int);pairs=[]
            sb=dict(base,segment=seg);isroot=qs[0]<=rr.Q_root<=qs[-1];hit+=int(isroot)
            if w%2:A+=abs(x[:,w//2])
            def record_events(y,screen,field,b):
                ee=roots(qs,y,screen)
                for i,j,z,d in ee:events.append(dict(b,field=field,Q_event=z,Q_left=qs[i],Q_right=qs[j],direction=d,delta_Q=z-rr.Q_root,root_segment=isroot))
                return ee
            for i in range(w//2):
              j=w-1-i;rad=(w-1)/2-i;l=x[:,i];r=x[:,j];fl=ff[:,i];fr=ff[:,j];P=l+r;D=r-l;T=sign(l,fl)*sign(r,fr);A+=abs(P);B+=abs(D);counts[:,0]+=(T==1);counts[:,1]+=(T==-1);counts[:,2]+=(T==0);pairs.append((rad,i,j))
              pb=dict(sb,radius=rad,W_pair_left=lo+i,W_pair_right=lo+j)
              pf.append(pd.DataFrame(dict(pb,Q=qs,L=l,R=r,L_screen=fl,R_screen=fr,P=P,D=D,product=l*r,sign_topology=T)))
              for ia,ib,state in runs(qs,T):runout.append(dict(pb,field='pair_topology',Q_min=qs[ia],Q_max=qs[ib],samples=ib-ia+1,state=state))
              record_events(l,fl,'L',pb);record_events(r,fr,'R',pb)
            G=B-A;GS=2*F;gs=sign(G,GS);ratio=np.divide(B,A,out=np.full_like(A,np.nan),where=A>0)
            af.append(pd.DataFrame(dict(sb,Q=qs,S=S,screen=F,common_activity=A,differential_activity=B,G=G,G_screen=GS,G_sign=gs,Gamma=ratio,n_concordant=counts[:,0],n_discordant=counts[:,1],n_unresolved=counts[:,2],root_segment=isroot)))
            for ia,ib,state in runs(qs,gs):runout.append(dict(sb,radius=np.nan,field='aggregate_margin',Q_min=qs[ia],Q_max=qs[ib],samples=ib-ia+1,state=state))
            ge=record_events(G,GS,'G',dict(sb,radius=np.nan));summ.append(dict(sb,root_segment=isroot,Q_min=qs[0],Q_max=qs[-1],samples=len(qs),G_positive=int((gs==1).sum()),G_negative=int((gs==-1).sum()),G_unresolved=int((gs==0).sum()),concordant_pairs=int(counts[:,0].sum()),discordant_pairs=int(counts[:,1].sum()),unresolved_pairs=int(counts[:,2].sum()),G_crossings=len(ge)))
            if isroot:
              found=roots(qs,S,F);rt=min(found,key=lambda z:abs(z[2]-rr.Q_root)) if found else None
              if rt is None or abs(rt[2]-rr.Q_root)>1e-8:raise ValueError('Root replay mismatch')
              xv=interp(qs,x,rr.Q_root);fv=interp(qs,ff,rr.Q_root);aa=abs(xv[w//2]) if w%2 else 0.;bb=0.;states=[]
              for rad,i,j in pairs:
                l,r=xv[i],xv[j];fl,fr=fv[i],fv[j];pv=l+r;dv=r-l;aa+=abs(pv);bb+=abs(dv);state=int(sign(l,fl)*sign(r,fr));states.append(state);ref=prev.loc[key+(rad,)];srout.append(dict(sb,radius=rad,Q_root=rr.Q_root,L=l,R=r,P=pv,D=dv,screen=fl+fr,sign_topology=state,P_error=abs(pv-ref.P),D_error=abs(dv-ref.D)))
              if w%2:
                ix=w//2;ref=prev.loc[key+(0.,)];srout.append(dict(sb,radius=0.,Q_root=rr.Q_root,L=np.nan,R=np.nan,P=xv[ix],D=0.,screen=fv[ix],sign_topology=np.nan,P_error=abs(xv[ix]-ref.P),D_error=abs(ref.D)))
              ga=bb-aa;fs=float(fv.sum());near=min(ge,key=lambda z:abs(z[2]-rr.Q_root)) if ge else None
              rrout.append(dict(sb,Q_root=rr.Q_root,common_activity=aa,differential_activity=bb,G=ga,G_screen=2*fs,G_sign=int(sign(ga,2*fs)),Gamma=bb/aa if aa else np.nan,common_error=abs(aa-rr.common_activity),differential_error=abs(bb-rr.differential_activity),n_concordant=states.count(1),n_discordant=states.count(-1),n_unresolved=states.count(0),nearest_G_event=near[2] if near else np.nan,delta_Q_G=near[2]-rr.Q_root if near else np.nan))
          if hit!=1:raise ValueError('Ambiguous or missing root support')
    d=pd.DataFrame(rrout);sr=pd.DataFrame(srout);e=pd.DataFrame(events);fields=pd.concat(af,ignore_index=True);sf=pd.concat(pf,ignore_index=True);s=pd.DataFrame(summ)
    err=max(d.common_error.max(),d.differential_error.max(),sr.P_error.max(),sr.D_error.max())
    if len(d)!=len(old) or len(sr)!=len(oshell) or err>1e-15:raise ValueError('v7 replay mismatch')
    # Compare widths at identical Q; no interpolation across gaps.
    for (c,h,m),grp in fields.groupby(['center','q_stride','method']):
      if grp.width.nunique()<2:continue
      z=grp.pivot(index='Q',columns='width',values='G_sign').dropna()
      if z.empty:continue
      for wi in z.columns:
        v=z[wi];widthout.append(dict(center=c,q_stride=h,method=m,width=wi,Q_min=z.index.min(),Q_max=z.index.max(),samples=len(z),positive=int((v==1).sum()),negative=int((v==-1).sum()),unresolved=int((v==0).sum()),all_widths_agree=int((z.nunique(axis=1)==1).sum())))
    for kind,tab,qcol in [('collective_root',d,'Q_root'),('susceptibility_inversion',e[e.field=='G'],'Q_event')]:
      for rr in tab.itertuples(index=False):
        qv=getattr(rr,qcol)
        for formula,C in [('11_over_12',11/12),('4pi_minus_1',1-1/(4*np.pi))]:
          for anchor,n in [('lower',rr.W_lo),('center',rr.center),('upper',rr.W_hi)]:kap.append(dict(kind=kind,W_lo=rr.W_lo,W_hi=rr.W_hi,q_stride=rr.q_stride,method=rr.method,root_id=rr.root_id,segment=rr.segment,Q=qv,formula=formula,anchor=anchor,n=n,kappa=10*C*n/qv,reference=1/6,implied_anchor=qv/(60*C)))
    tables={'root_replay':d,'shell_root_replay':sr,'topology_runs':pd.DataFrame(runout),'sign_events':e,'segment_summary':s,'matched_width_support':pd.DataFrame(widthout),'kappa_postselection':pd.DataFrame(kap)}
    for name,df in tables.items():df.to_csv(out/(name+'.csv'),index=False)
    if not a.summary_only:
      for name,df in [('aggregate_fields',fields),('pair_fields',sf)]:df.to_csv(out/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0,'compresslevel':1})
    if not a.no_plots and not a.summary_only:
      import plotly.express as px
      sel=fields[(fields.q_stride==1)&(fields.method=='three_point')&(fields.width==4)]
      px.scatter(sel,x='Q',y='center',color='G_sign',color_continuous_scale=[(0,'#315a9c'),(.5,'#aaaaaa'),(1,'#c96927')],range_color=[-1,1],hover_data=['G','G_screen','Gamma','n_concordant','n_discordant'],title='Resolved susceptibility dominance, width 4; -1 common, +1 differential').write_html(str(out/'susceptibility_map.html'))
      sel=sf[(sf.q_stride==1)&(sf.method=='three_point')&(sf.W_lo==8)&(sf.W_hi==16)]
      px.scatter(sel,x='Q',y='radius',color='sign_topology',range_color=[-1,1],color_continuous_scale=[(0,'#315a9c'),(.5,'#aaaaaa'),(1,'#c96927')],hover_data=['L','R','product'],title='W8–W16 pair topology: -1 discordant, +1 concordant').write_html(str(out/'center12_pair_topology.html'))
    report=dict(summary_only=a.summary_only,plot_requested=not a.no_plots and not a.summary_only,classification='NUMERICAL_DIAGNOSTIC_ONLY',v3_manifest_sha256=m3,v7_manifest_sha256=m7,v3_hashes_verified=len(h3),v7_hashes_verified=len(h7),root_rows=len(d),shell_replay_rows=len(sr),max_replay_error=float(err),aggregate_rows=len(fields),pair_rows=len(sf),segments=len(s),root_G_sign_counts={str(k):int(v) for k,v in d.G_sign.value_counts().items()},aggregate_G_sign_counts={str(k):int(v) for k,v in fields.G_sign.value_counts().items()},pair_sign_counts={str(k):int(v) for k,v in sf.sign_topology.value_counts().items()},event_counts={str(k):int(v) for k,v in e.field.value_counts().items()},root_segments_with_G_crossing=int(d.nearest_G_event.notna().sum()),matched_width_rows=len(widthout),python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['v7 selected windows only; all available contiguous segments, not all possible winding windows','Inherited arithmetic screens are not solver error bounds','G=B-A includes singleton in A for odd widths; pair topology excludes singleton','G screen=2 sum primitive screens by triangle inequality','Crossings interpolated between resolved opposite signs; unresolved interval not a certified zero; no time ordering inferred','Shared data and overlapping stencils, not independent observations','Kappa postselection only'])
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'output_sha256.txt').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'))
    print(json.dumps(report,indent=2));print(d[(d.q_stride==1)&(d.method=='three_point')&(d.width==4)][['W_lo','W_hi','Q_root','Gamma','G_sign','nearest_G_event','delta_Q_G']].to_string(index=False))
if __name__=='__main__':main()
