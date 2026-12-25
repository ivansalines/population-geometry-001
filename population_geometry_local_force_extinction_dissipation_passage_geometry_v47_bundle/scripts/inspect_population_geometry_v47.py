#!/usr/bin/env python3
"""Read-only force geometry and energy dissipation audit; never import a solver."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
KEY=['Winding','Numberline_Q']; PEAK={1:200,2:789}; ANCHOR={1:.935,2:.82}
SCALE=.9049192532316388

def sha(x): return hashlib.sha256(x).hexdigest()
def verify(z,p,m):
    blob=z.read(p+m); count=0
    for line in blob.decode().splitlines():
        h,n=line.split(maxsplit=1); n=n.lstrip('*').removeprefix('./')
        if sha(z.read(p+n))!=h: raise ValueError('hash mismatch: '+p+n)
        count+=1
    return count,sha(blob)
def srcroot(z): return next(n[:-len('SOURCE_SHA256.txt')] for n in z.namelist() if n.count('/')==1 and n.endswith('/SOURCE_SHA256.txt'))
def csv(z,p):return pd.read_csv(io.BytesIO(z.read(p)),compression='gzip' if p.endswith('.gz') else None,float_precision='round_trip')
def local_ratio(e,r,q,f,dt):
    # E_after = E_before*(1-relE), positive diagnostic energy only.
    return (e*r/(1-r))/(q*f*f*dt)
def med(a): return float(np.median(a)) if len(a) else np.nan
def quant(a,p):return float(np.quantile(a,p)) if len(a) else np.nan
def base_samples(g):
    g=g.sort_values('k').copy(); k=g.k.to_numpy(); E=g.E.to_numpy(); dt=g.dt.to_numpy();
    if np.any(np.diff(k)<=0) or np.any(np.diff(E)>1e-10) or not E[0]>E[-1]>0 or np.any(dt<=0): raise ValueError('invalid monotone positive trajectory')
    g['p']=(E[0]-E)/(E[0]-E[-1]); g['T']=np.r_[0,np.cumsum(np.diff(k)*(dt[1:]+dt[:-1])*.5*SCALE)]
    g['Fpre']=g.F; g['drop']=g.E*g.relE/(1-g.relE)
    g['ratio']=local_ratio(g.E,g.relE,g.Numberline_Q,g.F,g.dt)
    # dt_report is after possible growth. If growth only after multiples of 50,
    # dt_used is between report/1.2 and report, including cap/no-growth.
    g['ratio_hi']=g.ratio*np.where((g.k%50==0)&(g.k>0),1.2,1.)
    return g

def exact_samples(z,p,q):
    name=f'{p}W4_Q{q}.csv.gz'; meta=json.loads(z.read(f'{p}W4_Q{q}.json'))
    assert sha(z.read(name))==meta['ledger_sha256'] and meta['complete']
    d=csv(z,name); d=d[(d.accepted==1)|(d.attempt_index==0)].copy(); assert len(d)==meta['accepted_count']+1
    assert d.attempt_index.is_monotonic_increasing and not d.attempt_index.duplicated().any()
    d['k']=np.arange(len(d)); d['T']=d.dt_used.cumsum(); d['E']=d.energy; d['p']=(d.E.iloc[0]-d.E)/(d.E.iloc[0]-d.E.iloc[-1]); d['Fpre']=d.force_pre
    d['drop']=-d.E.diff(); d['ratio']=d['drop']/(q*d.Fpre**2*d.dt_used); d['ratio_hi']=d.ratio
    return d

def region(g,a,b,q,mode):
    x=g[(g.p>=a)&(g.p<=b)&g.Fpre.notna()&(g.Fpre>0)&(g.k>0)].copy(); f=x.Fpre.to_numpy(); r=x.ratio.to_numpy(); ok=np.isfinite(r)&(r>=0); r=r[ok]; rh=x.ratio_hi.to_numpy()[ok];
    if not len(x): return {},[]
    # Endpoint-clipped interpolation of crossing times; repeated p retains first crossing.
    p=g.p.to_numpy(); u,idx=np.unique(p,return_index=True); t=np.interp([a,b],u,g['T'].to_numpy()[idx]); k=np.interp([a,b],u,g.k.to_numpy()[idx]); de=(g.E.iloc[0]-g.E.iloc[-1])*(b-a)
    # Sparse quadrature across observed endpoints only, not a reconstruction of actual F² integral.
    tt=x['T'].to_numpy(); ff=f*f; observed_drop=float(x.E.iloc[0]-x.E.iloc[-1]);
    pred=float(q*np.sum(np.diff(tt)*(ff[:-1]+ff[1:])*.5))
    pred_min=float(q*np.sum(np.diff(tt)*np.minimum(ff[:-1],ff[1:])))
    p10=quant(f,.1); low=x.Fpre<=2*p10
    row=dict(samples=len(x),p_start=a,p_end=b,step_est=k[1]-k[0],T_est=t[1]-t[0],energy_drop_window=de,rate_est=de/(t[1]-t[0]) if t[1]>t[0] else np.nan,F_min=float(f.min()),F_p10=p10,F_median=med(f),F_p90=quant(f,.9),p_at_F_min=float(x.p.iloc[np.argmin(f)]),ratio_median=med(r),ratio_hi_median=med(rh),ratio_p10=quant(r,.1),ratio_p90=quant(r,.9),ratio_low_force_median=med(x.loc[low,'ratio'].dropna().to_numpy()),ratio_low_force_hi_median=med(x.loc[low,'ratio_hi'].dropna().to_numpy()),ratio_positive_count=int((r>0).sum()),ratio_valid_count=len(r),observed_sample_drop=observed_drop,F2_trap_integral=pred,F2_min_endpoint_integral=pred_min,F2_trap_over_drop=pred/observed_drop if observed_drop>0 else np.nan,F2_min_endpoint_over_drop=pred_min/observed_drop if observed_drop>0 else np.nan)
    if mode=='exact':
        # Exact sum for the accepted updates whose post-state lies in the band.
        expected=float(q*np.sum(x.dt_used*x.Fpre**2)); actual=float(x['drop'].sum());row.update(exact_F2_sum=expected,exact_drop_sum=actual,exact_sum_ratio=actual/expected if expected>0 else np.nan)
    cores=[]
    for m in (1.5,2.,4.,8.):
        mask=f<=m*p10; y=x[mask]; n=len(y); spanp=float(y.p.iloc[-1]-y.p.iloc[0]) if n else np.nan; spanT=float(y['T'].iloc[-1]-y['T'].iloc[0]) if n else np.nan
        # Connected-pair occupation is descriptive; missed excursions between samples possible.
        both=mask[:-1]&mask[1:]; either=mask[:-1]|mask[1:]; delta=np.diff(tt); dk=np.diff(x.k.to_numpy());
        cores.append(dict(multiplier=m,threshold=m*p10,samples_below=n,sample_fraction=n/len(x),p_first=float(y.p.iloc[0]) if n else np.nan,p_last=float(y.p.iloc[-1]) if n else np.nan,p_span=spanp,p_span90=quant(y.p.to_numpy(),.95)-quant(y.p.to_numpy(),.05) if n else np.nan,T_span=spanT,T_both_endpoints=float(delta[both].sum()),T_either_endpoint=float(delta[either].sum()),step_both_endpoints=int(dk[both].sum()),step_either_endpoint=int(dk[either].sum()),segments=int(np.sum(mask & ~np.r_[False,mask[:-1]]))))
    return row,cores

def test():
    assert abs(local_ratio(9.,.1,2.,1.,.5)-1)<1e-12
    p=np.linspace(0,1,101); g=pd.DataFrame(dict(k=np.arange(101),p=p,T=p,E=2-p,Fpre=np.ones(101),ratio=np.ones(101),ratio_hi=np.ones(101)))
    r,c=region(g,.2,.4,1,'historical');assert abs(r['T_est']-.2)<1e-12 and abs(c[1]['p_span']-.2)<1e-12 and c[1]['segments']==1
    print('V47 SELF TEST PASS: local energy-drop identity, clipped residence, low-force geometry')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out-dir',required=True);a=ap.parse_args();out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True);test()
    path=ROOT/'inputs/parent_v46_sendback.zip';expected=(ROOT/'inputs/parent_sha256.txt').read_text().split()[0];assert sha(path.read_bytes())==expected
    with zipfile.ZipFile(path) as z:
        rt=srcroot(z);n46,h46=verify(z,rt,'SOURCE_SHA256.txt');o46,ho46=verify(z,'population_geometry_v46/','output_sha256.txt');parent=z.read(rt+'inputs/parent_v45_sendback.zip'); assert sha(parent)==z.read(rt+'inputs/parent_sha256.txt').decode().split()[0]
        v46=csv(z,'population_geometry_v46/force_clock_controls.csv')
    with zipfile.ZipFile(io.BytesIO(parent)) as z:
        rt=srcroot(z);n45,h45=verify(z,rt,'SOURCE_SHA256.txt');o45,ho45=verify(z,'population_geometry_v45/','output_sha256.txt');d=csv(z,'population_geometry_v45/historical_samples.csv.gz');inv=csv(z,'population_geometry_v45/log_inventory.csv');win=csv(z,'population_geometry_v45/dominant_windows.csv');
        p=rt+'inputs/v44_source/inputs/reference_v43a/ledgers/'; exact={q:exact_samples(z,p,q) for q in (216,1269)}
    print('Authenticated v46',n46,o46,'v45',n45,o45,'samples',len(d),flush=True)
    rows=[];cores=[]; local=[]; controls=[]
    win=win[(win['mode']=='historical')&(win.criterion=='step')&np.isclose(win.width,.01)].set_index(KEY)
    good=set(map(tuple,inv.loc[(inv.status=='Converged')&(inv.archive_match=='MATCH_PRINTED'),KEY].to_numpy()))
    def add(g,w,q,mode,kind,a,b):
        r,c=region(g,a,b,q,mode);key=dict(Winding=w,Numberline_Q=q,mode=mode,kind=kind)
        if not r:return
        rows.append({**key,**r});cores.extend({**key,**v} for v in c)
    for (w,q),g in d.groupby(KEY,sort=True):
        if (w,q) not in good:continue
        g=base_samples(g);r=win.loc[(w,q)];add(g,w,q,'historical','dominant_1pct',r.p_start,r.p_end)
        if w in PEAK and PEAK[w]-14<=q<=PEAK[w]:
            c=ANCHOR[w];
            for kind,a,b in [('fixed_before',c-.015,c-.005),('fixed_core',c-.005,c+.005),('fixed_after',c+.005,c+.015)]:add(g,w,q,'historical',kind,a,b)
            x=g[(g.p>=c-.015)&(g.p<=c+.015)&g.Fpre.notna()];local.append(x[KEY+['k','p','T','E','Fpre','dt','relE','ratio','ratio_hi']])
        if w==4 and q in exact:
            ex=exact[q];ix=g.k.to_numpy();assert np.max(np.abs(g.E.to_numpy()-ex.E.to_numpy()[ix]))<1e-8
            # Match historical printed F to exact pre-update force (rounding allowance).
            m=g.Fpre.notna().to_numpy();assert np.allclose(g.Fpre.to_numpy()[m],ex.Fpre.to_numpy()[ix[m]],rtol=.00051,atol=1e-14)
            # Same sampled nodes but exact accumulated times and exact local ratios.
            sp=ex.iloc[ix].copy();
            for kind,a,b in [('dominant_1pct',r.p_start,r.p_end),('early',.1,.5),('middle',.5,.9),('late',.9,.99),('tail',.99,.999)]:
                if kind!='dominant_1pct':add(g,w,q,'historical',kind,a,b)
                add(ex,w,q,'exact',kind,a,b);add(sp,w,q,'exact_sampled',''+kind,a,b)
            valid=ex.k>0;rr=ex.loc[valid,'ratio'].to_numpy(); controls.append(dict(Winding=w,Numberline_Q=q,accepted=int(valid.sum()),exact_total_T=float(ex['T'].iloc[-1]),exact_ratio_median=med(rr),exact_ratio_p10=quant(rr,.1),exact_ratio_p90=quant(rr,.9),exact_energy_drop=float(ex['drop'].sum()),exact_F2_sum=float(q*np.sum(ex.dt_used*ex.Fpre**2)),exact_total_dissipation_ratio=float(ex['drop'].sum()/(q*np.sum(ex.dt_used*ex.Fpre**2)))))
    f=pd.DataFrame(rows);c=pd.DataFrame(cores);l=pd.concat(local,ignore_index=True);ct=pd.DataFrame(controls)
    edge=f[(f.kind=='fixed_core')&(f['mode']=='historical')];assert len(edge)==30
    # Cross-check previously reported force minima, allowing edge floating-point equality only.
    j=edge.merge(v46,on=KEY,suffixes=('','_parent'));assert len(j)==30 and np.allclose(j.F_min,j.F_min_parent,rtol=1e-10)
    summary=[]
    for w,g in edge.groupby('Winding'):
        g=g.sort_values('Numberline_Q');a0,a1=g.iloc[0],g.iloc[-1]; h=c[(c.Winding==w)&(c.kind=='fixed_core')&(c.multiplier==2)].sort_values('Numberline_Q'); h0,h1=h.iloc[0],h.iloc[-1]
        summary.append(dict(Winding=int(w),Q_first=int(a0.Numberline_Q),Q_peak=int(a1.Numberline_Q),F_min_drop=a0.F_min/a1.F_min,F_p10_drop=a0.F_p10/a1.F_p10,core_p_span90_first=h0.p_span90,core_p_span90_peak=h1.p_span90,core_p_span_first=h0.p_span,core_p_span_peak=h1.p_span,core_T_both_first=h0.T_both_endpoints,core_T_both_peak=h1.T_both_endpoints,ratio_low_force_first=a0.ratio_low_force_median,ratio_low_force_peak=a1.ratio_low_force_median,ratio_low_force_hi_peak=a1.ratio_low_force_hi_median,trap_over_drop_peak=a1.F2_trap_over_drop,min_endpoint_over_drop_peak=a1.F2_min_endpoint_over_drop))
    es=pd.DataFrame(summary)
    scales=[]
    for (w,m),g in c[c.kind.eq('fixed_core')].groupby(['Winding','multiplier']):
        g=g.sort_values('Numberline_Q'); a0,a1=g.iloc[0],g.iloc[-1]; scales.append(dict(Winding=int(w),multiplier=m,Q_first=int(a0.Numberline_Q),Q_peak=int(a1.Numberline_Q),span90_contraction=a0.p_span90/a1.p_span90,step_pair_growth=a1.step_both_endpoints/a0.step_both_endpoints,T_pair_growth=a1.T_both_endpoints/a0.T_both_endpoints,log_width_force_slope=float(np.polyfit(np.log(g.threshold),np.log(g.p_span90),1)[0])))
    sc=pd.DataFrame(scales)
    for name,df in [('region_dissipation',f),('low_force_geometry',c),('edge_sample_diagnostics',l),('exact_controls',ct),('edge_summary',es),('threshold_sensitivity',sc)]:df.to_csv(out/(name+'.csv'),index=False)
    fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for i,w in enumerate(PEAK):
        g=edge[edge.Winding==w].sort_values('Numberline_Q');h=c[(c.Winding==w)&(c.kind=='fixed_core')&(c.multiplier==2)].sort_values('Numberline_Q');
        ax[i,0].semilogy(g.Numberline_Q,g.F_min,'o-',label='min');ax[i,0].semilogy(g.Numberline_Q,g.F_p10,'s--',label='p10');ax[i,0].set(title=f'W{w}: force',xlabel='Q',ylabel='relative force');ax[i,0].legend()
        ax[i,1].semilogy(h.Numberline_Q,h.p_span90,'o-',label='5–95% low-force sample span');ax[i,1].set(title='Energy localization',xlabel='Q',ylabel='fraction of total energy drop');ax[i,1].legend(fontsize=7)
        ax[i,2].plot(g.Numberline_Q,g.ratio_low_force_median,'o-',label='using reported dt');ax[i,2].plot(g.Numberline_Q,g.ratio_low_force_hi_median,'s--',label='max growth correction');ax[i,2].axhline(1,color='gray',ls=':');ax[i,2].set(title='Local dissipation ratio',xlabel='Q',ylabel='diagnostic drop / Q F² dt');ax[i,2].legend(fontsize=7)
    fig.savefig(out/'force_extinction_geometry.png',dpi=150);plt.close(fig)
    limits=['Energy diagnostic uses centered gradients; conservative Laplacian is not necessarily its discrete gradient. Local dissipation ratio need not equal one.','Historical force is pre-update, energy post-update; relE reconstructs the local drop for positive monotone energy. Printed values and possible dt growth limit accuracy. Ratio endpoints use nominal printed values, not rigorous rounding bounds.','Sparse F² quadrature is a diagnostic only, not a bound; spikes and unobserved between-sample variation can dominate. Exact W4 controls do not establish W1/W2 time accuracy.','Low-force core is defined by sample p10 multiples within a selected band; sample spans and pair occupations are not continuous residence or connected state-space widths. Energy progress is not state-space distance.','Final 15 points and fixed centers inherited retrospectively from v46. No physical time, metastability, bifurcation, gate or causal inference. Stiffness cases excluded from normalized equilibrium analysis.']
    report=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='derived_v46_v45_no_solver',parent_v46_source_verified=n46,parent_v46_outputs_verified=o46,parent_v46_manifest_sha256=ho46,parent_v45_source_verified=n45,parent_v45_outputs_verified=o45,parent_v45_manifest_sha256=ho45,sample_rows=len(d),historical_cases=len(good),region_rows=len(f),core_rows=len(c),edge_sample_rows=len(l),threshold_sensitivity_rows=len(sc),exact_controls=len(ct),edge_parent_force_min_matches=len(j),limitations=limits)
    (out/'run_report.json').write_text(json.dumps(report,indent=2)+'\n');(out/'scientific_summary.json').write_text(json.dumps(dict(report=report,edge_summary=json.loads(es.to_json(orient='records')),exact_controls=json.loads(ct.to_json(orient='records')),threshold_sensitivity=json.loads(sc.to_json(orient='records'))),indent=2)+'\n');
    lines=['# v47 — Local force extinction and dissipation–passage geometry','',f'Authenticated v46 {n46} source / {o46} output files; v45 {n45} source / {o45} outputs. No solver executed.','## Edge results']
    for s in summary:lines.append(f"- W{s['Winding']}: Fmin falls {s['F_min_drop']:.5g}x; 2*p10 energy span (5–95% sampled positions) {s['core_p_span90_first']:.6g} → {s['core_p_span90_peak']:.6g}; local nominal dissipation ratio (low-force samples) {s['ratio_low_force_first']:.5g} → {s['ratio_low_force_peak']:.5g}.")
    lines+=['','## Exact W4 controls']+[f"- Q{int(r.Numberline_Q)}: diagnostic energy drop / accepted-step sum of Q F_pre² dt = {r.exact_total_dissipation_ratio:.6g}." for _,r in ct.iterrows()]+['','## Threshold sensitivity']+[f"- W{int(r.Winding)}, threshold {r.multiplier:g} × F_p10: width contraction {r.span90_contraction:.5g}x; sampled-pair step growth {r.step_pair_growth:.5g}x." for _,r in sc.iterrows()]+['','## Limits']+['- '+v for v in limits];(out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(lines)+'\n');(out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes())
    (out/'output_sha256.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='output_sha256.txt'));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
