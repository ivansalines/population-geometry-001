#!/usr/bin/env python3
"""Historical log metrology; no integration or solver execution."""
import argparse, csv, gzip, hashlib, json, math, re, sys
from pathlib import Path
from decimal import Decimal
from collections import defaultdict
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'inputs'
NUM=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
FRACTIONS=(.5,.9,.99,.999,.9999)
THRESHOLDS=(1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,5e-8)
REF_KEYS=((4,216),(4,1269))

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def authenticate(folder, subset=None, expected=None):
    p=folder/'output_sha256.txt'
    if expected and sha(p)!=expected: raise ValueError('parent manifest changed: '+str(p))
    n=0
    for line in p.read_text().splitlines():
        h,name=line.split(maxsplit=1); name=name.strip().removeprefix('./')
        if subset is not None and name not in subset: continue
        if sha(folder/name)!=h: raise ValueError('parent file changed: '+name)
        n+=1
    if subset is not None and n!=len(subset): raise ValueError('parent manifest incomplete')
    return n

def interval(token):
    v=Decimal(token); half=Decimal('0.5')*Decimal(10)**v.as_tuple().exponent
    return float(v-half),float(v+half)

def agrees(value, token):
    lo,hi=interval(token); eps=32*np.finfo(float).eps*max(abs(value),abs(lo),abs(hi),1e-30)
    return lo-eps<=value<=hi+eps

def field(line,name,required=True):
    m=re.search(re.escape(name)+r'\s*=\s*('+NUM+')',line)
    if m: return m.group(1)
    if required: raise ValueError('missing '+name+' in '+line[:160])
    return None

def parse(path):
    rows=[]; status='Unknown'; terminal=None; initial=None; active=False
    opener=gzip.open if path.name.endswith('.gz') else open
    with opener(path,'rt',encoding='utf-8',errors='strict') as f:
        for line in f:
            if '=== Aggressive relaxation to Q =' in line:
                if active or initial: raise ValueError('multiple relaxations per file')
                active=True
            if not active: continue
            if '=== Stability test' in line or 'Stationary candidate' in line: active=False;continue
            if line.lstrip().startswith('Initial:'):
                if initial: raise ValueError('duplicate initial')
                initial={k:field(line,k) for k in ('E','Q','dt')}; rows.append(dict(k=0,**initial,F=None,lam=None,relE=None)); continue
            converged='Converged (aggressive)' in line
            if converged or re.match(r'^\s*step\s*=',line):
                if initial is None: raise ValueError('missing initial state')
                r=dict(k=int(field(line,'step')),E=field(line,'E'),Q=field(line,'Q'),dt=field(line,'dt'),F=field(line,'||F||'),lam=field(line,'λ',False),relE=field(line,'relΔE',False))
                if rows[-1]['k']==r['k'] and converged:
                    if any(float(rows[-1][x])!=float(r[x]) for x in ('E','Q','dt','F')): raise ValueError('conflicting terminal sample')
                else:
                    if r['k']<=rows[-1]['k']: raise ValueError('nonincreasing sample index')
                    rows.append(r)
                if converged: status='Converged';terminal=r;active=False;continue
            if 'stiffness' in line.lower() and 'dt_min' in line or 'Troppi backtracking' in line:
                status='Stiffness';active=False;continue
            if 'reached max_steps' in line: status='MaxSteps';active=False;continue
    if initial is None or len(rows)<2: raise ValueError('no usable relaxation history')
    q=float(initial['Q']); qi=round(q)
    if qi<=0 or not agrees(qi,initial['Q']): raise ValueError('Q not a positive population integer')
    if not all(agrees(qi,r['Q']) for r in rows): raise ValueError('inconsistent Q')
    for r in rows:
        for c in ('E','dt','Q','F'):
            if r[c] is not None and not math.isfinite(float(r[c])): raise ValueError('nonfinite sample')
        if float(r['dt'])<=0 or (r['F'] is not None and float(r['F'])<0): raise ValueError('invalid dt/force')
    return qi,rows,status,terminal

def gaussian_fingerprint():
    # Exact supplied grid, Gaussian, floor, quadrature and diagnostic central differences.
    # Homogeneous terms scale Q, Q**1.5, Q**2. No calls to the relaxation solver.
    R=np.linspace(.2,20,400); Z=np.linspace(-20,20,400); RR,ZZ=np.meshgrid(R,Z,indexing='ij'); dr=R[1]-R[0];dz=Z[1]-Z[0]
    def integ(x):return 2*np.pi*np.sum(x*RR)*dr*dz
    u=np.maximum(np.exp(-((RR-8)**2/(2*1.5**2)+ZZ**2/(2*1.5**2))),1e-15);u=u/np.sqrt(integ(u*u))
    ur=np.zeros_like(u);uz=np.zeros_like(u);ur[1:-1]=(u[2:]-u[:-2])/(2*dr);uz[:,1:-1]=(u[:,2:]-u[:,:-2])/(2*dz)
    return (integ(.5*(ur**2+uz**2+u**2)),integ(.5*u*u/RR**2),integ(-u**3/3),integ(.5*u**4/4))

def infer_w(q,token,c):
    a,b,d,e=c; candidates=[w for w in range(1,37) if agrees(q*(a+b*w*w)+q**1.5*d+q*q*e,token)]
    if len(candidates)!=1: raise ValueError('initial energy fingerprint nonunique/unmatched: '+str(candidates))
    return candidates[0]

def clock(rows,period=50,growth=1.2,cap=None,floor=None,maxgap=5000):
    k=np.array([r['k'] for r in rows],dtype=np.int64);dt=np.array([float(r['dt']) for r in rows]); dlo,dhi=np.array([interval(r['dt']) for r in rows]).T
    a=k[:-1];b=k[1:];delta=b-a
    if np.max(delta)>maxgap: raise ValueError('gap exceeds max-gap; not silently bridged')
    if np.any(b//period-a//period>1000): raise ValueError('too many growth slots')
    if np.any(dlo[1:]>dhi[:-1]*growth**(b//period-a//period)*(1+1e-12)): raise ValueError('reported dt exceeds possible growth')
    if cap is not None and np.any(dlo>cap*(1+1e-12)):raise ValueError('sample dt exceeds declared cap')
    if floor is not None and np.any(dhi<floor*(1-1e-12)):raise ValueError('sample dt below declared accepted floor')
    lo=np.zeros(len(a));hi=np.zeros(len(a));last_hi=np.zeros(len(a));j=a+1
    # For each accepted update j: possible growth BEFORE j and AFTER j (including j).
    # Segment updates having the same two counts; vectorized over all log intervals.
    while np.any(j<=b):
        valid=j<=b; stop=np.minimum(b,((j-1)//period+1)*period); count=np.maximum(0,stop-j+1)
        before=(j-1)//period-a//period; after=b//period-(j-1)//period
        up=dhi[:-1]*growth**np.maximum(0,before); low=dlo[1:]/growth**np.maximum(0,after)
        if cap is not None: up=np.minimum(up,cap)
        if floor is not None: low=np.maximum(low,floor)
        if np.any(valid & (low>up*(1+1e-12))):raise ValueError('incompatible adaptive bounds')
        lo+=count*low;hi+=count*up;last_hi=np.where(valid,up,last_hi);j=np.where(valid,stop+1,j)
    # Tiny outward allowance for floating-point evaluation/summation. Conditional, not confidence intervals.
    lo*=1-1e-10;hi*=1+1e-10
    trap=delta*(dt[:-1]+dt[1:])/2
    geo=delta*np.sqrt(dt[:-1]*dt[1:]); mid=np.sqrt(lo*hi)
    return dict(k=k,dt=dt,block_lo=lo,block_hi=hi,last_hi=last_hi,trap=trap,geometric=geo,envelope_geometric=mid)

def cum(x):return np.r_[0,np.cumsum(x,dtype=float)]

def archive_match(a,rows,status,terminal):
    if a is None:return 'NO_ARCHIVE_ROW'
    if status!='Converged':return 'STATUS_ONLY_'+('MATCH' if status==a.Type else 'DIFFERENT')
    if a.Type!=status:return 'TYPE_MISMATCH'
    if int(a.Step)!=terminal['k']:return 'STEP_MISMATCH'
    fields=[(a.E,'E'),(a['dt'],'dt'),(a['||F||'],'F'),(a.Q,'Q')]
    return 'MATCH_PRINTED' if all(agrees(float(v),terminal[s]) for v,s in fields) else 'TERMINAL_VALUE_MISMATCH'

def read_reference(key,ref):
    w,q=key; path=ref/f'ledgers/W{w}_Q{q}.csv.gz'; meta=json.loads(path.with_suffix('').with_suffix('.json').read_text())
    if sha(path)!=meta['ledger_sha256'] or not meta['complete']:raise ValueError('ledger authentication failed')
    df=pd.read_csv(path); ix=df.attempt_index.to_numpy();acc=df.accepted.to_numpy();d=df.dt_used.to_numpy();
    if not np.array_equal(ix,np.arange(len(df))) or ix[-1]!=meta['attempt_count'] or acc[0]!=0 or d[0]!=0 or not np.isin(acc,[0,1]).all() or int(acc.sum())!=meta['accepted_count']:raise ValueError('ledger incomplete')
    accepted=df.loc[(df.accepted==1)|(df.attempt_index==0)].reset_index(drop=True)
    if not (np.isfinite(accepted[['dt_used','energy','force_norm','force_pre']]).all().all() and (accepted.dt_used.iloc[1:]>0).all() and (np.diff(accepted.energy)<=0).all()):raise ValueError('invalid accepted trajectory')
    accepted['T']=np.cumsum(accepted.dt_used.to_numpy());return accepted,meta

def compare_samples(rows,df,meta,period,growth,cap):
    # Historical dt is the *next proposal*, not the accepted dt. Check all printed fields against ledger.
    for r in rows:
        k=r['k']; s=df.iloc[k]
        if k==0:
            if not agrees(s.energy,r['E']):return False
            continue
        nxt=s.dt_used
        if k%period==0 and s.backtracks_before_accept==0:nxt=min(nxt*growth,cap)
        if not (agrees(s.energy,r['E']) and agrees(s.force_pre,r['F']) and agrees(nxt,r['dt'])):return False
        if r['lam'] is not None and not agrees(s.lambda_pre,r['lam']):return False
        if r['relE'] is not None and not agrees(s.relE,r['relE']):return False
    return rows[-1]['k']==meta['terminal_step']

def first(mask):
    ix=np.flatnonzero(mask);return int(ix[0]) if len(ix) else None

def last_entry(mask):
    if not mask[-1]:return None
    ix=np.flatnonzero(~mask);return int(ix[-1]+1) if len(ix) else 0

def summarize_crossings(case,rows,c,estimate,energy_out,force_out,ref_df=None):
    k=c['k'];lo=cum(c['block_lo']);hi=cum(c['block_hi']);t=cum(estimate);E=np.array([float(r['E']) for r in rows]);F=np.array([np.nan if r['F'] is None else float(r['F']) for r in rows]);
    # Valid printed monotonicity check includes rounding bins. Never infer energetic access from an unfinished run.
    elo,ehi=np.array([interval(r['E']) for r in rows]).T
    mono=not np.any(elo[1:]>ehi[:-1]); drop=E[0]-E[-1]; complete=case['log_status']=='Converged' and case['archive_match']=='MATCH_PRINTED'
    if complete and mono and drop>0:
        for p in FRACTIONS:
            # Target is affine combination of initial/final energies; account for printed rounding.
            target=(1-p)*E[0]+p*E[-1];target_lo=(1-p)*elo[0]+p*elo[-1];target_hi=(1-p)*ehi[0]+p*ehi[-1]
            ip=first(elo<=target_hi);ic=first(ehi<=target_lo); i=first(E<=target)
            if ip is None or ic is None or i is None:continue
            j=max(0,ip-1);i0=max(0,i-1); frac=np.clip((E[i0]-target)/max(E[i0]-E[i],1e-300),0,1);est=t[i0]+frac*(t[i]-t[i0]);
            # Tail bounds from disjoint full blocks, without subtracting unrelated cumulative bounds.
            al=lo[j];ah=hi[ic];sl=float(np.sum(c['block_lo'][ic:]));sh=float(np.sum(c['block_hi'][j:]));sett=t[-1]-est
            d=dict(**case,fraction=p,step_lower=int(k[j]),step_upper=int(k[ic]),T_access_est=est,T_access_lo=al,T_access_hi=ah,T_settling_est=sett,T_settling_lo=sl,T_settling_hi=sh,chi_est=sett/est if est>0 else np.nan,chi_lo=sl/ah if ah>0 else np.nan,chi_hi=sh/al if al>0 else np.nan)
            if ref_df is not None:
                et=ref_df.energy.to_numpy();idx=first(et<=((1-p)*et[0]+p*et[-1]));truth=ref_df['T'].iloc[idx];d.update(T_access_exact=truth,T_settling_exact=ref_df['T'].iloc[-1]-truth,chi_exact=(ref_df['T'].iloc[-1]-truth)/truth,exact_inside_bounds=bool(al<=truth<=ah))
            energy_out.append(d)
    # F is evaluated at state k-1. Time estimate uses report dt as proxy only; bracket uses max accepted size.
    f_lo=np.full(len(rows),np.nan);f_hi=f_lo.copy()
    for i,r in enumerate(rows):
        if r['F'] is not None:f_lo[i],f_hi[i]=interval(r['F'])
    pre_t=t.copy();pre_t[1:]=np.maximum(t[:-1],t[1:]-np.minimum(c['dt'][1:],estimate))
    pre_lo=lo.copy();pre_lo[1:]=np.maximum(lo[:-1],lo[1:]-c['last_hi']);pre_hi=hi.copy()
    for threshold in THRESHOLDS:
        valid=np.isfinite(F); mask=valid&(F<threshold);certain=valid&(f_hi<threshold);above=valid&(f_lo>=threshold)
        ix=first(mask); pers=last_entry(mask[1:]);pers=None if pers is None else pers+1
        # Sampled events are not true continuous/dense crossings. Persistent entry is only on sampled suffix.
        row=dict(**case,threshold=threshold,first_sample_step=int(k[ix]) if ix is not None else None,first_sample_T_est=pre_t[ix] if ix is not None else None,first_sample_T_lo=pre_lo[ix] if ix is not None else None,first_sample_T_hi=pre_hi[ix] if ix is not None else None,persistent_sample_step=int(k[pers]) if pers is not None else None,persistent_sample_T_est=pre_t[pers] if pers is not None else None,persistent_sample_T_lo=pre_lo[pers] if pers is not None else None,persistent_sample_T_hi=pre_hi[pers] if pers is not None else None,sampled_delay_est=pre_t[pers]-pre_t[ix] if pers is not None and ix is not None else None,certain_below_samples=int(certain.sum()),certain_above_samples=int(above.sum()),rounding_ambiguous_samples=int((valid&~certain&~above).sum()))
        if ref_df is not None:
            # Exact post-state force at every accepted node, including initial.
            m=ref_df.force_norm.to_numpy()<threshold; ii=first(m);pp=last_entry(m);tt=ref_df['T'].to_numpy();row.update(first_exact_T=tt[ii] if ii is not None else None,persistent_exact_T=tt[pp] if pp is not None else None,exact_delay=tt[pp]-tt[ii] if pp is not None and ii is not None else None)
        force_out.append(row)
    return mono

def feature_targets(pop):
    records=[]
    for w in (1,2):
        sub=pop[(pop.Winding==w)&(pop.Type=='Converged')]; peak=sub.loc[sub.Step.idxmax()];p=int(peak.Numberline_Q);a=int(peak.Q_low);b=int(peak.Q_high)
        run=sub[sub.Numberline_Q.between(a,b)];trough=run.loc[run.Step.idxmin()];qmin=int(trough.Numberline_Q)
        # Include earlier fragmented convergence, and the W1 first post-peak converged control.
        pre=sub[sub.Numberline_Q<=p];qfirst=int(pre.Numberline_Q.min());qpremin=int(pre.loc[pre.Step.idxmin()].Numberline_Q)
        post=sub[sub.Numberline_Q>p];qpost=int(post.Numberline_Q.min()) if w==1 and len(post) else None
        left=max(1,qfirst-10);right=min(4000,max(b,qpost or b)+10)
        for _,r in pop[(pop.Winding==w)&pop.Numberline_Q.between(left,right)].iterrows():
            q=int(r.Numberline_Q);priority=(q in {a,b,qmin,qfirst,qpremin,qpost} or abs(q-p) in (0,1,2,4,8,16,32) or abs(q-qmin) in (1,2,4,8,16,32) or abs(q-qpremin) in (1,2,4,8) or (qpost is not None and abs(q-qpost) in (1,2,4)))
            region='peak_bearing_converged_run' if a<=q<=b else 'earlier_fragmented_or_exterior' if q<a else 'postpeak_or_exterior'
            records.append(dict(Winding=w,Numberline_Q=q,Type=r.Type,Step=int(r.Step),peak_Q=p,peak_run_low=a,peak_run_high=b,run_minimum_step_Q=qmin,prepeak_minimum_step_Q=qpremin,first_postpeak_control_Q=qpost,offset_from_peak=q-p,offset_from_minimum=q-qmin,priority=int(priority),region=region))
    return records

EMPTY_COLUMNS={'adjacent_profiles.csv':['Winding','Q_left','Q_right','fraction','delta_access','delta_settling','delta_chi'], 'rejected_logs.csv':['path','reason'], 'duplicate_logs.csv':['path','sha256','reason'], 'pair_comparison.csv':['kind','Winding_a','Q_a','Winding_b','Q_b','fraction'], 'feature_extrema.csv':['Winding','Numberline_Q','fraction','observable','kind','conditional_order_resolved']}
def write_csv(out,name,rows):
    pd.DataFrame(rows,columns=None if rows else EMPTY_COLUMNS.get(name,[])).to_csv(out/name,index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--log-root',type=Path,action='append',default=[]);p.add_argument('--pattern',default='esecuzione_*.log*');p.add_argument('--targets-only',action='store_true',help='External logs only: accept target run and exterior controls. Still parses to identify winding.');p.add_argument('--priority-only',action='store_true');p.add_argument('--growth',type=float,default=1.2);p.add_argument('--growth-period',type=int,default=50);p.add_argument('--dt-cap',type=float);p.add_argument('--dt-floor',type=float);p.add_argument('--max-gap',type=int,default=5000);args=p.parse_args()
    if args.growth<1 or args.growth_period<1 or args.max_gap<1: p.error('invalid adaptive rule')
    if args.dt_cap is not None and args.dt_cap<=0 or args.dt_floor is not None and args.dt_floor<=0:p.error('invalid dt cap/floor')
    out=args.out_dir;out.mkdir(parents=True,exist_ok=True)
    n43=authenticate(IN/'reference_v43a',expected='08da6d7b9bcf2eae1a9ecb7acb3d4f5ea3e9d35d5e3f9f0fad3631f1a1d38241');n42=authenticate(IN/'reference_v42',{'population_clock.csv.gz'},'e2d0ad7d1e8073cdad555f4454487e43aa18112d2e265b5cbc606aca42bd5616')
    pop=pd.read_csv(IN/'reference_v42/population_clock.csv.gz'); assert len(pop)==144000 and not pop.duplicated(['Winding','Numberline_Q']).any()
    index=pop.set_index(['Winding','Numberline_Q']);targets=feature_targets(pop);target_set={(r['Winding'],r['Numberline_Q']) for r in targets if not args.priority_only or r['priority']};write_csv(out,'population_feature_targets.csv',targets)
    cfp=gaussian_fingerprint(); opt=(args.growth_period,args.growth,args.dt_cap,args.dt_floor,args.max_gap)
    ref={key:read_reference(key,IN/'reference_v43a') for key in REF_KEYS}; embedded=sorted((IN/'historical_logs').glob('*.log'))
    calibration=[];blocks=[];factors={};case_data=[];known={}
    for path in embedded:
        q,rows,status,term=parse(path);w=infer_w(q,rows[0]['E'],cfp);key=(w,q);known[key]=path
        if key not in ref:continue
        df,meta=ref[key];assert compare_samples(rows,df,meta,50,1.2,.005),f'printed mismatch {key}'
        c=clock(rows,*opt);truth=df['T'].to_numpy()[c['k']];exact=np.diff(truth);assert np.all(exact>=c['block_lo']-1e-10) and np.all(exact<=c['block_hi']+1e-10),f'clock envelope failed {key}'
        factors[key]=float(truth[-1]/c['trap'].sum())
        for i in range(len(exact)):
            blocks.append(dict(Winding=w,Numberline_Q=q,step_start=int(c['k'][i]),step_end=int(c['k'][i+1]),T_exact=exact[i],T_trapezoid=c['trap'][i],T_geometric=c['geometric'][i],T_envelope_geometric=c['envelope_geometric'][i],T_lower=c['block_lo'][i],T_upper=c['block_hi'][i]))
        for method in ('trap','geometric','envelope_geometric'):
            est=c[method];err=(est/exact-1);calibration.append(dict(Winding=w,Numberline_Q=q,method=method,training_key='',T_exact=truth[-1],T_est=est.sum(),relative_error=est.sum()/truth[-1]-1,block_median_abs_relative_error=np.median(abs(err)),block_p95_abs_relative_error=np.quantile(abs(err),.95),T_lower=c['block_lo'].sum(),T_upper=c['block_hi'].sum(),blocks=len(exact),contained_blocks=int(((exact>=c['block_lo']-1e-10)&(exact<=c['block_hi']+1e-10)).sum())))
        case_data.append((key,c,truth,exact))
    for key,c,truth,exact in case_data:
        other=next(k for k in factors if k!=key); est=c['trap']*factors[other];err=est/exact-1
        calibration.append(dict(Winding=key[0],Numberline_Q=key[1],method='leave_one_case_out_scaled_trap',training_key=f'{other[0]}:{other[1]}',T_exact=truth[-1],T_est=est.sum(),relative_error=est.sum()/truth[-1]-1,block_median_abs_relative_error=np.median(abs(err)),block_p95_abs_relative_error=np.quantile(abs(err),.95),T_lower=c['block_lo'].sum(),T_upper=c['block_hi'].sum(),blocks=len(exact),contained_blocks=len(exact)))
    factor=float(np.mean(list(factors.values())));write_csv(out,'clock_calibration.csv',calibration);write_csv(out,'calibration_blocks.csv',blocks)
    cases=[];energies=[];forces=[];rejected=[];duplicates=[];seen=set();external=(path for root in args.log_root for path in (root.rglob(args.pattern) if root.is_dir() else [root]) if path.is_file());
    import itertools
    for path in itertools.chain(embedded,external):
        try:
            h=sha(path)
            if h in seen:duplicates.append(dict(path=str(path),sha256=h,reason='identical_bytes'));continue
            q,rows,status,term=parse(path);w=infer_w(q,rows[0]['E'],cfp);key=(w,q)
            if path not in embedded and (args.targets_only or args.priority_only) and key not in target_set:continue
            seen.add(h); a=index.loc[key] if key in index.index else None;match=archive_match(a,rows,status,term);c=clock(rows,*opt)
            ref_df=None; heldout=key in ref and compare_samples(rows,ref[key][0],ref[key][1],50,1.2,.005)
            if heldout:ref_df=ref[key][0]; scale=factors[next(x for x in factors if x!=key)];est_method='holdout_scaled_trap'
            else:scale=factor;est_method='two_reference_scaled_trap_exploratory'
            # Clipping makes estimate compatible with local envelopes; calibration table reports raw methods.
            est=np.clip(c['trap']*scale,c['block_lo'],c['block_hi'])
            case=dict(Winding=w,Numberline_Q=q,log_id=h,log_status=status,archive_match=match,estimate_method=est_method)
            mono=summarize_crossings(case,rows,c,est,energies,forces,ref_df)
            cases.append(dict(**case,path=str(path),sample_count=len(rows),last_observed_step=rows[-1]['k'],archive_step=int(a.Step) if a is not None else None,archive_type=a.Type if a is not None else None,initial_energy=float(rows[0]['E']),last_energy=float(rows[-1]['E']),last_force_pre=float(rows[-1]['F']),last_dt_proposed=float(rows[-1]['dt']),T_observed_trap=float(c['trap'].sum()),T_observed_est=float(est.sum()),T_observed_lo=float(c['block_lo'].sum()),T_observed_hi=float(c['block_hi'].sum()),T_observed_exact=float(ref_df['T'].iloc[-1]) if ref_df is not None else None,exact_printed_replay_match=bool(heldout),sampled_energy_monotone=bool(mono),source_max_steps_exceeded=rows[-1]['k']>1000000,max_sample_gap=int(np.max(np.diff(c['k']))),clock_scope='termination' if status=='Converged' else 'last_observed_sample_only'))
            if len(cases)%1000==0:print('parsed',len(cases),flush=True)
        except (ValueError,UnicodeError,OSError,IndexError,KeyError) as e:rejected.append(dict(path=str(path),reason=str(e)))
    if not cases:raise RuntimeError('no usable cases')
    assert all(r.get('exact_inside_bounds',True) for r in energies), 'exact energy crossing outside conditional bounds'
    # Refuse to silently pick between distinct logs with the same population key.
    groups=defaultdict(list)
    for r in cases:groups[(r['Winding'],r['Numberline_Q'])].append(r)
    unique={k:r[0] for k,r in groups.items() if len(r)==1 and r[0]['archive_match']=='MATCH_PRINTED'}
    for key,rs in groups.items():
        if len(rs)>1:
            for r in rs:duplicates.append(dict(path=r['path'],sha256=r['log_id'],reason='distinct_logs_same_key_excluded_from_comparisons'))
    eindex={(r['Winding'],r['Numberline_Q'],r['fraction']):r for r in energies if (r['Winding'],r['Numberline_Q']) in unique}
    pairs=[];adj=[]
    def cmp(a,b,kind):
        for p in FRACTIONS:
            x=eindex.get((*a,p));y=eindex.get((*b,p))
            if not x or not y:continue
            z=dict(kind=kind,Winding_a=a[0],Q_a=a[1],Winding_b=b[0],Q_b=b[1],fraction=p,step_a=unique[a]['last_observed_step'],step_b=unique[b]['last_observed_step'],T_access_a=x['T_access_est'],T_access_b=y['T_access_est'],T_total_a=unique[a]['T_observed_est'],T_total_b=unique[b]['T_observed_est'],chi_a=x['chi_est'],chi_b=y['chi_est'])
            z['access_order_bound']='a_first' if x['T_access_hi']<y['T_access_lo'] else 'b_first' if y['T_access_hi']<x['T_access_lo'] else 'unresolved';z['total_order_bound']='a_first' if unique[a]['T_observed_hi']<unique[b]['T_observed_lo'] else 'b_first' if unique[b]['T_observed_hi']<unique[a]['T_observed_lo'] else 'unresolved';z['more_steps_faster_access_est']=bool((z['step_a']-z['step_b'])*(z['T_access_a']-z['T_access_b'])<0)
            if 'T_access_exact' in x and 'T_access_exact' in y:z.update(T_access_exact_a=x['T_access_exact'],T_access_exact_b=y['T_access_exact'],more_steps_faster_access_exact=bool((z['step_a']-z['step_b'])*(x['T_access_exact']-y['T_access_exact'])<0))
            pairs.append(z)
    if all(k in unique for k in REF_KEYS):cmp(*REF_KEYS,'historical_W4_pair')
    for a in sorted(unique):
        b=(a[0],a[1]+1)
        if b in unique:cmp(a,b,'adjacent_Q_same_winding')
        # mirror pair within the archive's same contiguous Converged interval
        r=index.loc[a];b=(a[0],int(r.Q_low+r.Q_high-a[1])) if pd.notna(r.Q_low) and pd.notna(r.Q_high) else a
        if a<b and b in unique:cmp(a,b,'equal_distance_mirror')
        for p in FRACTIONS:
            r=eindex.get((*a,p));s=eindex.get((a[0],a[1]+1,p))
            if r and s:adj.append(dict(Winding=a[0],Q_left=a[1],Q_right=a[1]+1,fraction=p,delta_access=s['T_access_est']-r['T_access_est'],delta_settling=s['T_settling_est']-r['T_settling_est'],delta_chi=s['chi_est']-r['chi_est']))
    profiles=[];extrema=[]
    for r in targets:
        key=(r['Winding'],r['Numberline_Q']); case=unique.get(key)
        for fraction in FRACTIONS:
            e=eindex.get((*key,fraction));z=dict(**r,fraction=fraction,log_count=len(groups.get(key,[])),coverage='MATCHED_CONVERGED' if e else 'OBSERVED_NO_MATCHED_ACCESS' if key in groups else 'MISSING_LOG')
            if e:
                z.update({k:v for k,v in e.items() if k.startswith(('T_access_','T_settling_','chi_'))})
            profiles.append(z)
            if not e:continue
            L=eindex.get((key[0],key[1]-1,fraction));R=eindex.get((key[0],key[1]+1,fraction))
            if not (L and R):continue
            for obs in ('T_access','T_settling','chi'):
                x=e[obs+'_est']; l=L[obs+'_est']; rr=R[obs+'_est'];kind='maximum' if x>max(l,rr) else 'minimum' if x<min(l,rr) else None
                if kind:
                    resolved=e[obs+'_lo']>max(L[obs+'_hi'],R[obs+'_hi']) if kind=='maximum' else e[obs+'_hi']<min(L[obs+'_lo'],R[obs+'_lo'])
                    extrema.append(dict(Winding=key[0],Numberline_Q=key[1],fraction=fraction,observable=obs,kind=kind,conditional_order_resolved=bool(resolved)))
    write_csv(out,'feature_profiles.csv',profiles);write_csv(out,'feature_extrema.csv',extrema)
    for name,data in [('historical_cases.csv',cases),('energy_crossings.csv',energies),('force_crossings.csv',forces),('pair_comparison.csv',pairs),('adjacent_profiles.csv',adj),('rejected_logs.csv',rejected),('duplicate_logs.csv',duplicates)]:write_csv(out,name,data)
    summary=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',scope='historical_logs_only_no_solver',parent_v43a_verified_files=n43,parent_v42_verified_subset=n42,population_rows=len(pop),logs_parsed=len(cases),archive_matched=sum(r['archive_match']=='MATCH_PRINTED' for r in cases),exact_reference_cases=sum(r['exact_printed_replay_match'] for r in cases),rejected_logs=len(rejected),duplicate_entries=len(duplicates),unique_matched_keys=len(unique),calibration_scale=factor,calibration_scales={f'{w}:{q}':f for (w,q),f in factors.items()},calibration_blocks=len(blocks),target_rows=len(targets),priority_targets=sum(r['priority'] for r in targets),target_logs_present=sum(k in groups for k in {(r['Winding'],r['Numberline_Q']) for r in targets}),energy_rows=len(energies),feature_profile_rows=len(profiles),feature_extrema_rows=len(extrema),force_rows=len(forces),pair_rows=len(pairs),growth_rule=dict(period=args.growth_period,growth=args.growth,cap=args.dt_cap,floor=args.dt_floor,max_gap=args.max_gap),limitations=['Clock bounds conditional on growth only at specified accepted-step multiples, no unmodeled increase and printed rounding. Not statistical confidence intervals. Historical protocol may differ; exceeding source max_steps is flagged.','Calibration uses only two W4 references; transfer to W1/W2 not validated. Calibrated point estimates are exploratory.','Energy fraction is relative to each matched terminal energy, not equal absolute energy or state distance.','Force observations are pre-update; sparse first and persistent crossings cannot certify true crossings or uninterrupted residence. Nonconverged clocks end at last observed sample.','No physical time, gate dynamics or causal mechanism established.'])
    (out/'csv_dictionary.json').write_bytes((ROOT/'csv_dictionary.json').read_bytes())
    (out/'run_report.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'scientific_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    report=['# v44 historical clock reconstruction','',f"Authenticated {n43} v43a outputs and {n42} required v42 population file; parsed {len(cases)} logs; matched {summary['archive_matched']}; exact reference cases {summary['exact_reference_cases']}.",f"Conditional clock envelope checked over {len(blocks)} reference intervals. Mean calibration scale {factor:.9g}; use leave-one-case-out rows for transfer error, not training residual.",'',f"Target logs available: {summary['target_logs_present']} / {len(targets)}. Unavailable target logs are not imputed. No integrations executed.",'','## Limitations']+['- '+v for v in summary['limitations']]
    (out/'SCIENTIFIC_REPORT.md').write_text('\n'.join(report)+'\n');
    (out/'output_sha256.txt').write_text(''.join(f'{sha(f)}  {f.name}\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt'))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
