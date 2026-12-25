#!/usr/bin/env python3
"""Contrast contraction, conditional signed margins and exact archived-energy replay."""
import argparse, gzip, io, json, math, sys, zipfile
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from parent_reference import authenticated, csv, sha
W=(-5,9,-5,1); KEYS=['W_lo','W_hi','q_stride','method']; VAR=['raw','normalized_h1','normalized_h2','normalized_h4','normalized_h8']
def source(path,name):
    p=Path(path)
    if p.is_dir():return (p/name).read_bytes()
    with zipfile.ZipFile(p) as z:
        hits=[n for n in z.namelist() if n==name or n.endswith('/'+name)]
        if len(hits)!=1:raise ValueError('Missing/ambiguous '+name)
        return z.read(hits[0])
def sign(x):return int(x>0)-int(x<0)
def total(x):return sum(x,F(0))
def jcoeff(n,q,h,method):
    c=defaultdict(F)
    for k,m in [(h,F(1))] if method=='three_point' else [(h,F(4,3)),(2*h,F(-1,3))]:
        for w,a in [(n,-1),(n+1,1)]:
            for d,b in [(-k,1),(0,-2),(k,1)]:c[w,q+d]+=m*a*b/F(k*k)
    return {k:v for k,v in c.items() if v}
def pcoeff(lo,hi,i,q,h,method):
    c=defaultdict(F)
    for n in (lo+3-i,lo+4+i):
        for k,v in jcoeff(n,q,h,method).items():c[k]+=v
    return {k:v for k,v in c.items() if v}
def slope_coeff(lo,hi,q,h,method):
    c=defaultdict(F)
    for i,w in enumerate(W):
        for x,m in [(q,-1),(q+1,1)]:
            for k,v in pcoeff(lo,hi,i,x,h,method).items():c[k]+=w*m*v
    return {k:v for k,v in c.items() if v}
def joint_margin(terms):
    pos=sum(t for t in terms if t>0); neg=-sum(t for t in terms if t<0)
    if pos+neg==0:return 0.,0.
    fixed=abs(pos-neg)/(pos+neg)
    # Stable expression for |sqrt(pos)-sqrt(neg)|/(sqrt(pos)+sqrt(neg)).
    joint=abs(pos-neg)/(pos+neg+2*math.sqrt(pos*neg))
    return fixed,joint

def exact_case(lo,hi,h,method,qcell,energy,variant):
    @lru_cache(None)
    def p(i,q):return total(v*energy[k] for k,v in pcoeff(lo,hi,i,q,h,method).items())
    y=[p(i,qcell) for i in range(4)]; s=[p(i,qcell+1)-y[i] for i in range(4)]
    a=F(qcell)-total(y)/total(s); x=[F(qcell)-y[i]/s[i] for i in range(4)]
    if not all(qcell<r<qcell+1 for r in [a]+x):raise ValueError('Exact original root left inherited affine cell')
    def interp(i,q):
        j=math.floor(q); return p(i,j)+(q-j)*(p(i,j+1)-p(i,j))
    scale=[F(1)]*4 if variant=='raw' else [(interp(i,a+int(variant.split('h')[-1]))-interp(i,a-int(variant.split('h')[-1])))/(2*int(variant.split('h')[-1])) for i in range(4)]
    sb=total(s)/4; S=[z/(total(scale)/4) for z in scale]; u=[s[i]/sb/S[i] for i in range(4)]; z=[5*(u[1]-u[0]),-4*(u[2]-u[1]),u[3]-u[2]]; beta=F(9,132)*S[1]*total(z)
    K=[[F(W[i]*W[j],132)*S[i]/S[j] for j in range(4)] for i in range(4)]
    ka=[total(K[i][j]*s[j] for j in range(4)) for i in range(4)]; ya=[s[i]*(a-x[i]) for i in range(4)]; ky=[total(K[i][j]*ya[j] for j in range(4)) for i in range(4)]; frozen=[x[i]+ky[i]/s[i] for i in range(4)]; ps=[s[i]-ka[i] for i in range(4)]; actual=[a-(ya[i]-ky[i])/ps[i] for i in range(4)]
    if not all(qcell<r<qcell+1 for r in frozen+actual):raise ValueError('Exact projected/frozen root left inherited affine cell')
    mode=[K[i][1]/K[1][1]*(frozen[i]-a)*sb/ps[i] for i in range(4)]; err=[actual[i]-frozen[i] for i in range(4)]
    assert all(err[i]==beta*mode[i] for i in range(4))
    return dict(beta=beta,root=a,pair=x,projected=actual,error=err,mode=mode,contrast=z,s=s,S=S)
def selftest():
    assert sum(W)==0
    assert joint_margin([4.,-1.])==(0.6,1/3)
    c=jcoeff(1,10,3,'five_point'); assert total(c.values())==0
    E={k:F(k[0]*k[1]**3) for k in c}; assert total(c[k]*E[k] for k in c)==60
    print('SELF TEST PASS: exact stencil, signed margins, constant cancellation',flush=True)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent-v1',default='population_geometry_v1'); p.add_argument('--parent-v26',default='population_geometry_v26'); p.add_argument('--out-dir',default='population_geometry_v27'); p.add_argument('--self-test',action='store_true'); a=p.parse_args(); selftest()
    if a.self_test:return
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    keep=['slope_compensation.csv','windows.csv','pair_root_inventory.csv','rebuilt_unit_fields.csv.gz','run_report.json','kappa_postselection.csv','kappa_new_postselection.csv']; b,hashes,manifest=authenticated(a.parent_v26,'slope_compensation.csv',keep)
    P=csv(b['slope_compensation.csv']); WIN=csv(b['windows.csv']).set_index(KEYS); INV=csv(b['pair_root_inventory.csv']); G=csv(b['rebuilt_unit_fields.csv.gz'],True).set_index(['W_lo','Q','q_stride','method']); report=json.loads(b['run_report.json']); meta=report['source']; raw=source(a.parent_v1,'points_all.csv.gz'); assert sha(raw)==meta['v1_points_sha256']
    # Preserve exact printed decimals as well as the historical pandas binary64 parse.
    cols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status']; D=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=cols,dtype={'E':str}); H=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['E']); assert len(D)==meta['parent_rows']==len(H)
    good=D.Type.eq('Converged')&D.geom_component.eq(meta['component'])&D.geom_branch.eq(meta['branch'])&D.geom_status.eq('eligible'); assert int(good.sum())==meta['component_rows']; D=D[good]; H=H[good]; txt={(int(r.Winding),int(r.Numberline_Q)):r.E for r in D.itertuples()}; assert len(txt)==len(D); binary={k:F.from_float(float(v)) for k,v in zip(txt,H.E)}; dec={k:F(Decimal(v)) for k,v in txt.items()}
    # Exact replay is deliberately restricted to the v26 affine-compatible center, and must verify the inherited cell.
    R=[]; SR=[]; CO=[]; failures=[]
    for key,g in P[P.affine_screen.eq(True)].groupby(KEYS):
        lo,hi,h,method=key; lo,hi,h=map(int,(lo,hi,h)); win=WIN.loc[key]; qcell=math.floor(win.Q_root); inv=INV[(INV.W_lo==lo)&(INV.W_hi==hi)&(INV.q_stride==h)&(INV.method==method)].sort_values('i'); oldpair=inv.unique_Q.to_numpy(); assert len(oldpair)==4
        # All local stencil nodes required by root and normalization have authenticated support.
        for q in range(qcell-8,qcell+10):
            for n in range(lo,hi):assert (n,q,h,method) in G.index
        c=slope_coeff(lo,hi,qcell,h,method); numerator=total(v*dec[k] for k,v in c.items()); denom=total(abs(v) for v in c.values()); rel=total(abs(v*dec[k]) for k,v in c.items()); rounding=total(abs(v)*F(Decimal(1).scaleb(Decimal(txt[k]).as_tuple().exponent))/2 for k,v in c.items()); ulp=total(abs(v)*F.from_float(math.ulp(float(binary[k])))/2 for k,v in c.items()); radius=abs(numerator)/denom
        # Exact worst-direction perturbation of the fixed-cell linear functional.
        zero=total(v*(dec[k]-sign(numerator)*sign(v)*radius) for k,v in c.items()); assert zero==0
        # Construct two exact local sign-reversal witnesses at 101% of the margin.
        witness={}
        for label,weights,budget in [('uniform',{k:F(1) for k in c},denom),('printed',{k:F(Decimal(1).scaleb(Decimal(txt[k]).as_tuple().exponent))/2 for k in c},rounding)]:
            multiplier=F(101,100)*abs(numerator)/budget
            pert=dec.copy()
            for k,v in c.items():pert[k]-=sign(numerator)*sign(v)*weights[k]*multiplier
            witness[label+'_perturbation_multiplier']=float(multiplier)
            try:
                case=exact_case(lo,hi,h,method,qcell,pert,'raw'); nominal=exact_case(lo,hi,h,method,qcell,dec,'raw'); witness[label+'_local_cell_preserved']=True; witness[label+'_beta_flip']=sign(case['beta'])==-sign(nominal['beta']); witness[label+'_beta_after']=float(case['beta']); witness[label+'_pair_root_shift_max']=max(abs(float(x-y)) for x,y in zip(case['pair'],nominal['pair']))
            except (ValueError,ZeroDivisionError):witness[label+'_local_cell_preserved']=False; witness[label+'_beta_flip']=False
        SR.append(dict(zip(KEYS,key),**witness,cell=qcell,energy_terms=len(c),numerator=float(numerator),absolute_energy_linf_margin=float(radius),relative_energy_linf_margin=float(abs(numerator)/rel),printed_half_unit_bound=float(rounding),binary_half_ulp_bound=float(ulp),printed_bound_to_margin=float(rounding/abs(numerator)),ulp_bound_to_margin=float(ulp/abs(numerator)),printed_sign_robust=abs(numerator)>rounding,ulp_sign_robust=abs(numerator)>ulp))
        for k,v in sorted(c.items()):CO.append(dict(zip(KEYS,key),W=k[0],Q=k[1],coefficient=str(v),energy_decimal=txt[k],zero_direction= -sign(numerator)*sign(v)))
        for row in g.itertuples():
            try:d=exact_case(lo,hi,h,method,qcell,dec,row.variant); f=exact_case(lo,hi,h,method,qcell,binary,row.variant)
            except (ValueError,ZeroDivisionError) as e:failures.append(dict(zip(KEYS,key),variant=row.variant,reason=str(e)));continue
            # Compare exact source replay against inherited arithmetic, not against new physical data.
            bd,bf=float(d['beta']),float(f['beta']); prev=row.beta_normalized
            er=np.array([float(x) for x in d['error']]); m=np.array([float(x) for x in d['mode']]); terms=[float(W[i]*d['s'][i]/d['S'][i]) for i in range(4)]; fixed,joint=joint_margin(terms)
            if row.variant=='raw':assert total(W[i]*d['s'][i] for i in range(4))==numerator
            R.append(dict(zip(KEYS,key),center=row.center,variant=row.variant,cell=qcell,beta_parent=prev,beta_decimal=bd,beta_binary_exact=bf,parse_shift=bf-bd,arithmetic_shift=prev-bf,total_shift=prev-bd,sign_agreement=sign(prev)==sign(bd)==sign(bf),collective_root_delta=float(d['root'])-win.Q_root,pair_root_delta=max(abs(float(x)-y) for x,y in zip(d['pair'],oldpair)),projected_root_delta=max(abs(float(x)-getattr(row,f'projected{i+1}')) for i,x in enumerate(d['projected'])),exact_error_Q=float(np.linalg.norm(er)),exact_mode_Q=float(np.linalg.norm(m)),relative_slope_margin_fixed_scale=fixed,relative_slope_and_scale_margin=joint,**{f'contrast_{z}_decimal':float(d['contrast'][i]) for i,z in enumerate('ABC')}))
    R=pd.DataFrame(R); SR=pd.DataFrame(SR); assert len(R)+len(failures)==int(P.affine_screen.sum())
    # All 640 parent cases: exact algebraic three-factor comparison, with no affine claim outside the screened subset.
    T=P[P.status.eq('OK')].copy(); Z=T[['contrast_A','contrast_B','contrast_C']].to_numpy(); T['L']=abs(Z).sum(1); T['sum_contrast']=Z.sum(1); T['uncompensated']=abs(T.sum_contrast)/T.L; T['projection_prefactor']=T.beta_normalized/T.sum_contrast; T['affine_error_Q']=abs(T.beta_normalized)*T.mode_norm_Q; T['factor_replay_error']=abs(T.affine_error_Q-abs(T.projection_prefactor)*T.L*T.uncompensated*T.mode_norm_Q)
    # Margins in dimensionless contrast space; independent equal absolute additive perturbations.
    T['contrast_linf_margin']=abs(T.sum_contrast)/3; T['contrast_relative_margin']=T.uncompensated
    M=[]
    for key,g in T.groupby(['center','method','variant']):
        g=g.set_index('q_stride');
        for h0,h1 in [(4,7),(3,4),(4,5),(6,7),(7,8)]:
            x,y=g.loc[h0],g.loc[h1]; rec=dict(center=key[0],method=key[1],variant=key[2],h_a=h0,h_b=h1,both_affine=bool(x.affine_screen and y.affine_screen),sign_flip=sign(x.beta_normalized)!=sign(y.beta_normalized))
            for c in ['L','uncompensated','projection_prefactor','mode_norm_Q','affine_error_Q','error_Q']:rec[c+'_ratio']=abs(y[c]/x[c])
            rec['factor_product']=rec['L_ratio']*rec['uncompensated_ratio']*rec['projection_prefactor_ratio']*rec['mode_norm_Q_ratio']; rec['ratio_identity_error']=abs(rec['factor_product']-rec['affine_error_Q_ratio']); M.append(rec)
    M=pd.DataFrame(M); S=R.groupby('q_stride').agg(rows=('beta_decimal','size'),sign_agrees=('sign_agreement','sum'),beta_decimal_min=('beta_decimal','min'),beta_decimal_max=('beta_decimal','max'),max_parse_shift=('parse_shift',lambda x:abs(x).max()),max_arithmetic_shift=('arithmetic_shift',lambda x:abs(x).max()),min_fixed_slope_margin=('relative_slope_margin_fixed_scale','min'),min_joint_margin=('relative_slope_and_scale_margin','min')).reset_index()
    for name,df in [('factor_budget',T),('matched_factor_ratios',M),('exact_energy_replay',R),('precision_summary',S),('raw_energy_sign_margin',SR),('raw_energy_coefficients',pd.DataFrame(CO)),('precision_failures',pd.DataFrame(failures,columns=KEYS+['variant','reason']))]:df.to_csv(out/(name+'.csv'),index=False)
    for name in ['kappa_postselection.csv','kappa_new_postselection.csv']:(out/name).write_bytes(b[name])
    result=dict(classification='NUMERICAL_DIAGNOSTIC_ONLY',parent_manifest=manifest,parent_hashes_verified=len(hashes),source_points_sha256=sha(raw),factor_rows=len(T),factor_comparisons=len(M),exact_cases=len(R),exact_failures=len(failures),exact_sign_agreements=int(R.sign_agreement.sum()),raw_margins=len(SR),uniform_witness_flips=int(SR.uniform_beta_flip.sum()),printed_witness_flips=int(SR.printed_beta_flip.sum()),max_parse_shift=float(abs(R.parse_shift).max()),max_arithmetic_shift=float(abs(R.arithmetic_shift).max()),max_total_shift=float(abs(R.total_shift).max()),max_pair_root_delta=float(R.pair_root_delta.max()),max_projected_root_delta=float(R.projected_root_delta.max()),max_factor_identity=float(T.factor_replay_error.max()),max_ratio_identity=float(M.ratio_identity_error.max()),python=sys.version,numpy=np.__version__,pandas=pd.__version__,limitations=['Exact rational arithmetic on archived v1 decimal strings and historical pandas binary64 parse, not original solver precision or a solver error bound','Exact replay restricted to retrospectively affine-compatible center 12, inherited local root cell; not a global root/tangency certificate','Four factor ratio includes projector prefactor as well as amplitude, uncompensated fraction and mode; affine surrogate outside compatibility subset is not actual error','Raw energy sign radius is exact only for the fixed-cell linear slope numerator; explicit 101% perturbation witnesses test preservation of local roots/cell, not global roots, support, or solver admissibility','Printed last-place and binary half-ULP budgets are hypothetical perturbation models, not known archival or solver uncertainties','Normalized slope margins use independent relative changes of effective slopes with fixed scale, or independent slope and scale changes; no full energy-space bound for normalized projections','Correlated stencils and distinct diagnostic projectors; no physical time or independent validation; kappa unchanged'])
    (out/'run_report.json').write_text(json.dumps(result,indent=2)+'\n'); (out/'output_sha256.txt').write_text(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in sorted(out.iterdir()) if f.is_file() and f.name!='output_sha256.txt')); print(json.dumps(result,indent=2)); print(S.to_string(index=False)); print(SR[SR.q_stride.isin([4,7])].to_string(index=False))
if __name__=='__main__':main()
