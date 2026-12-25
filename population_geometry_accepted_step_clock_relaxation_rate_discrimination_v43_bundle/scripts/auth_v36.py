"""Reconstruct authenticated v35 geometry and exact constraints."""
import io,json
import numpy as np
import pandas as pd
from fractions import Fraction as F
from parent_reference import authenticated,sha
from energy_reference_v27 import source
from inspect_population_geometry_v29 import operators,echelon
from inspect_population_geometry_v30 import root_constraints,stencil
from inspect_population_geometry_v33 import geometry
from inspect_population_geometry_v34 import stencil_index

def load(a):
    keep={28:['separable_q_factors.csv','run_report.json'],29:['run_report.json'],30:['run_report.json'],31:['run_report.json'],32:['operators.npz','run_report.json'],33:['run_report.json','exact_witnesses.csv'],34:['run_report.json'],35:['run_report.json','log_gradient_attribution.csv']};anchors={28:'separable_q_factors.csv',29:'energy_flag_transport.csv',30:'operators.npz',31:'witness_holonomy_summary.csv',32:'witness_flux_summary.csv',33:'nominal_points.csv',34:'ridge_summary.csv',35:'density_cells.csv'}
    parentdata={};r={};man={};counts={}
    for i in keep:parentdata[i],hh,man[i]=authenticated(getattr(a,'parent_v'+str(i)),anchors[i],keep[i]);r[i]=json.loads(parentdata[i]['run_report.json']);counts[i]=len(hh)
    assert r[29]['parent_manifest']==man[28]
    for i in (30,31):
        for j in range(28,i):assert r[i]['parent_v'+str(j)+'_manifest']==man[j]
    for i in (32,33,34,35):assert all(r[i]['parent_manifests'][str(j)]==man[j] for j in range(28,i))
    raw=source(a.parent_v1,'points_all.csv.gz');assert all(t['source_points_sha256']==sha(raw) for t in r.values());df=pd.read_csv(io.BytesIO(raw),compression='gzip',usecols=['Winding','Numberline_Q','E','Type','geom_component','geom_branch','geom_status'],dtype={'E':str});df=df[df.Type.eq('Converged')&df.geom_component.eq(4)&df.geom_branch.eq(0)&df.geom_status.eq('eligible')];E={(int(t.Winding),int(t.Numberline_Q)):F(t.E) for t in df.itertuples()};assert len(E)==len(df)==15117
    factors=pd.read_csv(io.BytesIO(parentdata[28]['separable_q_factors.csv']),dtype={'q_factor':str});cases,U,rows,profiles=operators(factors);L,roots=root_constraints(cases,profiles,E,U);US=set(U);op=np.load(io.BytesIO(parentdata[32]['operators.npz']),allow_pickle=False);assert np.array_equal(op['coordinates'],U)
    geos={h:geometry(E,h,U) for h in (1,2)};g1=geos[1];assert np.array_equal(op['cells'],g1['cells']) and np.array_equal(op['boundary'],g1['bd']);G=[{j:t for j,t in rr.items() if j in US} for i in np.unique(g1['bd'][:,1:]) for rr in stencil(*g1['nodes'][i])];C=L+[rr for rr in G if rr];assert len(echelon(C))==156
    for g in geos.values():
        em=np.zeros((len(g['nodes']),len(U)));ix={k:i for i,k in enumerate(U)}
        for i,k in enumerate(g['nodes']):
            if k in ix:em[i,ix[k]]=1
        g['energy_direction']=em
    scales=r[29]['energy_graph_scales'];st={(h,d):stencil_index(g,d) for h,g in geos.items() for d in (1,2)}
    return locals()
