#!/usr/bin/env python3
"""Paired scale contrasts on identical frozen cell-amplitude observations."""
import argparse
from pathlib import Path
import pandas as pd

KEY=['mode','alpha','h','r','witness','sign','t','W','Q','role','amplitude']

def contrasts(source):
    fields=KEY+['halo','parent_status','parent_bracket','order','coverage','mean_direction_proxy','corner_max_angle_deg','previous_angle_deg']
    d=pd.read_csv(source,usecols=fields);base=d[d.halo==0].drop(columns='halo');rows=[]
    for L,g in d[d.halo!=0].groupby('halo'):
        m=base.merge(g.drop(columns=['halo','parent_status','parent_bracket']),on=KEY,validate='one_to_one',suffixes=('_0','_L'));assert len(m)==len(base)
        for (mode,role),p in m.groupby(['mode','role']):
            for cohort,c in [('all',p),('incoherent_bracket',p[(p.parent_status==4)&p.parent_bracket.eq(True)]),('native_ridge',p[p.parent_status==0])]:
                for support,s in [('any',c),('full_both',c[(c.coverage_0==1)&(c.coverage_L==1)])]:
                    q=s[s.order_0.notna()&s.order_L.notna()];delta=q.order_L-q.order_0;ang=q.corner_max_angle_deg_L-q.corner_max_angle_deg_0;prev=q.previous_angle_deg_L-q.previous_angle_deg_0
                    row=dict(mode=mode,role=role,halo=int(L),cohort=cohort,support=support,eligible_pairs=len(q),median_order_delta=delta.median(),order_increases=int((delta>1e-12).sum()),median_corner_max_angle_delta_deg=ang.median(),median_previous_angle_delta_deg=prev.median(),proxy_gains=int((q.mean_direction_proxy_L.eq(True)&q.mean_direction_proxy_0.eq(False)).sum()),proxy_losses=int((q.mean_direction_proxy_L.eq(False)&q.mean_direction_proxy_0.eq(True)).sum()))
                    for gate in (.25,.5,.75,.9):
                        row[f'gate_{gate:g}_gain']=int(((q.order_0<gate)&(q.order_L>=gate)).sum());row[f'gate_{gate:g}_loss']=int(((q.order_0>=gate)&(q.order_L<gate)).sum())
                    rows.append(row)
    return pd.DataFrame(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scale_samples');p.add_argument('--out',required=True);a=p.parse_args();contrasts(a.scale_samples).to_csv(a.out,index=False)
