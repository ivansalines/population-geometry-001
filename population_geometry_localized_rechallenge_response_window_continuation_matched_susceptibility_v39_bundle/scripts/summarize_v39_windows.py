#!/usr/bin/env python3
"""Derive first-loss attribution and amplitude counts from archived v39 sequences."""
import argparse, csv, json
from collections import Counter
from pathlib import Path

LABELS={-1:'invalid_support',0:'ridge',1:'nonnegative_concavity',2:'weak_concavity',3:'small_eigengap',4:'incoherent_eigenline',5:'ambiguous_zero',6:'no_crossing',7:'multiple_crossings',8:'degenerate_tangent'}

def augment(out):
    out=Path(out); f=out/'scientific_summary.json'; summary=json.loads(f.read_text()); amps=summary['amplitudes']; c=Counter(); bracket=Counter(); first=Counter(); first_bracket=Counter(); counts=[0]*len(amps); brackets=[0]*len(amps); n=0
    path=out/'response_sequences.csv'
    if path.exists():
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                if row['role']!='recent':continue
                n+=1; s=list(map(int,row['status_sequence'].split(';'))); b=row['bracket_sequence']; assert len(s)==len(b)==len(amps)
                losses=[i for i in range(1,len(s)) if s[i-1]==0 and s[i]!=0]
                for i in range(len(s)):
                    counts[i]+=s[i]==0; brackets[i]+=s[i]>=0 and b[i]=='1'
                for i in losses:
                    c[LABELS[s[i]]]+=1; bracket[LABELS[s[i]]]+=s[i]>=0 and b[i]=='1'
                if losses:
                    i=losses[0]; first[LABELS[s[i]]]+=1; first_bracket[LABELS[s[i]]]+=s[i]>=0 and b[i]=='1'
    summary['window_attribution']={'recent_scans':n,'first_loss_by_status':dict(first),'first_loss_with_sign_bracket_by_status':dict(first_bracket),'all_loss_by_status':dict(c),'all_loss_with_sign_bracket_by_status':dict(bracket),'amplitude_counts':[{'amplitude':a,'ridge_count':x,'sign_bracket_count':y} for a,x,y in zip(amps,counts,brackets)],'interpretation':'Status is procedural first failing criterion; sign brackets with incoherent eigenline are not reliable geometric zero evidence. Counts are repeated scans.'}
    f.write_text(json.dumps(summary,indent=2)+'\n')
    p=out/'SCIENTIFIC_REPORT.md'; text=p.read_text(); marker='\n## Derived window attribution\n'; text=text.split(marker)[0].rstrip(); lines=['', '## Derived window attribution','Derived by scripts/summarize_v39_windows.py from response_sequences.csv. Recent scans only.','| First loss status | Count | Sign bracket still detected |','|---|---:|---:|']+[f'| {k} | {v} | {first_bracket[k]} |' for k,v in sorted(first.items())]+['','A sign bracket under incoherent eigenline is not reliable geometric zero evidence. Status codes identify the first failing procedural gate.','', '| Amplitude | Ridge count | Sign bracket count |','|---:|---:|---:|']+[f'| {a:.8g} | {x} | {y} |' for a,x,y in zip(amps,counts,brackets)];p.write_text(text+'\n'+'\n'.join(lines)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args();augment(a.out)
