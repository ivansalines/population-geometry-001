#!/usr/bin/env python3
"""Generate column metadata for all v51 CSV outputs, including compressed cycles."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
common={'Q':'Fixed charge of W4 reference ledger.','mode':'Named extreme diffusion mode or sampled_mode.','lambda_value':'Eigenvalue of negative conservative discrete Laplacian; reciprocal numerical time.','cycle':'One-based rejection cycle index.','phase':'Exclusive update class; rejection_accept takes precedence.','steps':'Count of accepted updates.'}
D={
'mode_summary':'''cycles|All grouped rejection cycles
positive_start_cycles|Cycles with debt before first accepted update above tolerance
closed_cycles|Positive-start cycles with observed first closure including final cycle
complete_positive_cycles|Positive-start cycles bounded by an observed next event
complete_unclosed_cycles|Complete positive-start cycles without closure
closed_then_positive_next|Complete cycles closing and subsequently accruing positive debt before next event
median_closure_steps|Median accepted updates to observed closure
max_closure_steps|Maximum accepted updates to observed closure
median_closure_time|Median accumulated accepted dt to observed closure
median_initial_debt|Median debt immediately before positive-start event
median_first_payment_fraction|Median first-step fraction of all payment through observed closure
immediate_closure_cycles|Observed closures in one update
hypothetical_closed_cycles|Observed closures under first-factor substitution
hypothetical_median_closure_steps|Median closure steps under first-factor substitution among observed hypothetical closures
positive_episodes|Number of contiguous positive-debt episodes
terminal_debt|Debt after final accepted update
max_debt|Maximum reflected debt across whole ledger
max_debt_step|One-based accepted step at first maximum; zero for no debt
 total_new_debt|Sum of positive increments in debt
 total_payment|Sum of decreases in debt
pre_first_event_debt|Debt just before first rejection-associated accepted update
positive_debt_fraction|Fraction of accepted updates ending with debt above tolerance
low_D_count|Count of accepted updates with D below 0.5
low_D_with_prior_debt|Subset of low-D updates with positive pre-update debt''',
'cycle_debt':'''first_accepted_step|First accepted update after grouped rejection; one-based
last_accepted_step|Last accepted update of cycle; inclusive
next_rejection_observed|True if cycle ends before a later rejection
rejected_attempts|Number of rejected attempts before first accepted update
dt_first_rejected|First rejected trial step size
dt_first_accepted|Actual step size after all reductions
cycle_steps|Number of accepted updates in cycle
cycle_time|Sum of accepted dt in cycle
debt_before|Debt before first accepted update
debt_after_first|Debt after first accepted update
debt_before_next|Debt at last cycle update, before next rejection or at termination
peak_debt_after_event|Maximum debt after an accepted update in cycle
peak_debt_step|First accepted step attaining cycle peak
closed_before_next|True if positive starting debt first reaches closure during cycle
closure_steps|Number of accepted updates to observed closure; missing if absent or no initial debt
closure_time|Sum of accepted dt through closure; missing if absent or no initial debt
initial_debt_positive|Debt before event exceeds tolerance
first_payment|Actual debt decrease in first accepted update
later_payment|Sum of decreases in subsequent cycle updates
new_debt|Sum of positive debt increments in cycle
total_payment|Sum of debt decreases in cycle
payment_until_close|Sum of debt decreases through observed first closure
first_payment_fraction_until_close|First payment divided by payment through observed closure
first_log_gain|Actual first accepted factor natural log magnitude
hypothetical_first_log_gain|First rejected dt factor natural log magnitude; only diagnostic counterfactual
hypothetical_closure_steps|First closure latency when first factor replaced and rest held fixed
hypothetical_closed|Whether counterfactual positive-start closure occurs
force_pre_event|Force norm immediately before event-associated accepted update
force_post_event|Force norm after event-associated accepted update
prior_cycle_force_peak|Largest sampled pre-update force since previous event through current event inclusive
prior_cycle_force_peak_step|Accepted update index of first such peak
force_peak_offset_to_event|Peak accepted step minus current event-associated step; negative means earlier
low_D_in_cycle|Number of accepted updates in cycle with D below 0.5''',
'named_debt_episodes':'''first_positive_step|First accepted step ending with debt above tolerance
last_positive_step|Last consecutive positive-debt accepted step
closure_step|First subsequent step at or below tolerance; empty if not observed
positive_steps|Count of consecutive positive-debt updates
peak_step|First accepted step of episode maximum
peak_debt|Episode maximum reflected debt
rejection_events|Count of grouped rejection events from episode start through closure inclusive if observed
right_censored|True if no closure by end of ledger
positive_time|Sum of accepted dt across positive steps excluding closing update''',
'payment_by_phase':'''accrual|Sum of increases in reflected debt
payment|Sum of actual decreases in reflected debt
payment_fraction|Phase payment divided by whole-ledger payment; missing if zero total'''}
keys={'mode_summary':['Q','lambda_value'],'cycle_debt':['Q','lambda_value','cycle'],'named_debt_episodes':['Q','lambda_value','first_positive_step'],'payment_by_phase':['Q','lambda_value','phase']}
res={}
for name,defs in D.items():
    p=ROOT/'preflight'/(name+'.csv'+('.gz' if name=='cycle_debt' else ''));cols=pd.read_csv(p,nrows=0).columns;lookup={**common,**{k.strip():v for k,v in (line.split('|',1) for line in defs.splitlines())}};assert set(cols)<=set(lookup),(name,set(cols)-set(lookup));meta={}
    for c in cols:
        units='dimensionless natural log gain' if any(x in c for x in ('debt','payment','accrual','log_gain')) and not any(x in c for x in ('count','cycles','episodes','steps','step','fraction','positive','offset')) else 'dimensionless or count/index/flag as defined'
        if 'time' in c or c.startswith('dt_'):units='numerical time units'
        if c=='lambda_value':units='inverse numerical time'
        if c.startswith('force_') and 'step' not in c and 'offset' not in c or c=='prior_cycle_force_peak':units='solver relative force norm'
        meta[c]={'description':lookup[c],'units':units}
    res[p.name]={'primary_key':keys[name],'source':'scripts/inspect_population_geometry_v51.py; authenticated v50 spectral sample and v43a W4 accepted ledgers','filters':'Both Q216 and Q1269; selected parent modes; episodes only named extremes; cycle rows exclude initial prefix.','missing_values':'Blank = undefined, not applicable or unobserved (e.g. censored latency); -inf log means exact zero factor.','sign_convention':'Debt, accrual and payment nonnegative; negative log gain = attenuation; negative force peak offset = before event.','columns':meta}
(ROOT/'csv_dictionary.json').write_text(json.dumps(res,indent=2)+'\n')
