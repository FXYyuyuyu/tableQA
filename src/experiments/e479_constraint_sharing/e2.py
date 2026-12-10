import argparse
from collections import Counter,defaultdict

from common479 import DATASETS,HERE,execute,groups,kind,mirror,narrow_scope,signature,write
from constraints479 import checks

RULES=('predicate','membership','either')


def status(check,rule):
    if rule!='either':
        return check[rule]
    values={check['predicate'],check['membership']}
    return 'fail' if 'fail' in values else 'pass' if 'pass' in values else 'unknown'


def census(ds,extended=False):
    if extended:
        from extended479 import extended_checks
    check = extended_checks if extended else checks
    table=list(mirror(ds))
    summary=defaultdict(lambda:defaultdict(Counter))
    events=[]
    for r in table:
        if r['tid']==0:
            p=r
            continue
        assert r['did']==p['did']
        db=r['db']
        prevsig=signature(ds,db,p['selected'])
        sup=sum(signature(ds,db,q)==prevsig for q in p['sqls']) if prevsig is not None else 0
        r['prior_correct']=p['labels']['ts']
        r['prior_sql']=p['selected']
        p=r
        prior=r['prior_sql']
        cue=kind(r['q'])
        scope=narrow_scope(r['q'])
        flags=r['correct']
        selected=r['labels']['ts']
        g=groups(ds,db,r['sqls'])
        sig=signature(ds,db,r['selected'])
        lead=next((c for c in g if signature(ds,db,r['sqls'][c[0]])==sig),None)
        eligible_keys=[f'all:{cue}','all:*']
        if scope:
            eligible_keys.extend((f'scope:{cue}','scope:*'))
            if sup>=5 and execute(ds,db,prior)[0]=='ok':
                eligible_keys.extend((f'prior5:{cue}','prior5:*'))
        unknown={'predicate':'unknown','membership':'unknown','missing_predicate':False}
        evidence=[check(ds,db,prior,q) if execute(ds,db,q)[0] in ('ok','empty') else unknown
                  for q in r['sqls']] if lead is not None else []
        arms={}
        for rule in RULES:
            stats=Counter(turns=1,selected_right=selected,selected_wrong=not selected,
                          covered_miss=any(flags) and not selected,previous_supported=sup>=5,
                          scope=scope,prior_wrong=not r['prior_correct'])
            if lead is not None:
                states=[status(e,rule) for e in evidence]
                stats['decidable_selected_cluster']=any(states[k]!='unknown' for k in lead)
                stats['candidate_violations']=states.count('fail')
                stats['correct_candidate_violations']=sum(f and s=='fail' for f,s in zip(flags,states))
                stats['turn_with_correct_candidate_violation']=any(f and s=='fail' for f,s in zip(flags,states))
                correct_pass=any(flags[k] and states[k]=='pass' for k in range(7) if k not in lead)
                chosen_state=status(check(ds,db,prior,r['selected']),rule)
                lead_has_violation=any(states[k]=='fail' for k in lead)
                stats['selected_sql_failed']=chosen_state=='fail'
                stats['soft_upper']=not selected and any(flags) and lead_has_violation and correct_pass
                stats['soft_correct_exposed']=selected and lead_has_violation
                lead_fail=all(states[k]=='fail' for k in lead)
                winners=[c for c in g if c!=lead and any(states[k]=='pass' for k in c)
                         and all(states[k]!='fail' for k in c)]
                stats['selected_failed']=lead_fail
                stats['false_selected_failed']=lead_fail and selected
                stats['true_opportunities']=lead_fail and not selected and correct_pass
                if lead_fail and winners:
                    alt=winners[0]
                    passing=[k for k in alt if states[k]=='pass']
                    stats['would_switch']=1
                    stats['recovery_upper']=not selected and any(flags[k] for k in passing)
                    stats['recovery_certified']=not selected and all(flags[k] for k in passing)
                    stats['potential_harms']=selected and not all(flags[k] for k in passing)
                    stats['harm_certain']=selected and not any(flags[k] for k in passing)
                    removed=[k for cluster in g if all(states[j]=='fail' for j in cluster) for k in cluster]
                    stats['actual_pool_coverage_lost']=any(flags) and not any(f and k not in removed for k,f in enumerate(flags))
                    arms[rule]=dict(lead=lead,alternative=passing,removed=removed,checks=states,counts=stats)
                if rule=='predicate':
                    stats['syntactically_missing_selected']=any(evidence[k]['missing_predicate'] for k in lead)
                if lead is not None and execute(ds,db,r['selected'])[0]=='empty':
                    stats['selected_empty']=1
            for path in eligible_keys:
                summary[path][rule].update(stats)
        if arms:
            events.append(dict(did=r['did'],tid=r['tid'],db=db,q=r['q'],prior=prior,prior_votes=sup,
                               prior_correct=r['prior_correct'],scope=scope,cue=cue,
                               selected=r['selected'],selected_correct=selected,sqls=r['sqls'],
                               slot_flags=flags,variants=arms))
    result=dict(dataset=ds,turns=len(table),dialogues=len({r['did'] for r in table}),cohorts=summary)
    for r in summary.get('prior5:*',{}).values():
        r['net_upper_pp']=100*(r['recovery_upper']-r['harm_certain'])/len(table)
        r['net_conservative_pp']=100*(r['recovery_certified']-r['potential_harms'])/len(table)
    prefix='e2_extended' if extended else 'e2'
    write(HERE/f'{prefix}_{ds}.json',result)
    write(HERE/f'{prefix}_events_{ds}.json',events)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--extended',action='store_true')
    args=parser.parse_args()
    for ds in DATASETS:
        census(ds,args.extended)
        print(ds,flush=True)
