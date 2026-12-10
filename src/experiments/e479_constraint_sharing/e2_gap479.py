"""Explain why supported reference turns leave the decision unchanged."""
from collections import Counter
from common479 import DATASETS,HERE,execute,groups,mirror,narrow_scope,signature,write
from extended479 import entity_query,extended_checks


def analyze(ds):
    audit=[]
    counts=Counter()
    for r in mirror(ds):
        if not r['tid']:
            prev=r
            continue
        prior=prev['selected']
        db=r['db']
        prior_sig=signature(ds,db,prior)
        support=sum(signature(ds,db,s)==prior_sig for s in prev['sqls']) if prior_sig is not None else 0
        old=prev
        prev=r
        if not narrow_scope(r['q']) or support<5 or execute(ds,db,prior)[0]!='ok':
            continue
        now_sig=signature(ds,db,r['selected'])
        valid=groups(ds,db,r['sqls'])
        lead=next((g for g in valid if signature(ds,db,r['sqls'][g[0]])==now_sig),None)
        if lead is None:
            continue
        states=[extended_checks(ds,db,prior,r['sqls'][k]) for k in lead]
        def violation(s):
            return s['membership']=='fail' or s['predicate']=='fail'
        if r['labels']['ts']:
            if all(map(violation,states)):
                audit.append(dict(did=r['did'],tid=r['tid'],db=db,q=r['q'],previous_question=old['q'],
                                  prior=prior,prior_right=old['labels']['ts'],sql=r['selected'],
                                  states=states,gap='correct_selected_violation'))
            continue
        if not any(r['correct']):
            continue
        a=entity_query(ds,db,prior)
        b=entity_query(ds,db,r['selected'])
        if not a:
            gap='unknown_previous_entity'
        elif not b:
            gap='unknown_current_entity'
        elif a[:2]!=b[:2]:
            gap='different_entity'
        elif not all(map(violation,states)):
            gap='winning_cluster_not_disproved'
        else:
            gap='no_eligible_correct_alternative'
        counts[gap]+=1
        audit.append(dict(did=r['did'],tid=r['tid'],db=db,q=r['q'],previous_question=old['q'],
                          prior=prior,prior_right=old['labels']['ts'],sql=r['selected'],states=states,gap=gap))
    write(HERE/f'e2_gaps_{ds}.json',dict(counts=counts,audit=audit))
    print(ds,counts,flush=True)


if __name__=='__main__':
    for ds in DATASETS:
        analyze(ds)
