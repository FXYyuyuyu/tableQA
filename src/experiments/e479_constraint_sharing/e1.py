from collections import Counter, defaultdict
from itertools import combinations

from common479 import DATASETS,EXPS,HERE,execute,groups,kind,mirror,read,signature,write

EXISTING=(0,2,4,5,6)
PROTECTED={1,2,4}
FREE=[k for k in range(7) if k not in PROTECTED]


def inspect_cases(ds):
    if ds!='sparc':
        return {}
    out={}
    for did in ('98','117'):
        t=read(EXPS/'e478_balanced_evidence'/'dialogs'/f'{ds}-{did}.json')
        turn=t['arms']['control']['sqls']
        local=groups(ds,t['db'],turn,EXISTING)
        out[did]={'first_wave_votes':[len(g) for g in local],
                  'first_wave_clusters':[[k+1 for k in g] for g in local],
                  'seven_votes':[len(g) for g in groups(ds,t['db'],turn)]}
    return out


def measure(ds):
    rows=list(mirror(ds))
    by_type=defaultdict(lambda:[Counter() for _ in range(7)])
    parts=defaultdict(Counter)
    first_wave=defaultdict(Counter)
    recipient={','.join(str(k+1) for k in pair):Counter() for pair in combinations(FREE,2)}
    slots=[Counter() for _ in range(7)]
    followups=Counter()
    for r in rows:
        flags=r['correct']
        for k,f in enumerate(flags):
            slots[k]['correct']+=f
            slots[k]['unique']+=f and sum(flags)==1
            if r['tid']:
                slots[k]['followup_correct']+=f
                slots[k]['followup_unique']+=f and sum(flags)==1
        for pair, stats in zip(combinations(FREE,2),recipient.values()):
            cached_correct=any(flags[k] for k in range(7) if k not in pair)
            stats['covered_five']+=cached_correct
            if r['tid']:
                stats['covered_five_followup']+=cached_correct
                stats['lost_native_coverage']+=any(flags) and not cached_correct
                stats['receiver_correct']+=sum(flags[k] for k in pair)
        if r['tid']==0:
            prev=r
            continue
        cat=kind(r['q'])
        assert (prev['did'],prev['tid']+1)==(r['did'],r['tid'])
        followups['total']+=1
        prior_group=groups(ds,r['db'],prev['sqls'])
        prior_sig=signature(ds,r['db'],prev['selected'])
        prior_votes=next((len(g) for g in prior_group
                          if signature(ds,r['db'],prev['sqls'][g[0]])==prior_sig),0) if prior_sig else 0
        current_group=groups(ds,r['db'],r['sqls'])
        selected_correct=r['labels']['ts']
        covered=any(flags)
        current_support_group=next((g for g in current_group
             if signature(ds,r['db'],r['sqls'][g[0]])==signature(ds,r['db'],r['selected'])),[])
        second_correct=(not selected_correct and len(current_group)>=2 and
                        any(flags[k] for k in current_group[1]) and current_support_group==current_group[0])
        weak=len(current_group)>=2 and len(current_group[0])-len(current_group[1])<=2
        surfaces=['all','first_followup' if r['tid']==1 else 'later_previous_correct' if prev['labels']['ts'] else 'later_previous_wrong',
                  'previous_correct' if prev['labels']['ts'] else 'previous_wrong', 'type_'+cat]
        for key in surfaces:
            c=parts[key]
            c['turns']+=1
            c['selected_wrong']+=not selected_correct
            c['covered_but_wrong']+=covered and not selected_correct
            c['correct_runner_behind_selected_leader']+=second_correct
            c['all_wrong']+=not covered
            c['previous_correct_and_at_least_one_private_wrong']+=prev['labels']['ts'] and not all(prev['correct'])
            c['covered_miss_previous_correct_private_wrong']+=covered and not selected_correct and prev['labels']['ts'] and not all(prev['correct'])
            c['covered_miss_current_correct_has_wrong_history']+=covered and not selected_correct and prev['labels']['ts'] and any(
                now and not before for before,now in zip(prev['correct'],flags))
            c['covered_miss_has_prior_wrong_and_current_wrong_slot']+=covered and not selected_correct and prev['labels']['ts'] and any(
                not now and not before for before,now in zip(prev['correct'],flags))
            c['weak_margin']+=weak
            c['weak_margin_covered_miss']+=weak and covered and not selected_correct
            c['previous_support_at_least_five']+=prior_votes>=5
        for k,(last,this) in enumerate(zip(prev['correct'],flags)):
            for name in ('all',cat):
                d=by_type[name][k]
                prefix='prev_right' if last else 'prev_wrong'
                d[prefix+'_count']+=1
                d[prefix+'_now_right']+=this
        for pair in combinations(FREE,2):
            g=groups(ds,r['db'],r['sqls'],[k for k in range(7) if k not in pair])
            if len(g)<2:
                continue
            lead=g[0]
            counts=first_wave[','.join(str(k+1) for k in pair)]
            n=len(lead)
            popul='empty' if execute(ds,r['db'],r['sqls'][lead[0]])[0]=='empty' else 'nonempty'
            counts[f'{popul}_lead_{n}']+=1
            counts[f'{popul}_lead_{n}_correct']+=any(flags[k] for k in lead)
            if n<=3 and popul=='nonempty' and execute(ds,r['db'],r['sqls'][g[1][0]])[0]=='ok':
                counts['eligible']+=1
                counts['eligible_first_two_covered']+=any(flags[k] for h in g[:2] for k in h)
                counts['eligible_full_covered_miss']+=covered and not selected_correct
                counts['eligible_top_two_covered_miss']+=not selected_correct and any(flags[k] for h in g[:2] for k in h)
                counts['eligible_control_already_correct']+=selected_correct
                counts['eligible_removed_slot_only_coverage']+=covered and not any(flags[k] for k in range(7) if k not in pair)
        prev=r
    return {'turns':len(rows),'dialogues':len({x['did'] for x in rows}),'parts':parts,
            'propagation':by_type,'slots':slots,'pairs':recipient,'first_wave':first_wave,'e478_harms':inspect_cases(ds)}


if __name__=='__main__':
    for ds in DATASETS:
        write(HERE/f'e1_{ds}.json',measure(ds))
        print(ds,flush=True)
