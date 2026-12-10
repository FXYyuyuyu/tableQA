"""Exact archival first-followup test of one C1 SQL transplant."""
import hashlib
import json
import pickle
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from policy import EXPS, HERE, execute, route
from prepare import archive
from evaluate import flips, metrics

sys.path.insert(0, str(EXPS/'e471_repaired_consensus'))
from selection import E, select_rows, read
from score_trial import score_job, paired_counts, comparison
from history import replace_sql


def measure(ds):
    table = read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canonical = read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    candidates = pickle.loads((EXPS/'e392_history_factorial'/'candidate_cache.pkl').read_bytes())
    cal = {(r['did'],r['tid']):r for r in read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')}
    source = {}
    for d in archive(ds):
        if len(d['turns']) < 2:
            continue
        first, follow = d['turns'][:2]
        fallback = {}
        for turn in (first, follow):
            for arm in turn['arms'].values():
                for chain in arm['chains']:
                    ref, = chain['requests']
                    if 'direct_fallback' in ref:
                        key=chain['source_slot'],ref['prompt_sha256']
                        assert fallback.setdefault(key,ref['direct_fallback']) == ref['direct_fallback']
        parents = first['arms']['independent']['chains']
        control = follow['arms']['independent']['chains']
        raw = [c['pred_sql'] for c in parents]
        acts = route(raw,[execute(ds,d['db'],s) for s in raw])
        rec = next(((k,v) for k,v in acts.items() if v['role']=='receive' and not v['runner']), None)
        changed = list(control)
        if rec:
            k,action = rec
            donor = action['donor']
            assert first['arms']['sql_prev']['winner'] == donor
            trans = follow['arms']['sql_prev']['chains'][k]
            assert trans['history_intervened']
            c=parents[k]
            expected=[dict(sql=raw[donor],text=replace_sql(c['response'],raw[donor],raw[k]))]
            key=hashlib.sha256(json.dumps(expected,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            assert key == trans['history_input_sha256']
            changed[k]=trans
        source[d['did']] = dict(first=parents,old=control,new=changed,fallback=fallback,slot=rec[0] if rec else None,
                                 two=len(d['turns'])==2)
    inputs,jobs=[],set()
    for i,t in enumerate(table):
        if t['did'] not in source or t['tid']>1:
            continue
        d=source[t['did']]
        seq={a:[s['pred_sql'] for s in (d['first'] if t['tid']==0 else d[k])] for a,k in [('archive','old'),('x1','new')]}
        inputs.append((i,t,seq))
        jobs.update((ds,s,t['gold'],t['db']) for ss in seq.values() for s in ss)
    assert jobs <= candidates.keys()
    rows=select_rows(ds,inputs,jobs,('archive','x1'),candidates,E.load_frozen(),canonical)
    label_jobs=set()
    for r in rows:
        d=source[r['did']]
        c=cal[r['did'],r['tid']]
        a,b=r['arms']['x1'],r['arms']['archive']
        assert b['slots']==c['sqls']
        r['slot']=d['slot'] if r['tid'] else None
        if a['chosen']!=b['chosen']:
            label_jobs.add(('train',ds,r['db'],a['chosen'],r['gold']))
        if r['slot'] is not None:
            label_jobs.add(('train',ds,r['db'],a['slots'][r['slot']],r['gold']))
    with ProcessPoolExecutor(4) as pool:
        grades=dict(pool.map(score_job,sorted(label_jobs)))
    for r in rows:
        c=cal[r['did'],r['tid']]
        a,b=r['arms']['x1'],r['arms']['archive']
        def label(s):
            return grades['train',ds,r['db'],s,r['gold']]
        r['labels']={'archive':c['base'],'x1':c['base'] if a['chosen']==b['chosen'] else label(a['chosen'])}
        k=r['slot']
        old=c['flags']; new=list(old)
        if k is not None:
            new[k]=label(a['slots'][k])['ts']
            r['receiver_ts']=[new[k],old[k]]
        r['cover']=[any(new),any(old)]
    follow=[r for r in rows if r['tid']]
    target=[r for r in follow if r['slot'] is not None]
    two=[r for r in rows if source[r['did']]['two']]
    def fallbacks(d, arm):
        return sum(d['fallback'][c['source_slot'],c['requests'][0]['prompt_sha256']] for c in [*d['first'],*d[arm]])
    out=dict(complete_first_followups=len(follow),triggered=len(target),receiver_ts=flips(r['receiver_ts'] for r in target),
             followup_selected_ts=flips((r['labels']['x1']['ts'],r['labels']['archive']['ts']) for r in follow),
             coverage=flips(r['cover'] for r in follow),natural_two_turn_dialogues=len(two)//2,
             natural_two_turn_paired=paired_counts(two,'x1','archive'),natural_two_turn_ci=comparison(two,'x1','archive')['ci'],
             natural_two_turn_absolute={a:metrics(two,[r['labels'][a] for r in two]) for a in ('archive','x1')},
             archived_extra_decodes={a:sum(fallbacks(d,a) for d in source.values()) for a in ('old','new')})
    (HERE/f'first_crossover_{ds}.json').write_text(json.dumps(out,indent=2))
    (HERE/f'first_crossover_cases_{ds}.json').write_text(json.dumps(target,ensure_ascii=False))


if __name__=='__main__':
    for dataset in ('sparc','cosql'):
        measure(dataset)
