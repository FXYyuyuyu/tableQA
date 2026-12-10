"""Evaluate a causal history switch and a cross-turn selector using archived training rollouts."""
import json
import pickle
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
SRC = OUT.parent/'e392_history_factorial'
REF = re.compile(r'\b(those|these|them|their|of the above)\b',re.I)
def read(p): return json.loads(p.read_text())

def choose(sigs, original, prev):
    groups=defaultdict(list)
    for k,s in enumerate(sigs):
        if s is not None: groups[s].append(k)
    if not prev or sigs[original] not in groups:return original
    top=max(map(len,groups.values()))
    leaders=[g for g in groups.values() if len(g)==top]
    if len(leaders)<2 or len(groups[sigs[original]])<top:return original
    scores=[len(set(g)&prev) for g in leaders]
    if scores.count(max(scores))!=1:return original
    target=leaders[scores.index(max(scores))]
    return original if original in target else min(set(target)&prev)

def run(ds,cache,em):
    meta={(t['did'],t['tid']):t for t in read(OUT.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
    modes=['independent','gated_sql_prev']
    selected={m:{(x['did'],x['tid']):x for x in read(SRC/f'selected_{ds}_{m}.json')} for m in modes}
    grouped=defaultdict(list);actions=Counter()
    with (SRC/f'dialogs_{ds}.jsonl').open() as fd:
        for d in map(json.loads,fd):
            flags=defaultdict(list); decision=None;prev=set();selector_changed=False
            for j,t in enumerate(d['turns']):
                key=d['did'],j
                a=t['arms']['independent'];g=t['arms']['gated_sql_prev']
                q=a['chains'][0]['question']
                if decision is None:
                    if any(c['history_intervened'] for c in g['chains']):
                        old=d['turns'][j-1]['arms']['independent']
                        decision=bool(REF.search(q) and old['chains'][old['winner']]['exec']['n_rows']>0)
                        actions['shared_dialogues']+=decision
                    else:
                        assert all(x['response']==y['response'] and x['pred_sql']==y['pred_sql'] for x,y in zip(a['chains'],g['chains']))
                base=selected['independent'][key];hist=selected[modes[int(bool(decision))]][key]
                vals=[cache[ds,c['pred_sql'],meta[key]['gold'],d['db']]['value'] for c in a['chains']]
                def sig(v):
                    e=v['executions'].get(v['sql'])
                    return e['sig'] if e else None
                sigs=list(map(sig,vals)); k=choose(sigs,base['slot'],prev)
                selector_changed |= k!=base['slot']; actions['changed_selections']+=k!=base['slot']
                v=vals[k];sql=v['sql']
                assert vals[base['slot']]['sql']==base['sql']
                lab=dict(v['labels'][sql]['normal'],em=em[sql,meta[key]['gold'],d['db']]['value'])
                if k==base["slot"]:
                    assert lab==base["labels"]
                prev={i for i,s in enumerate(sigs) if s is not None and s==sigs[k]}
                for m,l in [('base',base['labels']),('history',hist['labels']),('selector',lab)]:
                    flags[m].append([l[s] for s in ['em','ex','ts']])
            actions['selector_dialogues']+=selector_changed
            for m,v in flags.items():
                z=np.array(v);grouped[m].append([*z.sum(axis=0),*z.all(axis=0),len(z),1])
    b=np.array(grouped['base']);draws=np.random.default_rng(397).integers(len(b),size=(10000,len(b)))
    out={}
    for m,rows in grouped.items():
        arr=np.array(rows);res={}
        for j,k in enumerate(['QM-EM','QM-EX','QM-TS','IM-EM','IM-EX','IM-TS']):
            den=b[:,6 if j<3 else 7]; diff=arr[:,j]-b[:,j]
            res[k]=dict(score=100*arr[:,j].sum()/den.sum(),delta=100*diff.sum()/den.sum(),
                        ci=np.percentile(100*diff[draws].sum(axis=1)/den[draws].sum(axis=1),[2.5,97.5]).tolist())
        out[m]=res
    return dict(actions=actions,metrics=out)
if __name__ == "__main__":
    cache=pickle.load(open(SRC/'candidate_cache.pkl','rb'));em=pickle.load(open(SRC/'em_cache.pkl','rb'))
    report={ds:run(ds,cache,em) for ds in ['sparc','cosql']}
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    for ds,r in report.items():
     print(ds,r['actions'])
     for m,t in r['metrics'].items():print(m,[round(x['delta'],3) for x in t.values()])
