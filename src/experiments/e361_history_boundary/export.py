#!/usr/bin/env python3
import hashlib
import json
import pickle
import random
import sqlite3
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parents[2]
E=R/'src/experiments/e350_normalized_history'


def main():
    diagnostic=json.loads((E/'completion_analysis.json').read_text())
    cache=pickle.loads((E/'candidate_cache.pkl').read_bytes())
    rng=random.Random(361)
    cases=[]
    for ds in ('sparc','cosql'):
        records={str(d['did']):d for d in map(json.loads,(E/f'dialogs_{ds}.jsonl').read_text().splitlines())}
        anat=pickle.loads((R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl').read_bytes())
        meta={(str(t['did']),int(t['tid'])):t for t in anat['turns']}
        pair=diagnostic['datasets'][ds]['protocols']['frozen']['paired_history']['pool_norm_vs_own']
        target={d:'loss' for d in pair['lost_dialogues']}
        target.update({d:'gain' for d in pair['gained_dialogues']})
        def flags(did,arm):
            bits=[]
            for turn in records[did]['turns']:
                tr=turn['arms'][arm];t=meta[(did,int(turn['tid']))]
                p=cache[(ds,tr['pred_sql'] or '',t['gold'],t['db'])]['value']
                bits.append(bool(p['labels'][p['sql']]['normal']['ts']))
            return bits
        controls=[]
        for did,d in records.items():
            if did in target or not any(t['arms']['own']['pred_sql']!=t['arms']['pool_norm']['pred_sql'] for t in d['turns']):continue
            a,b=flags(did,'own'),flags(did,'pool_norm')
            if all(a)==all(b):controls.append((did,all(a)))
        controls.sort(key=lambda x:int(x[0]));rng.shuffle(controls)
        n=len(pair['lost_dialogues']);positive=[d for d,ok in controls if ok];negative=[d for d,ok in controls if not ok]
        chosen=positive[:n//2]+negative[:n-n//2]
        assert len(chosen)==n
        target.update({d:'control' for d in chosen})
        for did,category in target.items():
            d=records[did];a,b=flags(did,'own'),flags(did,'pool_norm')
            if category=='loss':boundary=next(i for i,(x,y) in enumerate(zip(a,b)) if x and not y)
            elif category=='gain':boundary=next(i for i,(x,y) in enumerate(zip(a,b)) if y and not x)
            else:boundary=next(i for i,t in enumerate(d['turns']) if t['arms']['own']['pred_sql']!=t['arms']['pool_norm']['pred_sql'])
            assert boundary>0
            arms=('pool_norm','own') if rng.getrandbits(1) else ('own','pool_norm')
            con=sqlite3.connect(f"file:{R}/data/sparc/database/{d['db']}/{d['db']}.sqlite?mode=ro",uri=True)
            schema=[x[0] for x in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'") if x[0]];con.close()
            history={label:[dict(question=turn['arms'][arm]['question'],generated_sql=turn['arms'][arm]['pred_sql'],committed_sql=turn['arms'][arm]['committed_sql'],carried_text=turn['arms'][arm]['history_carried']) for turn in d['turns'][:boundary]] for label,arm in zip(('A','B'),arms)}
            blind=dict(schema=schema,questions=[t['arms']['own']['question'] for t in d['turns'][:boundary+1]],
                history=history,A=d['turns'][boundary]['arms'][arms[0]]['pred_sql'],B=d['turns'][boundary]['arms'][arms[1]]['pred_sql'])
            cases.append((blind,dict(dataset=ds,did=did,boundary_tid=boundary,category=category,A=arms[0],B=arms[1])))
    rng.shuffle(cases)
    blind=[];key=[]
    for i,(b,k) in enumerate(cases,1):
        case=f'H{i:02}';blind.append(dict(case=case,**b));key.append(dict(case=case,**k))
    (H/'blind_cases.json').write_text(json.dumps(blind,ensure_ascii=False,indent=2)+'\n')
    (H/'sealed_key.json').write_text(json.dumps(key,ensure_ascii=False,indent=2)+'\n')
    (H/'export_manifest.json').write_text(json.dumps(dict(seed=361,cases=len(blind),losses=16,gains=8,controls=16,blind_sha256=hashlib.sha256((H/'blind_cases.json').read_bytes()).hexdigest()),indent=2)+'\n')
    print('EXPORTED',len(blind),'cases, no gold/labels/identities in blind file')


if __name__=='__main__':main()
