from pathlib import Path
import json
import pickle
import sys
H=Path(__file__).resolve().parent
DS=sys.argv[1]
sys.path.insert(0,str(H.parent/'e471_repaired_consensus'))
from selection import read, select_rows, E, EXPS


def main(ds):
    archive=EXPS/'e392_history_factorial'
    tasks=read(H/f'exposures_{ds}.json')
    ids={t['did'] for t in tasks}
    texts={};affected={}
    for task in tasks:
        did,k=task['did'],task['slot']
        for arm in ('native','own'):
            suffix=read(H/'suffixes'/f'{ds}-{did}-{k}-{arm}.json')
            assert [r['tid'] for r in suffix]==list(range(task['start']+1,task['last']+1))
            for r in suffix:
                texts[did,r['tid'],k,arm]=r['raw']
                affected.setdefault((did,r['tid']),set()).add(k)
    with (archive/f'dialogs_{ds}.jsonl').open() as stream:
        source={d['did']:d for d in map(json.loads,stream) if d['did'] in ids}
    cache=pickle.loads((archive/'candidate_cache.pkl').read_bytes())
    systems=E.load_frozen()
    table=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    inputs,jobs=[],set()
    for index,r in enumerate(table):
        did,tid,db=r['did'],r['tid'],r['db']
        if did not in ids:continue
        traces=source[did]['turns'][tid]['arms']['independent']['chains']
        raw=[tr['pred_sql'] for tr in traces]
        arms={'archive':raw}
        for a in ('native','own'):
            arms[a]=[texts.get((did,tid,k,a),s) for k,s in enumerate(raw)]
        inputs.append((index,r,arms))
        jobs.update((ds,s,r['gold'],db) for seq in arms.values() for s in seq)
    rows=select_rows(ds,inputs,jobs,('archive','native','own'),cache,systems,canonical)
    for row in rows:
        row['affected']=sorted(affected.get((row['did'],row['tid']),set()))
    (H/f'pool_{ds}.json').write_text(json.dumps(rows,ensure_ascii=False))


if __name__=='__main__':
    main(DS)
