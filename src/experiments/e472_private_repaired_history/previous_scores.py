"""Score the first history edit on the question that produced it."""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e471_repaired_consensus'))
from score_trial import read,write,score_job


def main():
    repair=pickle.loads((H/'repair_inputs.pkl').read_bytes())
    for ds in ('sparc','cosql'):
        tasks=read(H/f'exposures_{ds}.json')
        ids={t['did'] for t in tasks}
        with (E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as stream:
            archive={d['did']:d for d in map(json.loads,stream) if d['did'] in ids}
        table={(r['did'],r['tid']):r for r in read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
        events=[];jobs=set()
        for task in tasks:
            did,tid,slot,db=task['did'],task['start'],task['slot'],task['db']
            raw=archive[did]['turns'][tid]['arms']['independent']['chains'][slot]['pred_sql']
            fixed=repair[ds,db,raw]
            ref=table[did,tid]['gold']
            events.append(dict(**task,raw=raw,fix=fixed,ref=ref))
            jobs.update(('train',ds,db,sql,ref) for sql in (raw,fixed))
        with ProcessPoolExecutor(6) as pool:
            labels=dict(pool.map(score_job, sorted(jobs),chunksize=2))
        for r in events:
            r['ts']={a:labels['train',ds,r['db'],r[a],r['ref']]['ts'] for a in ('raw','fix')}
        write(H/f'first_repairs_{ds}.json',events)


if __name__=='__main__':
    main()
