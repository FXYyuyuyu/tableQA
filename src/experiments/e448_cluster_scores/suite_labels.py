"""Use the same original database and 40-instance fixtures for fitting and reporting."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json,pickle,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import trial,score_job
trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
read,write=trial.di.read,trial.di.write

def main():
    arch=EXPS/'e392_history_factorial'
    cache=pickle.loads((arch/'candidate_cache.pkl').read_bytes())
    for ds in ('sparc','cosql'):
        archive={r['did']:r for r in map(json.loads,(arch/f'dialogs_{ds}.jsonl').open())}
        rows=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        canonical=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        existing=read(EXPS/'e433_projection_generation'/f'paired_train_{ds}.json')
        jobs=set();vals=[]
        for r,c in zip(rows,canonical):
            assert len(trial.fixtures(r['db']))==40
            seq=[]
            for tr in archive[r['did']]['turns'][r['tid']]['arms']['independent']['chains']:
                p=cache[ds,tr['pred_sql'],r['gold'],r['db']]['value']
                seq.append((p['sql'],p['labels'][p['sql']]['normal']['ts']))
            vals.append(seq)
            jobs.update(('train',ds,r['db'],s,r['gold']) for s in [*(p[0] for p in seq),c['sql']])
        with ProcessPoolExecutor(10) as ex:labels=dict(ex.map(score_job,sorted(jobs),chunksize=4))
        packet=[]; summary=Counter();diff=[]
        for r,c,e,seq in zip(rows,canonical,existing,vals):
            key=lambda s:('train',ds,r['db'],s,r['gold'])
            flags=[labels[key(s)]['ts'] for s,_ in seq];base=labels[key(c['sql'])]
            assert c['sql']==e['pred']['base'] and (r['did'],r['tid'])==(e['did'],e['tid'])
            summary['prior_candidate_label_disagreements']+=sum(v!=f for (_,v),f in zip(seq,flags))
            summary['e422_submission_ts_disagreements']+=base['ts']!=c['after']['ts']
            summary['e433_submission_ts_disagreements']+=base['ts']!=e['labels']['base']['ts']
            if base['ts']!=c['after']['ts']:diff.append([r['db'],r['did'],r['tid']])
            packet.append(dict(did=r['did'],tid=r['tid'],sqls=[s for s,_ in seq],flags=flags,base=base))
        assert not summary['e433_submission_ts_disagreements'],summary
        write(HERE/f'calibration_{ds}.json',packet)
        write(HERE/f'suite_audit_{ds}.json',dict(counts=summary,different_submissions=diff))
        print(ds,summary,flush=True)
if __name__=='__main__':main()
