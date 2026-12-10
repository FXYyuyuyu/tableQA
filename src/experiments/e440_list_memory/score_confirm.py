from collections import Counter
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE/'confirmation'
EXPS=HERE.parent
spec=importlib.util.spec_from_file_location('scope_study_scoring',EXPS/'e438_rowset_generation/score.py')
score=importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def main(folder=None,database_holdout=True):
    global OUT
    if folder is not None:
        OUT=folder
    score.trial.SETDIRS.extend([EXPS/'e436_display_history/suite_extra',EXPS/'e438_rowset_generation/suite_extra',HERE/'confirmation/suite_extra',OUT/'suite_extra'])
    targets={p['db'] for ds in ('sparc','cosql') for p in score.read(OUT/f'panel_confirm_{ds}.json')}
    need=sorted(db for db in targets if not score.trial.fixtures(db))
    if need:
        subprocess.run([sys.executable,str(EXPS/'e278_train_testsuite/gen.py'),'train','40',str(OUT/'suite_extra'),','.join(need)],check=True)
        score.trial.fixtures.cache_clear()
    discovery={p['db'] for ds in ('sparc','cosql') for p in score.read(EXPS/'e436_display_history'/f'panel_{ds}.json')}
    if database_holdout:
        assert not targets&discovery
    report={}
    for ds in ('sparc','cosql'):
        rows=[]
        raw=score.read(score.ROOT/'data'/ds/'train.json')
        for d in score.read(OUT/f'panel_confirm_{ds}.json'):
            group=score.read(OUT/'dialogs'/f"confirm-{ds}-{d['did']}.json")
            ref=raw[d['did']]
            assert ref['database_id']==d['db'] and len(group)==len(ref['interaction'])
            for i,(r,t) in enumerate(zip(group,ref['interaction'])):
                assert r['q']==t['utterance'] and r['tid']==i and r['db']==d['db']
                for name,a in r['arms'].items():
                    source='plain' if name=='local' else name
                    assert a['prev']==(group[i-1]['arms'][source]['sql'] if i else '')
                rows.append(dict(r,gold=t['query']))
        if not rows:
            report[ds]=dict(turns=0,dialogues=0,dbs=0)
            continue
        score.label(ds,rows)
        score.write(OUT/f'paired_{ds}.json',rows)
        report[ds]=score.summarize(rows)
        print(ds,report[ds]['pairs']['closed-plain']['counts'],flush=True)
    cost=Counter()
    for p in (OUT/'answers').glob('*.json'):
        usage=score.read(p)['usage']
        cost.update(requests=1,prompt_tokens=usage['prompt_tokens'],output_tokens=usage['completion_tokens'])
    score.write(OUT/'report.json',dict(datasets=report,cost=cost,dbs_overlapping_discovery=sorted(targets&discovery)))


if __name__=='__main__':
    main()
