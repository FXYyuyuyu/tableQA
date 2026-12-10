from collections import Counter, defaultdict
import importlib.util
import os
from pathlib import Path
import shutil
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
ARMS = ('last_sql', 'last_question')
sys.path.insert(0,str(EXPS/'e408_scope_generation'))
import run_eval as common

dev = common.dev


def pools(ds,rows):
    selected={tuple(x) for x in common.read(OUT/f'panel_{ds}.json')}
    result={}
    for arm in ARMS:
        pools=[]
        for t in rows:
            raw=[c['raw'] for c in t['cands']]
            if (str(t['did']),t['tid']) in selected:
                p=OUT/'answers'/f"{ds}-{t['did']}-{t['tid']}-{arm}.json"
                raw.append(common.read(p)['sql'])
            pools.append(raw)
        result[arm]=pools
    return result


def summarize():
    sys.path.insert(0,str(EXPS/'e404_blind_followup'))
    spec=importlib.util.spec_from_file_location('paired_bootstrap',EXPS/'e404_blind_followup/evaluate.py')
    h=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    result={}
    for ds in ('sparc','cosql'):
        rows=common.read(dev.OUTPUT/f'paired_{ds}.json')
        panel={tuple(x) for x in common.read(OUT/f'panel_{ds}.json')}
        grouped=defaultdict(list)
        for row in rows:
            grouped[row['did']].append(row)
            if (str(row['did']),row['tid']) not in panel:
                assert all(row['arms'][arm]==row['arms']['typed_select'] for arm in ARMS)
        dbs=np.array([r[0]['db'] for r in grouped.values()])
        scores={}
        for arm,base in [('last_sql','typed_select'),('last_question','typed_select'),('last_question','last_sql')]:
            a,b=(np.array([h.truth([r['arms'][m]['final'] for r in g]) for g in grouped.values()]) for m in (arm,base))
            diag=a[:,5]-b[:,5]
            counts=Counter()
            for r in rows:
                x,y=(r['arms'][k] for k in (arm,base))
                counts['wins']+=x['final']['ts'] and not y['final']['ts']
                counts['losses']+=y['final']['ts'] and not x['final']['ts']
                counts['new_cover']+=bool(x['support']) and not y['support']
                counts['lost_cover']+=bool(y['support']) and not x['support']
                counts['new_cover_submitted']+=bool(x['support']) and not y['support'] and x['final']['ts']
            counts.update(dialogue_wins=int((diag>0).sum()),dialogue_losses=int((diag<0).sum()))
            scores[arm+'_vs_'+base]=dict(h.compare(a,b,dbs),counts=dict(counts))
        eligible=[r for r in rows if (str(r['did']),r['tid']) in panel]
        assert all(len(r['arms'][arm]['slots'])==8 for r in eligible for arm in ARMS)
        eighth={arm:sum(r['arms'][arm]['slots'][7] for r in eligible) for arm in ARMS}
        # A diagnostic upper bound: switch only when the additional candidate is correct.
        ceiling={}
        for arm in ARMS:
            wins=0
            for group in grouped.values():
                before=[r['arms']['typed_select']['final']['ts'] for r in group]
                possible=[ok or (len(r['arms'][arm]['slots'])==8 and r['arms'][arm]['slots'][7])
                          for ok,r in zip(before,group)]
                wins+=all(possible) and not all(before)
            ceiling[arm]=wins
        result[ds]=dict(eligible=len(panel),eighth_candidate_ts_correct=eighth,
                        oracle_extra_dialogues=ceiling,scores=scores)
    common.write(OUT/'report.json',result)


def export_submissions(report, data, work):
    from run_generate import tree
    original_record(report, data, work)
    for ds, dataset in data.items():
        panel={tuple(x) for x in common.read(OUT/f'panel_{ds}.json')}
        for arm in ARMS:
            previous=None
            lines=[]
            for row,query,baseline in zip(dataset['rows'],dataset['final'][arm],dataset['final']['typed_select']):
                if (str(row['did']),row['tid']) not in panel:
                    assert query==baseline
                if previous is not None and previous!=row['did']:
                    lines.append('')
                previous=row['did']
                if '\n' in query:
                    flat=' '.join(query.splitlines())
                    assert tree(query) is not None and tree(query)==tree(flat)
                    query=flat
                lines.append(query)
            (dev.OUTPUT/f'pred_{ds}_{arm}.sql').write_text('\n'.join(lines)+'\n')


original_record=dev.record_results
if __name__=='__main__':
    dev.record_results=export_submissions
    common.raw_pools=pools
    dev.ARMS=list(ARMS)
    dev.OUTPUT=OUT/'evaluation'
    dev.OUTPUT.mkdir(exist_ok=True)
    cache=dev.OUTPUT/'work_cache.pkl'
    if not cache.exists():
        shutil.copy2(EXPS/'e411_scope_recovery/evaluation/work_cache.pkl',cache)
    os.environ.update(EXPERIMENT_OUT=str(dev.OUTPUT),EXPERIMENT_MODES=','.join(('baseline','typed_select',*ARMS)))
    dev.run()
    summarize()
