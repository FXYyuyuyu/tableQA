"""Aggregate fixed-policy winning and losing turns and dialogues against e358."""
from collections import Counter, defaultdict
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from run_generate import OUT, ARMS, SETS, read, write
from run_eval import dev, EXPS


def extra(report,data,work):
    cache={}
    # Recover the pre-submission e358 representative, as in the prior selector ablation.
    typed_events=list(map(dev.json.loads,(EXPS/'e358_select_fullstack/selection_events.jsonl').read_text().splitlines()))
    rw={}
    src=(EXPS/'e316_paper_runs/em_rewrite_abl.py').read_text().split('split = sys.argv[1]')[0]
    exec(compile(src,'frozen_submission_rewrite','exec'),rw)
    from h1_rule import rewrite as h1b
    for ds,d in data.items():
        formal=d['views']['both'][1]
        predictions=dev.load_predictions(EXPS/'e334_witness_chain'/f'pred_e335ng_{ds[0]}_X.sql',formal)
        for event in typed_events:
            if event['dataset']==ds and event['layer']=='core' and event['before']!=event['after']:
                i=event['index']
                assert predictions[i]==event['before']
                predictions[i]=event['after']
        extra_sql=[]
        for t in formal:
            i=len(extra_sql)
            db=t['db']
            extra_sql.append(None)
            if t['q'].strip()=='* I have left the chat *':
                continue
            def sig(sql):
                if not sql:
                    return None
                key=('execute',(sql,db))
                if key not in work:
                    _,work[key]=dev.runtime['pool_job'](key)
                v=work[key]
                assert not v['error'],v['error']
                return v['value']['sig'] if v['value'] else None
            if len(t['cands'])!=9:
                continue
            a,b=(sig(c['sql']) for c in t['cands'][7:])
            if a is None or a!=b:
                continue
            old=sig(predictions[i])
            if old==a:
                continue
            g=Counter(sig(c['sql']) for c in t['cands'][:7])
            if not g[a] or (old is not None and g[a]+2<=g[old]):
                continue
            sql=t['cands'][8]['sql']
            sql=h1b(sql,t['q'],True) or sql
            sql=rw['rewrite'](sql,db) or sql
            extra_sql[i]=h1b(sql,t['q'],True) or sql
        cache[ds]=extra_sql
    keys={( 'label',(ds,s,t['gold'],t['db'])) for ds,sqls in cache.items()
          for t,s in zip(data[ds]['rows'],sqls) if s}
    with ProcessPoolExecutor(6,initializer=dev.runtime['init_worker']) as pool:
        for key,result in pool.map(dev.runtime['pool_job'],sorted(keys-work.keys())):
            work[key]=result
    for ds,sqls in cache.items():
        rows=read(OUT/f'paired_{ds}.json')
        for r,t,s in zip(rows,data[ds]['rows'],sqls):
            final=work['label',(ds,s,t['gold'],t['db'])] if s else None
            if final:
                assert not final['error'],final['error']
            r['arms']['agreement']=dict(r['arms']['both'],final=final['value'] if final else r['arms']['typed_select']['final'])
            r['agreement_switch']=bool(s)
        write(OUT/f'paired_{ds}.json',rows)


def aggregate():
    sys_path=str(EXPS/'e404_blind_followup')
    import sys
    sys.path.insert(0,sys_path)
    # Existing evaluator has the same module name, so resolve the helper directly.
    import importlib.util
    spec=importlib.util.spec_from_file_location('bootstrap_408',EXPS/'e404_blind_followup/evaluate.py')
    h=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    out={}
    for ds in SETS:
        rows=read(OUT/f'paired_{ds}.json')
        groups=defaultdict(list)
        for r in rows:
            groups[r['did']].append(r)
        base='typed_select'
        db=np.array([g[0]['db'] for g in groups.values()])
        arm_scores={}
        for arm in rows[0]['arms']:
            a,b=(np.array([h.truth([r['arms'][name]['final'] for r in group]) for group in groups.values()]) for name in (arm,base))
            score=h.compare(a,b,db)
            count=Counter()
            for r in rows:
                x,y=(r['arms'][n] for n in (arm,base))
                xn,yn=bool(x['support']),bool(y['support'])
                count['coverage']+=xn
                count['new_coverage']+=xn and not yn
                count['lost_coverage']+=yn and not xn
                count['new_coverage_selected']+=xn and not yn and x['final']['ts']
                count['turn_wins']+=x['final']['ts'] and not y['final']['ts']
                count['turn_losses']+=y['final']['ts'] and not x['final']['ts']
            count['dialogue_wins']=int((a[:,5]>b[:,5]).sum())
            count['dialogue_losses']=int((a[:,5]<b[:,5]).sum())
            score['counts']=count
            arm_scores[arm]=score
        selected={tuple(x) for x in read(OUT/f'panel_{ds}.json')}
        control={}
        for arm in ('direct','scope'):
            control[arm]=np.array([h.truth([r['arms'][arm]['final'] for r in group]) for group in groups.values()])
        scope_vs_direct=h.compare(control['scope'],control['direct'],db)
        cases=[dict(did=r['did'],tid=r['tid'],db=r['db'],original=r['arms'][base],scope=r['arms']['scope'],
                    both=r['arms']['both'],agreement=r['arms']['agreement']) for r in rows
               if r['arms'][base]['final']['ts']!=r['arms']['scope']['final']['ts']
               or not r['arms'][base]['support'] and r['arms']['both']['support']]
        write(OUT/f'cases_{ds}.json',cases)
        usage={}
        for arm in ARMS:
            records=[read(OUT/'answers'/f"{ds}-{r['did']}-{r['tid']}-{arm}.json") for r in rows if (str(r['did']),r['tid']) in selected]
            usage[arm]=dict(status=Counter(r['status'] for r in records),tokens={k:sum(r['usage'].get(k,0) for r in records)
                            for k in ('prompt_tokens','completion_tokens')})
        out[ds]=dict(turns=len(rows),dialogues=len(groups),metrics=arm_scores,usage=usage,scope_vs_direct=scope_vs_direct,
                     agreement_switches=sum(r['agreement_switch'] for r in rows))
    write(OUT/'summary.json',out)
