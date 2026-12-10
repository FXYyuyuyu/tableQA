#!/usr/bin/env python3
"""Score complete paired first-turn resource experiments; never claim IM."""
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/experiments/e326_cosql_train_mirror')]
os.environ.update(R2_PREC='1',UGROUND='1',IXPREF='1',NOJ2='1',NOR4PREF='1')
from slot_swap import labeled


def main():
    plan=json.loads((HERE/'matched_plan.json').read_text())
    report=dict(metric='first-turn train synthetic TS; not IM',datasets={})
    for ds,p in plan['datasets'].items():
        bt={(str(t['did']),int(t['tid'])):t for t in labeled(ds,[p['source']]*8,'e334_'+p['source']) if int(t['tid'])==0}
        tables={}
        for arm in ('match','control'):
            name=f"e341{p['tag']}_ft_{arm}"
            if not (ROOT/'src/runs'/name/'e341_complete.json').exists():raise RuntimeError(f'{name} incomplete')
            tr=list(map(json.loads,(ROOT/'src/runs'/name/'traces.jsonl').read_text().splitlines()))
            if len(tr)!=p['total'] or len({str(r['dialog_id']) for r in tr})!=p['total']:raise RuntimeError('bad trace coverage')
            tab={(str(t['did']),int(t['tid'])):t for t in labeled(ds,[name]*8,'e341_'+name)}
            if tab.keys()!=bt.keys():raise RuntimeError('bad coverage')
            for key,t in tab.items():
                b=bt[key]
                if (t['db'],t['q'],t['gold'])!=(b['db'],b['q'],b['gold']):raise RuntimeError('sample identity mismatch')
                if key[0] not in p['triggers'] and t['cands'][0]['sql']!=b['cands'][0]['sql']:raise RuntimeError('untriggered changed')
            tables[arm]=tab
        def compare(a,b):
            keys=sorted(bt)
            changes=np.array([int(b[k]['cands'][0]['ok'])-int(a[k]['cands'][0]['ok']) for k in keys])
            rng=np.random.default_rng(341)
            boots=changes[rng.integers(len(keys),size=(10000,len(keys)))].mean(axis=1)*100
            bydb=defaultdict(lambda:dict(wins=0,losses=0,n=0))
            for key,d in zip(keys,changes):
                e=bydb[bt[key]['db']];e['n']+=1;e['wins']+=int(d==1);e['losses']+=int(d==-1)
            return dict(delta_qm=float(changes.mean()*100),wins=int(sum(changes==1)),losses=int(sum(changes==-1)),
                        paired_bootstrap_95ci=np.quantile(boots,[.025,.975]).tolist(),by_database=dict(bydb))
        item=dict(n=p['total'],regenerated=p['regenerate'],
                  qm={name:100*sum(t['cands'][0]['ok'] for t in table.values())/len(table) for name,table in dict(baseline=bt,**tables).items()},
                  match_vs_baseline=compare(bt,tables['match']),control_vs_baseline=compare(bt,tables['control']),
                  match_vs_control=compare(tables['control'],tables['match']))
        if ds=='cosql' and (HERE/'suite_supplement_manifest.json').exists():
            # Secondary diagnostic only: do not silently replace the frozen gate.
            from eval_supplement import judge
            manifest=json.loads((HERE/'suite_supplement_manifest.json').read_text())
            dbs=set(manifest['databases'])
            cache_path=HERE/'labels_extra_cosql.json'
            cache=json.loads(cache_path.read_text()) if cache_path.exists() else {}
            all_tables=dict(baseline=bt,**tables)
            jobs={(t['cands'][0]['sql'],t['gold'],t['db']) for tab in all_tables.values() for t in tab.values()
                  if t['db'] in dbs and t['cands'][0]['ok']}
            todo=sorted(j for j in jobs if '\x1f'.join(j) not in cache)
            with ProcessPoolExecutor(8) as pool:
                for j,v in pool.map(judge,todo,chunksize=1):cache['\x1f'.join(j)]=v
            if any(cache['\x1f'.join(j)]['error'] for j in jobs):raise RuntimeError('uncertain supplemental labels')
            revised={}
            for name,tab in all_tables.items():
                revised[name]={}
                for key,t in tab.items():
                    c=t['cands'][0]
                    ok=bool(c['ok']) and (t['db'] not in dbs or cache['\x1f'.join((c['sql'],t['gold'],t['db']))]['ok'])
                    revised[name][key]=dict(t,cands=[dict(c,ok=ok)])
            item['extended_suite_sensitivity']=dict(version=manifest['version'],
                qm={n:100*sum(t['cands'][0]['ok'] for t in tab.values())/len(tab) for n,tab in revised.items()},
                match_vs_baseline=compare(revised['baseline'],revised['match']),
                control_vs_baseline=compare(revised['baseline'],revised['control']),
                match_vs_control=compare(revised['control'],revised['match']))
            (HERE/'matched_extra_labels.json').write_text(json.dumps({'\x1f'.join(j):cache['\x1f'.join(j)] for j in jobs},indent=2))
        report['datasets'][ds]=item
        print('RESULT',ds,json.dumps({k:v for k,v in item.items() if not k.endswith('baseline') and k!='match_vs_control'}),flush=True)
    comps=['match_vs_baseline','match_vs_control']
    passed=all(all(x[c]['delta_qm']>=0 for x in report['datasets'].values()) and
               sum(x[c]['wins']-x[c]['losses'] for x in report['datasets'].values())>0 for c in comps)
    report['first_turn_gate']='PASS_REQUIRES_FULL_TRAIN' if passed else 'FAIL_STOP'
    (HERE/'matched_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('GATE',report['first_turn_gate'],flush=True)


if __name__=='__main__':main()
