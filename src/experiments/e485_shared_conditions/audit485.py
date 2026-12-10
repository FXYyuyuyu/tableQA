"""Cross-check every paired model request and the final clean-baseline comparisons."""
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'e479_constraint_sharing'


def read(p):
    return json.loads(p.read_text())


def audit(ds):
    events={p.stem.split('-',1)[1]:read(p) for p in (HERE/'events').glob(ds+'-*.json')}
    orig=read(OLD/f'six_{ds}.json')['cases']
    clean=read(HERE/f'clean_{ds}.json')
    expect={x['did'] for x in orig+clean}
    assert set(events)==expect
    checks=Counter()
    for d,e in events.items():
        old=read(OLD/'terminal_dialogs'/f'{ds}-{d}.json')['arms']
        for arm in ('control','conditions'):
            first=e['outputs'][arm+'1']
            second=e['outputs'][arm+'2']
            assert first['key']==second['key']==old[arm]['keys'][str(e['recipient'])]
            results=[read(HERE/'requests'/str(rep)/ds/(first['key']+'.json')) for rep in (1,2)]
            assert len(results)==2
            checks['prompt_pairs']+=1
            checks['repeat_sql_differences']+=first['sql']!=second['sql']
            checks['repeat_text_differences']+=results[0]['text']!=results[1]['text']
            for value in [first,second]:
                checks['new_vs_old_sql_differences']+=value['sql']!=old[arm]['sqls'][e['recipient']]
            for record in results:
                checks['requests']+=1
                for k in ('completion_tokens','prompt_tokens'):
                    checks[k]+=record['usage'][k]
    reports={}
    for tag in ('','clean_'):
        r=read(HERE/f'{tag}report_{ds}.json')
        changes={}
        for a,b in [('conditions1','control1'),('control1','archive'),('conditions1','archive')]:
            out={}
            for m in ('qm','im'):
                wins=[d for d,x in r['cases'].items() if x[m][a] and not x[m][b]]
                losses=[d for d,x in r['cases'].items() if x[m][b] and not x[m][a]]
                formula=(r['absolute'][a][m.upper()+'-ts']-r['absolute'][b][m.upper()+'-ts'])
                assert abs(formula-100*(len(wins)-len(losses))/(r['rows'] if m=='qm' else r['dialogs']))<1e-8
                out[m]=dict(wins=wins,losses=losses,delta_pp=formula)
            changes[a+'-'+b]=out
        reports[tag or 'original']=changes
    return dict(unique_turns=len(events),checks=checks,changes=reports)


if __name__=='__main__':
    for ds in ('sparc','cosql'):
        r=audit(ds)
        (HERE/f'audit_{ds}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
        print(ds,r,flush=True)
