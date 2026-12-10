"""Within the same 8B reply and input history, compare compiled SQL with its fallback."""
import json,os,re,sys
from pathlib import Path
HERE=Path(os.environ.get('RELATION_TRIAL_DIR', Path(__file__).resolve().parent)).resolve()
EXPS=HERE.parent
os.environ.update(MTSQL_PARSER_POLICY='fk',MTSQL_VALUE_SNAP_POLICY='scoped')
from mtsql.gen.paradigms import _extract_sql
from mtsql.gen.parser import structured_postprocess
from mtsql.schema.value_index import build_value_map,snap_literals
sys.path.insert(0,str(EXPS/'e434_field_roles'))
from score_experiments import trial
trial.SETDIRS.extend(EXPS/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
res={}
for ds in ('sparc','cosql'):
    paired=trial.di.read(HERE/f'paired_{ds}.json')
    bykey={(r['did'],r['tid']):r for r in paired}
    cases=[]
    for d in trial.di.read(HERE/f'panel_mirror_{ds}.json'):
        for r in trial.di.read(HERE/'dialogs'/f"mirror-{ds}-{d['did']}.json"):
            a=r['arms']['compiled']
            if a['reason']!='compiled':continue
            p=trial.di.read(HERE/'requests'/(a['request']+'.json'))
            tail=p['response'].split('</think>')[-1]
            path=HERE.parents[2]/'data'/ds/'database'/r['db']/(r['db']+'.sqlite')
            fallback=snap_literals(structured_postprocess('SQL: '+_extract_sql(tail),str(path)),build_value_map(str(path)))
            ref=bykey[r['did'],r['tid']]['gold']
            score=lambda s:trial.labels(('train',ds,r['db'],s,ref))[1]['ts']
            cases.append(dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],explicit_fallback=bool(re.search(r'^\s*SQL:',tail,re.M|re.I)),
                         fallback=fallback,compiled=a['sql'],fallback_ts=score(fallback),compiled_ts=score(a['sql'])))
    res[ds]=dict(cases=cases,win=sum(c['compiled_ts'] and not c['fallback_ts'] for c in cases),loss=sum(c['fallback_ts'] and not c['compiled_ts'] for c in cases))
trial.di.write(HERE/'attribution.json',res)
