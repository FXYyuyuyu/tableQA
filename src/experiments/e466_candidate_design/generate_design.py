from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,re,sys
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e438_rowset_generation'))
import generate as g
from mtsql.gen.paradigms import _extract_sql
BASE='Answer the last question in SQLite. Use the schema and the user conversation. Write INTENT: one short self-contained rendering of the last question, then SQL: the complete query. Do not add unrequested output columns.'
SCOPE='First write SCOPE: KEEP if the answer must be restricted to the previously selected population, RESET if it asks about a new or broader population, or UNKNOWN if undecidable. A previously mentioned type alone does not restrict membership. Then follow the requested INTENT and SQL format.'
def infer(ds,db,qs,ddl,arm,ident,folder=H):
    text=BASE+(' '+SCOPE if arm=='scope' and len(qs)>1 else '')
    msg=[dict(role='system',content=text),dict(role='user',content='Schema:\n'+ddl+'\nUser questions in chronological order:\n'+'\n'.join(f'{i+1}. {q}' for i,q in enumerate(qs)))]
    k,p=g.request('questions_sql',msg,512,8017+int(ident)%2,folder)
    raw=p['text'];m=re.search(r'(?im)^\s*SCOPE:\s*(KEEP|RESET|UNKNOWN)\b',raw)
    path=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    s=g.snap_literals(g.structured_postprocess('SQL: '+_extract_sql(raw),str(path)),g.build_value_map(str(path)))
    return dict(sql=s,request=k,scope=m.group(1).upper() if m else None)
def worker(ds,d,ddl):
    dst=H/'dialogs'/f"mirror-{ds}-{d['did']}.json"
    if dst.exists():return
    rows=[]
    for j,q in enumerate(d['qs']):
        arms={a:infer(ds,d['db'],d['qs'][:j+1],ddl,a,d['did']) for a in ('direct','scope')}
        rows.append(dict(did=d['did'],db=d['db'],tid=j,q=q,arms=arms))
    g.write(dst,rows)
def prompter(ds):
    cfg=g.RunConfig.from_yaml(str(g.ROOT/'src/runs'/g.RUNS[ds]/'config.yaml'));return g.make_prompter(cfg)
if __name__=='__main__':
    for sub in ('dialogs','requests'):(H/sub).mkdir(exist_ok=True)
    for ds in ('cosql','sparc'):
        source=list(map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()))
        seen={'game_1','program_share','loan_1','music_2','gymnast'};panel=[]
        for row in sorted(source,key=lambda r:g.digest(['e466',ds,r['did']])):
            db=row['db'];qs=[t['arms']['independent']['chains'][3]['question'] for t in row['turns']]
            if len(qs)>1 and db not in seen:
                seen.add(db);panel.append(dict(did=row['did'],db=db,qs=qs))
            if len(panel)==100:break
        g.write(H/f'panel_mirror_{ds}.json',panel)
        p=prompter(ds);ddls={d['db']:p._pm.get_db_prompt(p._args,d['db']) for d in panel}
        with ThreadPoolExecutor(26) as ex:list(ex.map(lambda d:worker(ds,d,ddls[d['db']]),panel))
        print(ds,len(panel),flush=True)
