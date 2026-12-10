from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import json, sys
from relations import relations, expand, trigger
H = Path(__file__).resolve().parent
E = H.parent
sys.path.insert(0,str(E/'e438_rowset_generation'))
import generate as g
from mtsql.gen.paradigms import _extract_sql

def schema_map(meta):
    result = {t.lower(): (set(), []) for t in meta['table_names_original']}
    for i,(n,c) in enumerate(meta['column_names_original']):
        if n < 0: continue
        cols,keys = result[meta['table_names_original'][n].lower()]
        cols.add(c.lower())
        if i in meta['primary_keys']: keys.append(c)
    return result

def generate(ds,d,record,schema,cfg,pp,tok):
    dst = H/'dialogs'/f"mirror-{ds}-{d['did']}.json"
    if dst.exists(): return
    db=d['db']; did=d['did']
    path=g.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    states={a:g.DialogueState(did,db) for a in ('plain','closed')}
    out=[]
    for j,q in enumerate(d['qs']):
        arms={}
        for arm in ('plain','local','closed'):
            state=states['closed' if arm=='closed' else 'plain']
            refs={}; used=[]; requests=[]
            if j<d['first']:
                tr=record['turns'][j]['arms']['independent']['chains'][2]
                s=tr['pred_sql']
            else:
                if arm!='plain' and trigger(q,d['qs'][j-1]):
                    refs=relations(state.commits[-1].pred_sql,schema)
                note=''
                if refs:
                    tables='; '.join(f'{name}(ref_value) contains {desc}' for name,(desc,_) in refs.items())
                    note=('Optional SQLite relations from your previous filtered query: '+tables+'. '
                          'For the same entities, use membership of their keys. For all entities sharing earlier displayed values, use membership of those values. '
                          'Use WHERE ... IN (SELECT ref_value FROM the appropriate relation) when needed. You may write a direct query.\n')
                state._fb_note=note
                client=g.P3Client(tok,8017+int(did)%2,lambda k,m,b,p:g.request(k,m,b,p,H))
                answer=g.edit(cfg,client,pp,state,db,q,None)
                intermediate,used=expand(_extract_sql(answer),refs)
                formatted='SQL: '+intermediate if used else answer
                s=g.snap_literals(g.structured_postprocess(formatted,str(path)),g.build_value_map(str(path)))
                requests=client.ids
            arms[arm]=dict(sql=s,offered=list(refs),used=used,requests=requests)
        for arm,state in states.items():
            s=arms[arm]['sql'];state.commit(j,q,s,s)
        out.append(dict(did=did,tid=j,db=db,q=q,arms=arms))
    g.write(dst,out)

def main():
    for sub in ('requests','dialogs'): (H/sub).mkdir(exist_ok=True)
    tok=g.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in ('cosql','sparc'):
        cfg=g.RunConfig.from_yaml(str(g.ROOT/'src/runs'/g.RUNS[ds]/'config.yaml'))
        assert cfg.model=='Qwen3-8B' and not cfg.think
        pp=g.make_prompter(cfg)
        schemas={m['db_id']:schema_map(m) for m in g.read(g.ROOT/'data'/ds/'tables.json')}
        archive={r['did']:r for r in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        panel=[];seen=Counter()
        for did in sorted(archive,key=lambda i:g.digest(['e462',ds,i])):
            row=archive[did];db=row['db']
            if db in ('gymnast','music_2') or seen[db]>=2: continue
            chain=[t['arms']['independent']['chains'][2] for t in row['turns']]
            qs=[c['question'] for c in chain]
            first=next((j for j in range(1,len(qs)) if trigger(qs[j],qs[j-1]) and relations(chain[j-1]['pred_sql'],schemas[db])),None)
            if first is not None:
                panel.append(dict(did=did,db=db,qs=qs,first=first));seen[db]+=1
            if len(panel)==120:break
        g.write(H/f'panel_mirror_{ds}.json',panel)
        print(ds,len(panel),len(seen),flush=True)
        with ThreadPoolExecutor(20) as pool:
            list(pool.map(lambda d:generate(ds,d,archive[d['did']],schemas[d['db']],cfg,pp,tok),panel))
if __name__=='__main__':main()
