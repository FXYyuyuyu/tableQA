from pathlib import Path
import json,re,sys
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e438_rowset_generation'))
import generate as g
CUE=re.compile(r"\b(those|these|their|them|its|also|as well|for each of|what about|how about)\b",re.I)
STOP={'the','of','a','and','is','in','to','for','all'}
def tokens(s):
    words=re.findall('[a-z0-9]+',re.sub(r'([a-z])([A-Z])',r'\1 \2',s).lower())
    return set(w[:-3]+'y' if w.endswith('ies') else w[:-1] if w.endswith('s') and len(w)>3 and not w.endswith('ss') else w for w in words)-STOP
def facts(q,entry,names):
    if not CUE.search(q) or entry['status']!='ok':return []
    out=entry['columns']
    if not 1<=len(out)<=3 or any(c.lower() not in names for c in out):return []
    seen=set().union(*(tokens(c) for c in out));user=tokens(q)
    if any(words and words<=user and words-seen for words in names.values()):return out
    return []
NOTE='Resolve which prior entities the user refers to. Decide from the conversation whether they want only the new attribute or the earlier identifying field as well. Do not automatically retain an output column.'
def run(ds,d,rows,cfg,pp,tok):
    dst=H/'dialogs'/f"mirror-{ds}-{d['did']}.json"
    if dst.exists():return
    states={a:g.DialogueState(d['did'],d['db']) for a in ('plain','reminder','fields')}
    dbpath=g.ROOT/'data'/ds/'database'/d['db']/(d['db']+'.sqlite');out=[];started=False
    for j,(q,labels) in enumerate(zip(d['qs'],d['facts'])):
        started=started or bool(labels);arms={}
        for arm,state in states.items():
            if not started:
                tr=rows['turns'][j]['arms']['independent']['chains'][2];s=tr['pred_sql'];state.commit(j,q,s,tr['response'])
            else:
                note=NOTE if labels and arm!='plain' else ''
                if labels and arm=='fields':note+=' On the preceding turn P1 returned these column labels on this database: '+json.dumps(labels)+'.'
                state._fb_note=note+'\n' if note else ''
                client=g.P3Client(tok,8017+int(d['did'])%2,lambda k,m,b,p:g.request(k,m,b,p,H))
                answer=g.edit(cfg,client,pp,state,d['db'],q,None)
                s=g.snap_literals(g.structured_postprocess(answer,str(dbpath)),g.build_value_map(str(dbpath)))
                state.commit(j,q,s,s)
            arms[arm]=dict(sql=s)
        out.append(dict(did=d['did'],db=d['db'],tid=j,q=q,arms=arms))
    g.write(dst,out)
def main():
    for n in ('requests','dialogs'):(H/n).mkdir(exist_ok=True)
    excluded={d['db'] for ds in g.RUNS for d in g.read(E/'e459_readonly_history'/f'panel_mirror_{ds}.json')}
    tok=g.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in g.RUNS:
        cfg=g.RunConfig.from_yaml(str(g.ROOT/'src/runs'/g.RUNS[ds]/'config.yaml'));pp=g.make_prompter(cfg)
        meta={m['db_id']:{c.lower():tokens(c) for i,c in m['column_names_original'] if i>=0} for m in g.read(g.ROOT/'data'/ds/'tables.json')}
        archive={r['did']:r for r in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())};panel=[];eligible=[]
        for did,r in archive.items():
            db=r['db']
            if db in excluded and db!='gas_company':continue
            qs=[t['arms']['independent']['chains'][0]['question'] for t in r['turns']]
            flags=[[]]+[facts(q,r['turns'][j-1]['arms']['independent']['chains'][0]['exec'],meta[db]) for j,q in enumerate(qs) if j]
            eligible.append(dict(did=did,db=db,turns=len(qs)))
            if any(flags):panel.append(dict(did=did,db=db,qs=qs,facts=flags))
        g.write(H/f'panel_mirror_{ds}.json',panel);g.write(H/f'eligible_{ds}.json',eligible)
        with ThreadPoolExecutor(24) as pool:list(pool.map(lambda d:run(ds,d,archive[d['did']],cfg,pp,tok),panel))
        print(ds,len(panel),flush=True)
if __name__=='__main__':main()
