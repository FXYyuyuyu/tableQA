"""Give native P7 the verified literal candidates, then the independent execution witness."""
from probe import H,X,ROOT,read,write,material,sys,defaultdict
import hashlib,json
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
ds=sys.argv[1]
sys.path.insert(0,str(next(X.glob('e482_*'))))
from empty482 import G,commit,configure,native,setup_slots
from common482 import chains,snapshots
def panel(ds,split,cal):
    cases=[]
    for e in read(H/f'{split}_{ds}.json')['events']:
        if len(e['prior'])!=2:continue
        opts=defaultdict(list)
        for c in e['cards']:opts[c['phrase']].append(c)
        facts=[];witness=[]
        for term,cc in opts.items():
            if len(cc)>4:continue
            for c in cc:
                f=tuple(c['f'])
                verified=[k for k in c['voters'] if k<6 and material(ds,e['db'],cal[e['i']]['sqls'][k],f)]
                facts.append(dict(phrase=term,possible_binding=f))
                if verified and (len(verified)<6 or len(cc)>1 or any(p['different'] for p in c['prior'])):
                    witness.append(dict(binding=f,effect='Removing this equality changed the output of another current candidate on this database.',prior_key_counts=c['prior']))
        if not witness or len(facts)>8:continue
        cases.append(dict(i=e['i'],did=e['did'],tid=e['tid'],db=e['db'],facts=facts,witness=witness))
    cases.sort(key=lambda r:hashlib.sha256(f"495/{ds}/{r['did']}/{r['tid']}".encode()).digest())
    return cases
def main():
    split='dev' if '--dev' in sys.argv else 'train'
    if split=='dev':
        cal=read(H/f'dev_sql_{ds}.json')
    else:cal=read(next(X.glob('e448*/calibration_'+ds+'.json')))
    tag=ds if split=='train' else 'dev_'+ds
    eligible=panel(ds,split,cal);rows=eligible[:24] if split=='train' else eligible
    ids={r['did'] for r in rows}
    if split=='train':
        traces={d['did']:[chains(x)[6] for x in d['turns']] for d in snapshots(ds) if d['did'] in ids}
    else:
        run=read(next(X.glob('e394*/audit_report.json')))['datasets'][ds]['runs'][6]['run']
        traces=defaultdict(list)
        with (ROOT/'src'/'runs'/run/'traces.jsonl').open() as stream:
            for tr in map(json.loads,stream):
                if str(tr['dialog_id']) in ids:traces[str(tr['dialog_id'])].append(tr)
        for rr in traces.values():rr.sort(key=lambda tr:tr['turn_id'])
    
    write(H/f'eligible_{tag}.json',eligible)
    tok,cfgs,prompts=setup_slots(ds,[6]);cfg=cfgs[6];native.HERE=H
    folder=H/'requests'/ds;folder.mkdir(parents=True,exist_ok=True)
    (H/'requests'/'p7'/ds).mkdir(parents=True,exist_ok=True)
    clients=[OpenAI(base_url=f'http://127.0.0.1:{port}/v1',api_key='EMPTY',timeout=600,max_retries=2) for port in (8017,8018)]
    def work(r):
        did,t,db=r['did'],r['tid'],r['db'];tr=traces[did][:t+1];assert len(tr)==t+1 and tr[-1]['question']==cal[r['i']].get('q',tr[-1]['question'])
        dialog=dict(database_id=db,interaction=[dict(utterance=x['question'],query='') for x in tr])
        note='Database lookup for newly mentioned words. These are possible bindings; use the requested scope and output. '+json.dumps(r['facts'])
        extra=' Independent execution check; it does not establish which interpretation the user intended. '+json.dumps(r['witness'])
        r['requests']={}
        for a,hint in [('blind',''),('first',note),('both',note+extra)]:
            state=G.DialogueState(dialog_id=did,db_id=db,commits=[commit(x) for x in tr[:-1]])
            configure(cfg,db);client=native.SingleCall(clients[int(did)%2],tok,cfg,hint,'p7/'+ds)
            G._run_turn(cfg,client,prompts[6],state,int(did),dialog,t)
            key='p7_'+client.key;write(folder/(key+'.json'),dict(sql=state.commits[-1].pred_sql))
            r['requests'][a]=key
    try:
        with ThreadPoolExecutor(12) as pool:list(pool.map(work,rows))
    finally:
        for client in clients:client.close()
    write(H/f'panel_{tag}_native.json',dict(eligible=len(eligible),rows=rows))
if __name__=='__main__':main()
