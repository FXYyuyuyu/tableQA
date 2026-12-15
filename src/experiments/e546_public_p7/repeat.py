"""Resolve repeated gap-one reads with prior submissions specific to each policy."""
from run import *
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor

def repeat(ds,n):
    previous=H/('eval' if n==2 else 'eval2')
    plan=g.read(H/f'plan_dev_{ds}.json')
    targets={did:[int(t) for t,v in p['sites'].items() if v['size'][0]>v['size'][1]] for did,p in plan.items()}
    targets={did:L for did,L in targets.items() if len(L)>=n}
    src=H if n==2 else H/'pass2'
    dst=H/f'pass{n}'
    folder=dst/'dev'/ds
    folder.mkdir(parents=True,exist_ok=True)
    g.write(dst/f'plan_dev_{ds}.json',plan)
    for did in plan:
        if did in targets:continue
        record=g.read(src/'dev'/ds/f'{did}.json')
        if n==2:
            for item in record['turns']:
                for suf in ['direct','endorsed']:
                    item['arms']['gap_public_'+suf]=item['arms']['gap_public']
        g.write(folder/f'{did}.json',record)
    if not targets:return
    prev={(x['did'],x['tid']):x['sql'] for x in g.read(previous/f'paired_dev_{ds}.json')}
    g.native.HERE=H
    tok,cfg,prompt=g.setup(ds,'dev')
    clients=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=500) for p in (8017,8018)]
    def work(d):
        did,db=d['did'],d['db']
        record=g.read(src/'dev'/ds/f'{did}.json')
        tr=[g.chains(t) for t in d['turns']]
        qs=[s[0]['question'] for s in tr]
        conv=dict(database_id=db,interaction=[dict(utterance=q,query='') for q in qs])
        sites=targets[did][:n]
        for name in ('gap_horizontal','gap_public','gap_public_direct','gap_public_endorsed'):
            state=g.G.DialogueState(dialog_id=did,db_id=db,commits=[g.commit(s[6]) for s in tr[:sites[0]]])
            for item in record['turns']:
                t=item['tid']
                if t<sites[0]:
                    item['arms'][name]=item['arms']['gap_public']
                    continue
                hint=''
                source=name if n>2 or not name.startswith('gap_public') else 'gap_public'
                if t<sites[-1]:
                    hint=item['arms'][source]['hint']
                elif t in sites:
                    opts=plan[did]['sites'][str(t)]['options']
                    hint=messages(ds,did,db,t,opts,qs,prev[did,t-1][name])[name.split('_')[1]]
                c=g.native.SingleCall(clients[int(did)%2],tok,cfg,hint,ds)
                g.configure(cfg,db)
                trace=g.G._run_turn(cfg,c,prompt,state,int(did),conv,t)
                if t<sites[-1]:
                    assert c.key==item['arms'][source]['request'],(did,t,name,c.key,item['arms'][source]['request'])
                item['arms'][name]=dict(sqls=g.sqls(tr[t])[:6]+[trace['pred_sql']],request=c.key,hint=hint,active=t in sites,has_message=bool(hint))
        g.write(folder/f'{did}.json',record)
    with ThreadPoolExecutor(12) as ex:list(ex.map(work,[d for d in official(ds) if d['did'] in targets]))

if __name__=='__main__':repeat(sys.argv[1],int(sys.argv[2]))
