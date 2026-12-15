from run import *
def minimal(ds):
    data=official(ds)
    prev={(x['did'],x['tid']):x['sql'] for x in g.read(E/'e422_observed_exclusion'/f'paired_dev_{ds}.json')}
    plan=g.read(H/f'plan_dev_{ds}.json')
    folder=H/'minimal'/'dev'/ds
    folder.mkdir(parents=True,exist_ok=True)
    g.write(H/'minimal'/f'plan_dev_{ds}.json',plan)
    g.native.HERE=H
    tok,cfg,prompt=g.setup(ds,'dev')
    clients=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',timeout=500) for p in (8017,8018)]
    def work(d):
        did,db=d['did'],d['db']
        if did not in plan or (folder/f'{did}.json').exists():return
        record=g.read(H/'dev'/ds/f'{did}.json')
        tr=[g.chains(t) for t in d['turns']]
        qs=[s[0]['question'] for s in tr]
        conv=dict(database_id=db,interaction=[dict(utterance=q,query='') for q in qs])
        state=None
        for item in record['turns']:
            t=item['tid']
            ref=item['arms']['strong_old']
            hint=''
            if ref['active']:
                state=g.G.DialogueState(dialog_id=did,db_id=db,commits=[g.commit(s[6]) for s in tr[:t]])
                head,body=ref['hint'].rsplit('\n',1)
                hint=head+'\n'+json.dumps(dict(json.loads(body),previous_system_submission=prev[did,t-1]),ensure_ascii=False)
            if state is None:
                item['arms']['strong_minimal']=ref
                continue
            c=g.native.SingleCall(clients[int(did)%2],tok,cfg,hint,ds)
            g.configure(cfg,db)
            trace=g.G._run_turn(cfg,c,prompt,state,int(did),conv,t)
            item['arms']['strong_minimal']=dict(sqls=g.sqls(tr[t])[:6]+[trace['pred_sql']],request=c.key,hint=hint,active=bool(hint),has_message=bool(hint))
        g.write(folder/f'{did}.json',record)
    with ThreadPoolExecutor(15) as ex:list(ex.map(work,data))
if __name__=='__main__':minimal(sys.argv[1])
