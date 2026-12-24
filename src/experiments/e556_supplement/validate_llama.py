from devrows import *
for p in sorted(H.glob('qllama_*/verified.json')):
    j=int(p.parent.name.split('_')[-1])
    for ds in ['sparc','cosql']:
        calls=read(H/f'calls_llama_{j}_{ds}.json')
        ids={k.split('.')[0] for k in calls}
        path=p.parent/f'paired_dev_{ds}.json'
        result=read(path)
        n=0
        for i,r in enumerate(result):
            if r['did'] not in ids:
                for f in ['sql','labels','coverage']:
                    if 'publlama' not in r[f]:
                        r[f]['publlama']=r[f]['sixllama'];n+=1
                    assert r[f]['publlama']==r[f]['sixllama']
            key=f"{r['did']}.{r['tid']}"
            assert len(r['coverage']['publlama'])==6+int(key in calls)
            assert r['coverage']['publlama'][:6]==r['coverage']['sixllama']
            if key in calls:
                assert (calls[key]['witness']['previous']!=result[i-1]['sql']['publlama'])==([ds,key] in read(p))
        if n:
            temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(result));temp.replace(path)
        print(ds,j,len(result),len(calls),n//3,sum(r['labels']['publlama']['ts'] for r in result))
