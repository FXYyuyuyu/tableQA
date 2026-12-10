from confirm import *
def audit(ds):
    runs=read(next(X.glob('e394*/audit_report.json')))['datasets'][ds]['runs'][:7]
    traces=[]
    for item in runs:
        path=ROOT/'src'/'runs'/item['run']/'traces.jsonl'
        with path.open() as f:
            traces.append({(str(r['dialog_id']),r['turn_id']):(r['db_id'],r['question'],r['response']) for r in map(json.loads,f)})
    stats=Counter();cases=[]
    for r,_ in dev_rows(ds):
        if not r['tid']:continue
        evidence=[]
        for rows in traces:
            db,q,s=rows[r['did'],r['tid']]
            assert (db,q)==(r['db'],r['q'])
            evidence.append(s or '')
        c,_=assess(ds,r,evidence)
        if c.get('covered_wrong'):
            stats.update({k:v for k,v in c.items() if not k.endswith('decisions')})
            if c.get('concrete_top2'):cases.append([r['did'],r['tid'],r['db'],c])
    write(H/f'audit_dev_{ds}.json',dict(counts=stats,cases=cases))
if __name__=='__main__':audit(sys.argv[1])
