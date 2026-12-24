from devrows import *
out=[]
for ds,d,t,desc in [('cosql','160',1,'PAC'),('sparc','160',2,'repair'),('cosql','39',1,'failure'),('sparc','200',3,'PAC-extra')]:
    calls=read(E/'e548b_public_context'/f'calls3_{ds}.json')
    sites=read(E/'e552_scale'/f'sites_8_{ds}.json')
    allrows=[(y,z) for x,y,z in data(ds) if z['did']==d];y,z=allrows[t];key=f'{d}.{t}'
    item=dict(case=desc,dataset=ds,db_id=z['db'],did=d,turn=t+1,dialogue=[v['q'] for _,v in allrows],previous=allrows[t-1][0]['sql']['witness'],six=y['sql']['six'],submitted=y['sql']['witness'],gold=z['gold'],TS_by_slot=y['coverage']['witness'],six_turns=[x['labels']['six']['ts'] for x,_ in allrows],press_turns=[x['labels']['witness']['ts'] for x,_ in allrows],candidates=[c['sql'] for c in z['cands'][:6]])
    if key in calls:
        w=calls[key]['witness'];assert w['previous']==item['previous']
        item.update(sites[key],evidence=json.loads(w['hint'].split('\n',1)[1]),PAC=w['response'])
    if desc=='repair':
        item.update(changes=[m for m in read(H/'fixed_sparc.json') if m['key']==key])
        if (H/'probes.json').exists():
            item.update(probe=next(p for p in read(H/'probes.json') if p['key']==key and p['ds']==ds))
            assert item['probe']['ch']==item['submitted']
    out.append(item)
    print(desc,item['six_turns'],item['press_turns'],item.get('sizes'),item.get('probe',{}).get('different'))
(H/'cases.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
