from devrows import *
def result(ds,db,s):
    try:
        c=con(ds,db).execute(s)
        rows=c.fetchall()
        return [len(rows),rows[:3]]
    except sqlite3.Error:return [-1,[]]
for ds in ['sparc','cosql']:
    panel=list(data(ds));ix={(z['did'],z['tid']):(y,z) for x,y,z in panel}
    changes=read(E/'e393_repair_contribution'/f'candidate_changes_{ds}.json')
    out=[]
    for m in changes:
        d,t,i=m['did'],m['tid'],m['slot'];y,z=ix[d,t]
        if i>=6 or m['before_labels']['ts'] or not m['after_labels']['ts'] or not y['labels']['witness']['ts']:continue
        if m['after']!=z['cands'][i]['sql'] or not y['coverage']['witness'][i]:continue
        b,a=[result(ds,z['db'],m[k]) for k in ['before','after']]
        if b[0]<=0 and a[0]>0:out.append(dict(m,key=d+'.'+str(t),before_rows=b,after_rows=a))
    (H/f'fixed_{ds}.json').write_text(json.dumps(out,indent=2))
    print(ds,'fixed',sorted(set(v['key'] for v in out)))
    if not (H/'probes.json').exists():continue
    eligible=[]
    for p in read(H/'probes.json'):
        if p['ds']!=ds:continue
        d,t=p['key'].split('.');t=int(t);y,z=ix[d,t]
        if not y['labels']['witness']['ts'] or y['sql']['witness']!=p['ch']:continue
        wrong=[m for m in p['mem'] if not y['coverage']['witness'][m['slot']] and p['different'][str(m['slot'])] and result(ds,z['db'],m['sql'])==result(ds,z['db'],p['ch'])]
        if not wrong:continue
        repaired=[m['slot'] for m in out if m['key']==p['key'] and m['slot'] in p['retain']]
        same=[m['key'] for m in out if m['did']==d]
        im=all(y1['labels']['witness']['ts'] for (d1,t1),(y1,z1) in ix.items() if d1==d)
        eligible.append((p['key'],repaired,same,im,z['q'][:35]))
    print(len(eligible),sorted(eligible,key=lambda a:(bool(a[1]),bool(a[2]),a[3]),reverse=True)[:8])
