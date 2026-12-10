"""Summarize paired test-suite accuracy; positive and negative flips are separate."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CATS=('source','filters','projection','order')
def read(path):
    return json.loads(path.read_text())


def pair(v):
    return [sum(a>b for a,b in v),sum(b>a for a,b in v)]


def compare(rows,a,b,field='ts'):
    return pair([(r[field][a],r[field][b]) for r in rows])


def effects(rows,a,b):
    ds=defaultdict(list)
    by_db=defaultdict(list)
    for r in rows:
        ds[r['did']].append(r)
        by_db[r['db']].append(r)
    im=lambda dialog,arm:all(x['ts'][arm] for x in dialog)
    dialogs=list(ds.values())
    imwl=pair([(im(d,a),im(d,b)) for d in dialogs])
    cluster=[]
    for group in by_db.values():
        dids={r['did'] for r in group}
        cluster.append([sum(int(r['ts'][a])-r['ts'][b] for r in group),len(group),
                        sum(int(im(ds[k],a))-im(ds[k],b) for k in dids),len(dids)])
    mat=np.array(cluster)
    sample=np.random.default_rng(491).integers(len(mat),size=(4000,len(mat)))
    summed=mat[sample].sum(1)
    ci=[np.quantile(100*summed[:,i]/summed[:,i+1],[.025,.975]).tolist() for i in (0,2)]
    return dict(qm=compare(rows,a,b),im=imwl,gate=compare([r for r in rows if r['gate']],a,b),ci=ci)


def analyze(ds):
    rows=read(HERE/f'paired_{ds}.json')
    closed=read(HERE/f'closed_{ds}.json')
    old_db={r['db'] for r in read(HERE.parent/'e490_semantic_allocation'/f'plan_{ds}.json')['rows']}
    for a in ('public','facts'):
        for r,v in zip(rows,closed[a]['rows']):
            assert (r['did'],r['tid'])==(v['did'],v['tid'])
            r['ts']['closed_'+a]=v['ts']
    follow=[r for r in rows if r['tid']]; gate=[r for r in rows if r['gate']]
    panel=[r for r in rows if r['panel']]
    slots={}
    for group,subset in [('all',rows),('first',[r for r in rows if not r['tid']]),('follow',follow),('gate',gate),
                         ('old_db', [r for r in follow if r['db'] in old_db]),('other_db',[r for r in follow if r['db'] not in old_db])]:
        slots[group]=dict(n=len(subset),correct={a:sum(r['aux'][a] for r in subset) for a in ('direct','public','facts')},
            facts_public=compare(subset,'facts','public','aux'),new={a:sum(r['aux'][a] and not any(r['old']) for r in subset) for a in ('direct','public','facts')})
        dbs=defaultdict(list)
        for row in subset:dbs[row['db']].append(row)
        stats=np.array([[sum(int(r['aux']['facts'])-r['aux']['public'] for r in g),len(g)] for g in dbs.values()])
        boot=stats[np.random.default_rng(491).integers(len(stats),size=(4000,len(stats)))].sum(1)
        slots[group]['fact_ci_pp']=np.quantile(100*boot[:,0]/boot[:,1],[.025,.975]).tolist()
    pairs=[(a,'archive') for a in ('direct','direct_all','public','facts','closed_public','closed_facts','swap_direct','swap_facts','agree_public','agree_facts','both')]
    pairs.extend([('direct','closed_public'),('direct','closed_facts'),('closed_facts','closed_public'),('facts','public'),('agree_facts','agree_public'),('both','facts')])
    comparisons={a+'-'+b:effects(rows,a,b) for a,b in pairs}
    other=[r for r in rows if r['db'] not in old_db]
    outside={a+'-'+b:effects(other,a,b) for a,b in [('direct','archive'),('direct_all','archive'),('closed_facts','closed_public')]}
    panel_results={}
    for cat in CATS:
        vals={}
        for base in ('facts','own_'+cat):
            vals[base]=dict(slot=compare(panel,cat,base,'aux'),submit=compare(panel,cat,base),
                 full=effects(rows,cat,base),cases=[(r['did'],r['tid']+1,r['db']) for r in rows if r['ts'][cat]!=r['ts'][base]])
        panel_results[cat]=vals
    flips=[r for r in gate if r['aux']['facts'] and not r['aux']['public']]
    landing=dict(improved=len(flips),already=sum(r['ts']['public'] for r in flips),
             harvested=sum(not r['ts']['public'] and r['ts']['facts'] for r in flips),
             missed=sum(not r['ts']['public'] and not r['ts']['facts'] for r in flips))
    ids={r['did'] for r in rows}
    harvest={}
    for arm in ('direct','direct_all','public','facts','swap_direct','swap_facts','both'):
        added=arm.removeprefix('swap_').removesuffix('_all')
        gains=[]
        lost=[]
        pool_changes=[]
        for r in rows:
            enabled=r['gate'] or arm=='direct_all'
            original=any(r['old'])
            preserved=any(v for j,v in enumerate(r['old']) if j!=3) if enabled and arm.startswith('swap_') else original
            extra=any(r['aux'][n] for n in (('direct','facts') if added=='both' else (added,))) if enabled else False
            pool_changes.append((preserved or extra,original))
            if r['ts'][arm]!=r['ts']['archive']:
                record=dict(did=r['did'],turn=r['tid']+1,db=r['db'],original_pool_covered=original,aux_correct=extra)
                (gains if r['ts'][arm] else lost).append(record)
        harvest[arm]=dict(coverage=pair(pool_changes),wins=gains,losses=lost)
    out=dict(outside_e490_dbs=outside,harvest=harvest,slots=slots,dialogues=len(ids),trigger=len(gate),panel=len(panel),comparisons=comparisons,
             panel_results=panel_results,landing=landing,closed_recomputed={a:len(v['recomputed']) for a,v in closed.items()},
             correct={a:sum(r['ts'][a] for r in rows) for a in ('archive','closed_public','closed_facts')})
    (HERE/f'report_{ds}.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    for ds in ('sparc','cosql'):analyze(ds)
