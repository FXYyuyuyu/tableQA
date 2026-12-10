"""Reproduce the frozen train selector on the full histories of the panel."""
import hashlib
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT=Path(__file__).resolve().parent
SRC=OUT.parent/'e392_history_factorial'
CLOSED=sys.argv[1:]==['closed']
sys.path.insert(0,str(SRC))
from evaluate_full import E,V
sys.path.insert(0,str(OUT))
from selection import scored
sys.path.insert(0,str(OUT.parent/'e396_dev_history'))
from audit_chapter import paired

def read(path):return json.loads(path.read_text())

def main(output=OUT,select_panel=None,closed=CLOSED,paired_control=False):
    datasets={}
    for ds,count in [('sparc',420),('cosql',600)]:
        ids=(select_panel(ds,count) if select_panel else
             sorted(range(count),key=lambda i:hashlib.sha256(f'e400|{ds}|{i}'.encode()).digest())[:96])
        ids=set(map(str,ids))
        meta=[dict(t,index=i) for i,t in enumerate(read(OUT.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')) if str(t['did']) in ids]
        orig={}
        with (SRC/f'dialogs_{ds}.jsonl').open() as fp:
            for d in map(json.loads,fp):
                if d['did'] in ids:
                    for t in d['turns']:orig[d['did'],t['tid']]=t['arms']['independent']['chains']
        ref={(str(t['did']),t['tid']):t for t in read(SRC/f'selected_{ds}_independent.json')}
        new={}
        for p in (output/ds).glob('*.json'):
            d=read(p); new[d['did'],d['slot'],d['arm']]=d
        assert len(new)==4*len(ids)
        trajectory_arms=('schema','control') if paired_control else ('schema',)
        for arm in trajectory_arms if closed else ():
            trajectories=list((output/('closed' if arm=='schema' else 'closed_control')/ds).glob('*.json'))
            assert len(trajectories)==2*len(ids)
            for path in trajectories:
                traj=read(path);did=traj['did'];k=traj['slot']
                assert did in ids and k in (2,6)
                assert new[did,k,arm]['sql']==traj['turns'][0]['sql']
                assert len(traj['turns'])==sum(str(t['did'])==did for t in meta)
                for j,tr in enumerate(traj['turns'][1:],1):
                    new[did,k,j,arm]=tr
        datasets[ds]=meta,orig,ref,new
    cache=pickle.loads((SRC/'candidate_cache.pkl').read_bytes())
    em=pickle.loads((SRC/'em_cache.pkl').read_bytes())
    jobs=set()
    for ds,(meta,orig,ref,new) in datasets.items():
        for t in meta:
            for k in (2,6):
                if t['tid']:
                    for arm in ('schema','control'):
                        key=str(t['did']),k,t['tid'],arm
                        if key in new:jobs.add((ds,new[key]['sql'],t['gold'],t['db']))
                    continue
                for arm in ('control','schema'):
                    d=new[str(t['did']),k,arm]
                    assert (d['q'],d['db'])==(t['q'],t['db'])
                    jobs.add((ds,d['sql'],t['gold'],t['db']))
    with ProcessPoolExecutor(6,initializer=E.B.init_worker) as pool:
        cache.update(pool.map(E.job_worker,sorted(jobs-cache.keys())))
        assert all(not cache[j]['error'] for j in jobs)
        ej={(cache[j]['value']['sql'],j[2],j[3]) for j in jobs}
        em.update(pool.map(V.em_worker,sorted(ej-em.keys())))
        assert all(not em[j]['error'] for j in ej)
    ns=E.load_frozen();report={}
    for ds,(meta,orig,ref,new) in datasets.items():
        S=ns[ds]['S']; seq=[dict(did=str(t['did']),tid=t['tid'],db=t['db']) for t in meta]
        for arm in ('archive','control','schema'):
            table=[]
            for t,row in zip(meta,seq):
                key=row['did'],t['tid'];cands=[]
                for k,c in enumerate(orig[key]):
                    raw=c['pred_sql']
                    if not t['tid'] and k in (2,6) and arm!='archive':raw=new[key[0],k,arm]['sql']
                    trajectory_key=key[0],k,t['tid'],arm
                    if trajectory_key in new:raw=new[trajectory_key]['sql']
                    packet=cache[ds,raw,t['gold'],t['db']]['value'];sql=packet['sql']
                    for s,e in packet['executions'].items():S._E[t['db'],s]=e
                    lab=dict(packet['labels'][sql]['normal'],em=em[sql,t['gold'],t['db']]['value'])
                    cands.append(dict(slot=k,raw=raw,sql=sql,r4=packet['r4'],labels=lab,ok=lab['ts']))
                table.append(dict(t,cands=cands))
                row[arm+'_slots']=[c['ok'] for c in cands]
            S.set_ctx(table); selector=V.C.Selector(S)
            for t,row in zip(table,seq):
                selector.index=t['index']
                chosen=selector.choose(t)
                if arm=='archive':
                    prior=ref[row['did'],t['tid']]
                    assert (chosen['sql'],chosen['labels'])==(prior['sql'],prior['labels'])
                row[arm]=chosen['labels'];row[arm+'_winner']=chosen['sql']
        first=[r for r in seq if r['tid']==0]
        report[ds]=dict(panel=len(first),turns=len(seq),comparisons={},first_correct={},covered={},slot_correct={})
        for arm in ('control','schema','archive'):
            report[ds]['first_correct'][arm]=sum(r[arm]['ts'] for r in first)
            report[ds]['covered'][arm]=sum(any(r[arm+'_slots']) for r in first)
            report[ds]['slot_correct'][arm]=[sum(r[arm+'_slots'][k] for r in first) for k in (2,6)]
        for a,b in [('schema','control'),('control','archive'),('schema','archive')]:
            report[ds]['comparisons'][a+'_'+b]=dict(first=scored(first,a,b),replay=scored(seq,a,b))
        def intervals(records):
            rows=[dict(did=r['did'],db=r['db'],arms={
                arm:dict(slots=r[arm+'_slots'],support=sum(r[arm+'_slots']),final=r[arm])
                for arm in ('schema','control')}) for r in records]
            return paired(rows,'schema','control')['intervals']
        report[ds]['paired_95']=dict(first=intervals(first),replay=intervals(seq))
        (output/f"{'closed_' if closed else ''}panel_{ds}.json").write_text(json.dumps(seq))
        print(ds,report[ds]['first_correct'],report[ds]['covered'],flush=True)
    (output/('closed_report.json' if closed else 'first_report.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
