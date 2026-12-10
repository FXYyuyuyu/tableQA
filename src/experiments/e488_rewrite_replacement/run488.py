"""Retire the P4 history at the first online dispute; allocate its budget to a temporary voter."""
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e484_ingredient_crossover'))
from run484 import INSTRUCTION, chains, field, groups, read, snapshots, waves, write
from common479 import last_request
from common480 import EXPS

CORE=(0,1,2,4,5,6)


def prepare(ds):
    repairs=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
    by_turn={(r['did'],r['tid']):r['sqls'] for r in repairs}
    assert len(by_turn)==len(repairs)
    plan={}
    for d in snapshots(ds):
        first=None
        rows=[]
        questions=[]
        for tid,t in enumerate(d['turns']):
            sqls=by_turn.pop((d['did'],tid))
            trace=chains(t)
            questions.append(last_request(trace[0]['question']))
            if not tid:
                continue
            # Only the six surviving slots are visible to this router.
            repaired=[s if k in CORE else None for k,s in enumerate(sqls)]
            ranked=groups(ds,d['db'],repaired,CORE)
            rewrite=field(trace[6],'SELF-CONTAINED')
            if (len(ranked)<2 or len(ranked[1])<2 or len(ranked[0])-len(ranked[1])>1
                    or 0 not in ranked[0]+ranked[1] or not rewrite or len(rewrite)>650
                    or re.search(r'```|\bSQL\s*:|\bSELECT\b.*\bFROM\b',rewrite,re.I)):
                continue
            if first is None:
                first=tid
            rows.append(dict(tid=tid,questions=list(questions),rewrite=rewrite,
                             gate=dict(receiver=3,source=ranked[1][0],opposition=ranked[0])))
        if first is not None:
            plan[d['did']]=dict(start=first,db=d['db'],rows=rows)
    assert not by_turn
    write(HERE/f'plan_{ds}.json',plan)
    print(ds,'switched',len(plan),'eligible',sum(len(x['rows']) for x in plan.values()),flush=True)
    return plan


def generate(ds,plan):
    out=HERE/'dialogs'
    out.mkdir(exist_ok=True)
    (HERE/'waves_requests'/ds).mkdir(parents=True,exist_ok=True)
    waves.HERE=HERE
    with httpx.Client(timeout=480,trust_env=False,transport=httpx.HTTPTransport(retries=2)) as client:
        def work(item):
            did,d=item
            dest=out/f'{ds}-{did}.json'
            if dest.exists():
                return
            turns=[]
            for r in d['rows']:
                ctx=dict(schema=waves.ddl(ds,d['db']),questions=r['questions'])
                arms={}
                for a in ('control','shared'):
                    if a=='shared':
                        ctx['independent_notes']=dict(rewrite=r['rewrite'])
                    req,text=waves.request(client,ds,did,7,ctx,INSTRUCTION)
                    arms[a]=dict(sql=waves.parse_sql(text),request=req)
                turns.append(dict(tid=r['tid'],gate=r['gate'],arms=arms))
            write(dest,dict(did=did,turns=turns))
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(work,plan.items()))
    print(ds,'complete',flush=True)


if __name__=='__main__':
    ds=sys.argv[1]
    generate(ds,prepare(ds))
