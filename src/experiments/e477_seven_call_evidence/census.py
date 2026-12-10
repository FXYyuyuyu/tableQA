import json
from collections import Counter, defaultdict
from math import log2, sqrt

from e477_common import DATASETS, CORE, EXPS, HERE, execute, ranked_groups, read, wave_gate, write
from e477_components import plan, population


def metric(ds,rows,arm):
    joint=[[] for _ in range(7)]
    changes=Counter()
    entropy=effective=0
    for src,row in rows:
        sqls=[s['pred_sql'] for s in src['arms'][arm]['chains']]
        flags=row['arms'][arm]['slots']
        for j,ok in enumerate(flags):
            joint[j].append(not ok)
        groups=ranked_groups(ds,row['db'],sqls,range(7))
        # Each error or resource-limit outcome is a separate non-voting outcome.
        sizes=[len(g) for g in groups]
        sizes += [1]*(7-sum(sizes))
        p=[s/7 for s in sizes]
        entropy+=-sum(v*log2(v) for v in p)
        effective+=1/sum(v*v for v in p)
        changes['all_wrong']+=not any(flags)
        for j,i in enumerate(sqls):
            s=execute(ds,row['db'],i)[1]
            for k in range(j):
                changes['wrong_pairs']+=not (flags[j] or flags[k])
                changes['same_execution_wrong_pairs']+=not(flags[j] or flags[k]) and s is not None and s==execute(ds,row['db'],sqls[k])[1]
    phis=[]
    for j,x in enumerate(joint):
        for y in joint[:j]:
            a,b=sum(x)/len(x),sum(y)/len(y)
            den=sqrt(a*(1-a)*b*(1-b))
            if den:
                phis.append((sum(u and v for u,v in zip(x,y))/len(x)-a*b)/den)
    return dict(**changes,entropy=entropy/len(rows),effective_clusters=effective/len(rows),
                average_error_phi=sum(phis)/len(phis),chains_pairs=len(rows)*21)


def dev(ds):
    source=EXPS/'e396_dev_history'/ds
    paired=read(EXPS/'e429_final_system'/f'paired_{ds}.json')
    da=defaultdict(list)
    for r in paired:
        da[r['did']].append(r)
    follow,all_rows=[],[]
    gates=defaultdict(Counter)
    for did,rows in da.items():
        trace=read(source/f'{did}.json')
        for src,r in zip(trace['turns'],rows):
            src['arms']['shared']=src['arms']['shared_all']
            all_rows.append((src,r))
            sqls=[s['pred_sql'] for s in src['arms']['independent']['chains']]
            if not r['tid']:
                continue
            follow.append((src,r))
            gate,groups=wave_gate(ds,r['db'],sqls)
            flags=r['arms']['independent']['slots']
            c=gates[gate]
            c['followups']+=1
            c['covered7']+=any(flags)
            c['covered5']+=any(flags[k] for k in CORE)
            c['error_selected']+=not r['arms']['independent']['final']['ts']
            c['missed_covered']+=not r['arms']['independent']['final']['ts'] and any(flags)
            c['missed_covered_in_top2']+=not r['arms']['independent']['final']['ts'] and any(flags[k] for g in groups[:2] for k in g)
            c['one_miss_covered']+=not r['arms']['independent']['final']['ts'] and any(flags) and sum(not v['arms']['independent']['final']['ts'] for v in rows)==1
            c['one_miss_uncovered']+=not r['arms']['independent']['final']['ts'] and not any(flags) and sum(not v['arms']['independent']['final']['ts'] for v in rows)==1
    return dict(followups=len(follow),gates=gates,**{a:metric(ds,follow,a) for a in ('independent','shared')})


def train(ds):
    rows=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    cal=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
    totals=Counter()
    triggers={}
    for i,(r,c) in enumerate(zip(rows,cal)):
        assert (r['did'],r['tid'])==(c['did'],c['tid'])
        sqls=c['sqls']
        gate,groups=wave_gate(ds,r['db'],sqls)
        if r['tid']:
            totals['followups']+=1
            totals['wave_'+gate]+=1
        if i+1==len(rows) or rows[i+1]['did']!=r['did']:
            continue
        totals['transitions']+=1
        proposals=plan(ds,r['db'],sqls)
        if proposals:
            triggers[f"{r['did']}:{r['tid']+1}"]=proposals
        for a in proposals.values():
            totals[a['op']]+=1
    write(HERE/f'train_routes_{ds}.json',triggers)
    return totals


if __name__=='__main__':
    for ds in DATASETS:
        write(HERE/f'census_{ds}.json',dict(train=train(ds),dev=dev(ds)))
        print('DONE',ds,flush=True)
