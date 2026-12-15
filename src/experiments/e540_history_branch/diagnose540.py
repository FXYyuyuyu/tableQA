"""Separate first-step branch corrections, portfolio effects, and later IM losses."""
from collections import Counter,defaultdict
import json

from plan540 import HERE,read,execute

def run(ds,panel):
    path=HERE/f'{panel}_scores'/f'rows_{ds}.json'
    plans=read(HERE/f'frozen_{ds}.json')[panel]
    groups=defaultdict(list)
    for r in read(path):
        groups[r['did']].append(r)
    stats=Counter()
    events=[]
    for d,rs in groups.items():
        edge=plans[d]['edge']
        if not edge:continue
        t=edge['tid']
        first=rs[t]
        sqls={a:first['arms'][a]['slots'][-1] for a in ('B','C','D')}
        first_paid={a:first['arms'][a]['label']['ts'] for a in ('A','B','C','D')}
        first_received={a:first['arms'][a]['ok'][-1] for a in ('B','C','D')}
        first_portfolio={a:any(first['arms'][a]['ok']) for a in ('A','B','C','D')}
        all_correct={a:all(r['arms'][a]['label']['ts'] for r in rs) for a in ('A','B','C','D')}
        sign=lambda a,b:int(a)-int(b)
        gain=sign(first_received['C'],first_received['B'])
        if gain:
            role='gain' if gain==1 else 'loss'
            stats[f'{role}_first_received']+=1
            stats[f'{role}_A_already_correct']+=first_paid['A']
            stats[f'{role}_first_paid_same_direction']+=sign(first_paid['C'],first_paid['B'])==gain
            stats[f'{role}_portfolio_same_direction']+=sign(first_portfolio['C'],first_portfolio['B'])==gain
            stats[f'{role}_prior_prefix_already_wrong']+=not all(r['arms']['A']['label']['ts'] for r in rs[:t])
            stats[f'{role}_whole_dialogue_same_direction']+=sign(all_correct['C'],all_correct['B'])==gain
        diffs=[]
        for r in rs:
            groups_now={a:r['arms'][a]['label']['ts'] for a in ('A','B','C','D')}
            if len(set(groups_now.values()))>1:
                diffs.append(dict(turn=r['tid'],question=r['q'],paid=groups_now,
                                  has_solution={a:any(r['arms'][a]['ok']) for a in ('A','B','C','D')}))
        if diffs or gain:
            signatures=[execute(ds,first['db'],s)[1] for s in first['arms']['A']['slots']]
            signature=execute(ds,first['db'],sqls['C'])[1]
            event=dict(did=d,db=first['db'],first=t,question=first['q'],donor=edge['donor']+1,
                       source_delta=edge['source_differences'],first_branch_sql=sqls,
                       first_C_agreeing_native_slots=sum(x==signature and signature is not None for x in signatures),
                       receiver=first_received,submitted=first_paid,coverage=first_portfolio,
                       dialogue=all_correct,flips=diffs)
            events.append(event)
    (path.parent/f'diagnostic_{ds}.json').write_text(json.dumps(dict(stats=stats,events=events),ensure_ascii=False,indent=1))
    return stats

if __name__=='__main__':
    for panel in ('pilot','confirm'):
        for ds in ('sparc','cosql'):
            if (HERE/f'{panel}_scores'/f'rows_{ds}.json').exists():
                print(ds,panel,run(ds,panel),flush=True)
