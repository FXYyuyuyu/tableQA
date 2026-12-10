"""Evaluate whole observed trajectories chosen at the first six-slot dispute."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'e487_causal_pruning'
sys.path.insert(0, str(SOURCE))
from run487 import execute

ARMS = ('archive', 'control', 'shared')


def read(path):
    return json.loads(path.read_text())


def dialogue(ds, rows):
    rows.sort(key=lambda r: r['tid'])
    assert [r['tid'] for r in rows] == list(range(len(rows)))
    start = next(i for i,r in enumerate(rows) if r['gates']['archive'])
    first = rows[start]
    assert all(first['gates'][a] == first['gates']['archive'] for a in ARMS)
    result = dict(ds=ds, db=first['db'], did=first['did'],
                  opposition=len(first['gates']['archive']['opposition']), arms={})
    for arm in ARMS:
        flags = [r['labels'][arm]['ts'] for r in rows]
        pairs = 0
        for r in rows[start:]:
            wrong = Counter()
            for sql,correct in zip(r['arms'][arm]['slots'], r['coverage'][arm]):
                if not correct:
                    sig = execute(ds,r['db'],sql)[1]
                    if sig is not None:
                        wrong[sig] += 1
            pairs += sum(n*(n-1)//2 for n in wrong.values())
        result['arms'][arm] = dict(im=int(all(flags)), qm=sum(flags), pairs=pairs,
            coverage=sum(any(r['coverage'][arm]) for r in rows), flags=flags)
    return result


def delta(r,key):
    return r['arms']['shared'][key]-r['arms']['control'][key]


def route(row,all_rows,constrained):
    peers=[r for r in all_rows if r['db']!=row['db'] and (r['opposition']>=3)==(row['opposition']>=3)]
    def gain(k):
        return sum(delta(r,k) for r in peers)
    benefit=(gain('im'),gain('qm'))>(0,0)
    safe=gain('pairs')<=0 and gain('coverage')>=0
    return 'shared' if benefit and (safe or not constrained) else 'control'


def summarize(rows,chosen,base):
    out=Counter()
    for r,action in zip(rows,chosen):
        a,b=r['arms'][action],r['arms'][base]
        out['allocated']+=action=='shared'
        for metric,values in [('im',[(a['im'],b['im'])]),('qm',zip(a['flags'],b['flags']))]:
            for x,y in values:
                out[metric+'_wins']+=x>y
                out[metric+'_losses']+=x<y
        for k in ('pairs','coverage'):
            out[k]+=a[k]-b[k]
    return dict(out)


def main():
    all_rows=[]
    for ds in ('sparc','cosql'):
        grouped=defaultdict(list)
        for row in read(SOURCE/f'paired_{ds}.json'):
            grouped[row['did']].append(row)
        all_rows.extend(dialogue(ds,rows) for rows in grouped.values())
    report={}
    for ds in ('sparc','cosql'):
        rows=[r for r in all_rows if r['ds']==ds]
        policies={'all':['shared']*len(rows),'gain':[route(r,all_rows,False) for r in rows],
                  'bounded':[route(r,all_rows,True) for r in rows],
                  'oracle':[('shared' if (delta(r,'im'),delta(r,'qm'))>(0,0) else 'control') for r in rows]}
        report[ds]={name:{b:summarize(rows,actions,b) for b in ('archive','control')} for name,actions in policies.items()}
        expected=read(SOURCE/f'report_{ds}.json')['effects']['shared-control']['metrics']
        for k in ('qm','im'):
            observed=report[ds]['all']['control']
            assert [observed[k+'_wins'],observed[k+'_losses']]==expected[k.upper()+'-ts']
        for row,a,b in zip(rows,policies['gain'],policies['bounded']):
            row.update(gain_action=a,bounded_action=b)
    for name,data in [('report',report),('allocations',all_rows)]:
        (HERE/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':
    main()
