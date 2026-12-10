"""Evaluate seven fixed private trajectories with shared-database leave-one-out selection."""
import itertools
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e503_*'))))
from family import setup,generated_signature,sig,read
from reverse import BASE

MODELS=('llama','deepseek','r1')
DESIGNS={'native':()}
for a in MODELS:
    for k in range(7):DESIGNS[f'{a}@P{k+1}']=((a,k),)
for k,j in itertools.permutations(range(7),2):
    DESIGNS[f'llama@P{k+1}+deepseek@P{j+1}']=(('llama',k),('deepseek',j))

def winner(cands):
    votes=Counter(g for g,y in cands if g is not None)
    if not votes:return False
    max_count=max(votes.values())
    return next(y for g,y in cands if g is not None and votes[g]==max_count)

def build(ds):
    rows=setup(ds)
    aux=read(next(HERE.parent.glob(f'e503*/r1_{ds}.json')))
    archive=read(next(HERE.parent.glob(f'e503*/hybrid_{ds}.json')))
    result=[]
    for r,z in zip(rows,aux):
        assert (r['did'],r['tid'],r['db'])==(z['did'],z['tid'],z['db'])
        native_s=[sig(ds,r['db'],s) for s in r['sql']]
        named={**r['donors'],'r1':(z['sql'],z['y'])}
        # Small integers encode equality of the original multiset execution signatures.
        ids={s:i for i,s in enumerate(native_s) if s is not None}
        def encode(s):
            if s is not None:return ids.setdefault(s,len(native_s)+len(ids))
        native=[(encode(s),bool(y)) for s,y in zip(native_s,r['flags'])]
        foreign={a:(encode(generated_signature(ds,r['db'],sql)),bool(y)) for a,(sql,y) in named.items()}
        row={k:r[k] for k in ('did','tid','db')}
        row.update(e498=r['y'],ds=ds,arms={})
        for name,design in DESIGNS.items():
            slots={j for a,j in design}
            reduced=[v for j,v in enumerate(native) if j not in slots]
            pool=native.copy()
            for a,j in design:pool[j]=foreign[a]
            row['arms'][name]=[winner(pool),any(y for g,y in pool),winner(reduced),
                               winner(reduced+[foreign[a] for a,j in design])]
        result.append(row)
    assert len(rows)==len(result)==len(aux)
    # Reproduce the e503 follow-up-only P1 swap for all three families.
    for a in MODELS:
        old=[r['arms']['native'][0] for r in result]
        new=[r['arms'][a+'@P1'][0] if r['tid'] else b for r,b in zip(result,old)]
        assert paired(result,old,new)==archive['swap'][a],(ds,a)
    (HERE/f'rows_{ds}.json').write_text(json.dumps(result,separators=(',',':')))

def flips(a,b):
    return [sum(not x and y for x,y in zip(a,b)),sum(x and not y for x,y in zip(a,b))]

def paired(rows,a,b):
    grouped=defaultdict(list)
    for r,x,y in zip(rows,a,b):grouped[r['ds'],r['did']].append((x,y))
    return [flips(a,b),flips([all(x for x,y in v) for v in grouped.values()],
                             [all(y for x,y in v) for v in grouped.values()])]

def evaluate(rows,choices,index=0):
    old=[r['arms']['native'][0] for r in rows]
    val=[r['arms'][c][index] for r,c in zip(rows,choices)]
    cov0=[r['arms']['native'][1] for r in rows];cov1=[r['arms'][c][1] for r,c in zip(rows,choices)]
    dropped=[r['arms'][c][2] for r,c in zip(rows,choices)]
    last=[r['arms'][c][3] for r,c in zip(rows,choices)]
    return dict(native=paired(rows,old,val),e498=paired(rows,[r['e498'] for r in rows],val),
                coverage=flips(cov0,cov1),deletion=paired(rows,dropped,val),
                drop_vs_native=paired(rows,old,dropped),foreign_last=paired(rows,old,last))

def summarize():
    sets={ds:read(HERE/f'rows_{ds}.json') for ds in ('sparc','cosql')}
    combined=sets['sparc']+sets['cosql']
    dialogs=defaultdict(list)
    for r in combined:dialogs[r['ds'],r['did']].append(r)
    totals={}
    for name in DESIGNS:
        v=Counter()
        for (ds,did),dialog in dialogs.items():
            db=dialog[0]['db'];assert all(r['db']==db for r in dialog)
            y=[r['arms'][name][0] for r in dialog]
            v[ds,db,'qm']+=sum(y);v[ds,db,'im']+=int(all(y))
        totals[name]=v
    def best(eligible,excluded,fit_ds):
        def preference(name):
            counts=totals[name]
            scores=[sum(v for (ds,db,what),v in counts.items() if what==m and db!=excluded and ds in fit_ds) for m in ('qm','im')]
            return (-scores[0],-scores[1],len(DESIGNS[name]),name)
        return min(eligible,key=preference)
    report={}
    for ds,rows in sets.items():
        fixed={n:evaluate(rows,[n]*len(rows)) for n in DESIGNS}
        tests={}
        for limit in (1,2):
            candidates=[n for n,d in DESIGNS.items() if len(d)<=limit]
            for cross in (False,True):
                fit_ds=set(sets)-{ds} if cross else set(sets)
                winners={db:best(candidates,db,fit_ds) for db in {r['db'] for r in rows}}
                choices=[winners[r['db']] for r in rows]
                tests[f"{'cross_corpus' if cross else 'held_db'}_{limit}"]=dict(winners=winners,
                    chosen_databases=Counter(winners.values()),chosen_turns=Counter(choices),scores=evaluate(rows,choices))
        report[ds]=dict(fixed=fixed,tests=tests)
    (HERE/'result.json').write_text(json.dumps(report,indent=1))
    for ds,d in report.items():
        print(ds,[(k,v['chosen_databases'],v['scores']['native'],v['scores']['e498']) for k,v in d['tests'].items()])

if __name__=='__main__':
    if len(sys.argv)>1:build(sys.argv[1])
    else:summarize()
