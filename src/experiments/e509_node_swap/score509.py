import json,sys,subprocess,math
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(next(HERE.parent.glob('e507_*'))))
from experiment507 import BASE,read,sig,sources,winner,summarize

def run(ds):
    docs={str(e['did']):e for p in HERE.glob(f'{ds}-*.json') for e in [read(p)]}
    assert len(docs)==32
    fs=read(BASE/f'features_train_{ds}.json');_,_,pool,meta=sources(ds,'train')
    jobs=[];requests=[];states=[];events=[];same_ids=set()
    for i,r in enumerate(fs):
        d=docs.get(str(r['did']))
        if not d or r['tid']!=1:continue
        for arm,values in d['arms'].items():
            for k,v in zip(d['pair'],values):
                requests.append((i,arm,k));jobs.append([v['sql'],r['db']])
    raw=HERE/f'raw_{ds}.json';raw.write_text(json.dumps(jobs))
    subprocess.run([sys.executable,str(next(HERE.parent.glob('e499*/fix.py'))),str(raw),ds],check=True)
    fixed=read(raw.with_suffix('.fixed'))
    keys=[('train',ds,fs[i]['db'],s,meta[i]['gold']) for (i,a,k),s in zip(requests,fixed)]
    jf=HERE/f'jobs_{ds}.json';jf.write_text(json.dumps(sorted({j for j in keys if j[3]})))
    subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(jf)],check=True)
    labs={tuple(k):v['ts'] for k,v in read(jf.with_suffix('.labels'))}
    generated={q:(j[3],bool(labs.get(j))) for q,j in zip(requests,keys)}
    for i,r in enumerate(fs):
        d=docs.get(str(r['did']))
        if not d:continue
        if r['tid']==1:
            a,b=[sig(ds,r['db'],pool[i-1]['sqls'][k]) for k in d['pair']]
            if a is not None and a==b:same_ids.add(r['did'])
        rec={k:r[k] for k in ('db','did','tid')}
        for arm in ('control','sql','node'):
            sqls=pool[i]['sqls'].copy();flags=r['flags'].copy()
            if r['tid']==1:
                for k in d['pair']:sqls[k],flags[k]=generated[i,arm,k]
            groups=[sig(ds,r['db'],s) for s in sqls];w=winner(groups)
            rec[arm]=bool(w is not None and flags[w])
            if r['tid']==1:
                c=Counter(x for x in groups if x is not None);n=sum(c.values())
                events.append(dict(i=i,arm=arm,cover=any(flags),slots=[flags[k] for k in d['pair']],wrong_pairs=sum(groups[k] is not None and groups[k]==groups[j] and not flags[k] and not flags[j] for k in range(7) for j in range(k)),entropy=-sum((v/n)*math.log(v/n) for v in c.values())))
        states.append(rec)
    def wl(x,y):return [sum(a and not b for a,b in zip(x,y)),sum(b and not a for a,b in zip(x,y))]
    summary=summarize([dict(db=r['db'],did=r['did'],tid=r['tid'],base=r['control'],sql=r['sql'],node=r['node']) for r in states])
    result={}
    for arm in ('control','sql','node'):
        e=[r for r in events if r['arm']==arm];b=[r for r in events if r['arm']=='control']
        result[arm]=dict(outcome=summary.get(arm),coverage=wl([x['cover'] for x in e],[x['cover'] for x in b]),slot=wl([v for x in e for v in x['slots']],[v for x in b for v in x['slots']]),wrong_pairs=sum(x['wrong_pairs'] for x in e),entropy=sum(x['entropy'] for x in e)/len(e),changed_prompts=sum(v['key']!=c['key'] for d in docs.values() for v,c in zip(d['arms'][arm],d['arms']['control'])))
    for arm in ('sql','node'):
        for name,keep in [('same',True),('different',False)]:
            selected=[r for r in states if (r['did'] in same_ids)==keep]
            result[arm][name]=dict(dialogues=len({r['did'] for r in selected}),score=summarize([dict(db=r['db'],did=r['did'],tid=r['tid'],base=r['control'],active=r[arm]) for r in selected]) if selected else {})
    (HERE/f'result_{ds}.json').write_text(json.dumps(dict(result=result,events=events,states=states)))
if __name__=='__main__':run(sys.argv[1])
