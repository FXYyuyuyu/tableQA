"""Freeze a seven-slot portfolio on training prefixes and compare matched votes on dev."""
from collections import Counter
from generate import HERE,BASE,generated_signature,read,sources,signature,json

ARMS=('questions','header','sql','sql_header')

def win(sigs,flags):
    count=Counter(s for s in sigs if s is not None)
    if not count:return False
    best=max(count.values())
    return bool(next(y for s,y in zip(sigs,flags) if s is not None and count[s]==best))


def evaluation(ds,split):
    pool=sources(ds,split)[2]
    feats=read(BASE/f'features_{split}_{ds}.json')
    run=read(HERE/f'generation_{split}_{ds}_factors.json')
    results={f'{arm}/P{k+1}':Counter() for arm in ARMS for k in range(7)}
    effect={}
    for a,b in [('header','questions'),('sql_header','sql'),('sql','questions'),('sql_header','header')]:
        pairs=[(r[a]['y'],r[b]['y']) for r in run['rows'].values()]
        effect[a+' vs '+b]=[sum(x and not y for x,y in pairs),sum(y and not x for x,y in pairs)]
    for index,r in run['rows'].items():
        i=int(index);db=r['db']; flags=feats[i]['flags']
        sigs=[signature(ds,db,s) for s in pool[i]['sqls']]
        old=win(sigs,flags);cover=any(flags)
        for a in ARMS:
            newsig=generated_signature(ds,db,r[a]['sql']);y=r[a]['y']
            for k in range(7):
                ss=sigs.copy();ys=flags.copy()
                ss[k]=newsig;ys[k]=y
                current=win(ss,ys)
                c=results[f'{a}/P{k+1}']
                c['wins']+=current and not old;c['losses']+=old and not current
                c['gain_cover']+=any(ys) and not cover;c['lost_cover']+=cover and not any(ys)
    return dict(results=results,factor_pairs=effect)


def run():
    data={split:{ds:evaluation(ds,split) for ds in ('sparc','cosql')} for split in ('train','dev')}
    train=data['train']; scored=[]
    for a in train['sparc']['results']:
        vals=[x['results'][a] for x in train.values()]
        nets=[x['wins']-x['losses'] for x in vals]
        coverage=[x['gain_cover']-x['lost_cover'] for x in vals]
        if min(nets)>=0 and sum(nets)>0 and min(coverage)>=0:
            scored.append(((sum(nets),min(nets),sum(coverage),-sum(x['losses'] for x in vals)),a))
    choice=sorted(scored,key=lambda item:(tuple(-n for n in item[0]),item[1]))[0][1] if scored else None
    out=dict(choice=choice,data=data)
    (HERE/'portfolio.json').write_text(json.dumps(out,indent=1))
    print(choice,{split:{ds:x['results'].get(choice) for ds,x in v.items()} for split,v in data.items()})

if __name__=='__main__':run()
