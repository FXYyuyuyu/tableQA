"""Check whether training pairs agree with the common part of the public transition."""
from collections import Counter
from pair import r, HERE, OLD


def changes(before, after):
    return {key:r.op(before[key],after[key]) for key in before}


def conflicts(ds):
    calls = r.g.read(OLD/f'calls3_{ds}.json')
    plans = r.g.read(HERE.parent/'e546_public_p7'/f'plan_dev_{ds}.json')
    audit = r.g.read(HERE/f'blind_{ds}.json')
    result = {}
    for key, item in audit.items():
        if not item['changed']:
            continue
        d,t = key.split('.')
        prev = r.shape(calls[key]['witness']['previous'])
        a,b = [changes(prev,r.shape(sql)) for sql in plans[d]['sites'][t]['options']]
        i = item['selected'][-1]
        p, gold, _ = r.features(i)
        pos, neg = changes(p,gold), changes(p,r.shape(r.bank[i]['model_sql']))
        result[key] = {k:[a[k],pos[k]] for k in ('tables','where','group','order','limit')
                       if a[k]==b[k] and pos[k]==neg[k] and a[k]!=pos[k]}
    r.g.write(HERE/f'context_{ds}.json', result)
    print(ds,len(result),sum(map(bool,result.values())),Counter(k for v in result.values() for k in v))
    print({k:v for k,v in result.items() if k in ['0.1','57.1','399.3']})

if __name__=='__main__':
    for ds in ('sparc','cosql'):
        conflicts(ds)


def replay(ds):
    run = (HERE/'verified').read_text().strip()
    rows = r.g.read(OLD/'eval3'/f'paired_dev_{ds}.json')
    paired = r.g.read(HERE/f'eval{run}'/f'paired_dev_{ds}.json')
    old = r.g.read(OLD/f'calls3_{ds}.json')
    new = r.g.read(HERE/f'calls{run}_{ds}.json')
    conflict = r.g.read(HERE/f'context_{ds}.json')
    prior = {}
    changed, flips = [], []
    for x,y in zip(rows,paired):
        d = x['did']
        k = f"{d}.{x['tid']}"
        use_pair = k in conflict and not conflict[k]
        z, calls = (y,new) if use_pair else (x,old)
        if k in calls:
            assert prior[d] == calls[k]['witness']['previous'], k
        prior[d] = z['sql']['witness']
        if prior[d] != x['sql']['witness']:
            changed.append(k)
        if z['labels']['witness']['ts'] != x['labels']['witness']['ts']:
            flips.append(k)
    print(ds,'context fallback',changed,flips)

if __name__=='__main__':
    for ds in ('sparc','cosql'):
        replay(ds)
