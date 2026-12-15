"""Export turn-level audit data without prompts, generated explanations or gold SQL."""
from report import H,E,OLD,SCALE,read
from hashlib import sha256
import gzip,json
from collections import defaultdict

report=read(H/'results.json')
all_rows=[]
def digest(s):
    return sha256(s.encode()).hexdigest()
for ds in ('sparc','cosql'):
    seven=read(SCALE/f'paired_{ds}.json')
    for size in ('4','8','14'):
        metrics=report[ds][size]
        step=metrics['pass_number']
        folder=H/(f'q{size}_{step}' if step else 'qall_0')
        sites=read(H/f'sites_{size}_{ds}.json')
        calls=read(H/f'calls_{size}_{step}_{ds}.json')
        records=read(folder/f'paired_dev_{ds}.json')
        assert len(records)==len(seven)
        chains=('six'+size,'pub'+size,'seven')
        grouped=defaultdict(list)
        for t,v in zip(records,seven):
            did,tid=t['did'],t['tid']
            key=f'{did}.{tid}'
            label=v['arms'][f'q{size}b']
            t['labels']['seven']=label['final']
            t['sql']['seven']=label['sql']
            t['coverage']['seven']=label['slots']
            r=dict(ds=ds,size=size,did=did,tid=tid,db=t['db'])
            for name in chains:
                r[name]=dict(labels=t['labels'][name],slots=t['coverage'][name],sql_sha256=digest(t['sql'][name]))
            if key in sites:
                assert tid and grouped[did]
                call=calls[key]['witness']
                a,b=sites[key]['sizes']
                assert a>=b>=2 and a-b<=1
                r['previous']=digest(call['previous'])
                assert r['previous']==grouped[did][-1]['pub'+size]['sql_sha256']
                r['request']=call['request']
                r['demos']=call['selected']
                r['votes']=[a,b]
            grouped[did].append(r)
            all_rows.append(r)
        for name in chains:
            for metric in ('qm','im'):
                for i,k in enumerate(('em','ex','ts')):
                    ys=[[row[name]['labels'][k] for row in g] for g in grouped.values()]
                    flags=[all(l) for l in ys] if metric=='im' else [x for l in ys for x in l]
                    assert abs(100*sum(flags)/len(flags)-metrics[name][metric][i])<1e-8
assert len(all_rows)==6630 and sum('request' in r for r in all_rows)==467
payload=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in all_rows)
(H/'turns.jsonl.gz').write_bytes(gzip.compress(payload.encode(),mtime=0))
print('verified',len(all_rows),'turns over all scale settings')
