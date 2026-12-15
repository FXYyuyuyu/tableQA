from pathlib import Path
import json,sys
H=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text())
def verify(n):
    bad=[]
    for ds in ('sparc','cosql'):
        calls=read(H/f'calls{n}_{ds}.json')
        rows=read(H/f'eval{n}'/f'paired_dev_{ds}.json')
        for r in rows:
            k=f"{r['did']}.{r['tid']}"
            for a in ('minimal','witness'):
                assert len(r['coverage'][a])==6+(k in calls)
                if k in calls:
                    item=calls[k][a]
                    assert item['previous'] in json.loads(item['hint'].rsplit('\n',1)[1]).values()
                    if prev[a]!=item['previous']:bad.append((ds,k,a))
            prev=r['sql']
    return bad
if __name__=='__main__':
    n=int(sys.argv[1]);bad=verify(n);print(bad)
    if bad:sys.exit(1)
    (H/'verified').write_text(str(n))
