import json,sys
from pathlib import Path
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def verify(n):
    bad=[]
    for ds in ('sparc','cosql'):
        calls=read(H/f'calls{n}_{ds}.json')
        extra=read(H/f'extra_{ds}.json')
        rows=read(H/f'eval{n}'/f'paired_dev_{ds}.json')
        for r in rows:
            k=f"{r['did']}.{r['tid']}"
            for a,s in r['sql'].items():
                if a=='archive':continue
                active=a!='six' and (k in calls or (a.startswith('wide_') and k in extra))
                assert len(r['coverage'][a])==6+active
                if k in calls and a in ('public','flat','delta','witness','wide_witness'):
                    arm=calls[k][a if a in calls[k] else 'witness']
                    assert json.loads(arm['hint'].split('\n')[-1])['previous_submission']==arm['previous']
                    if previous[a]!=arm['previous']:bad.append((ds,k,a))
            previous=r['sql']
    print('public state mismatches',bad,flush=True)
    return bad
if __name__=='__main__':
    n=int(sys.argv[1])
    if verify(n):sys.exit(1)
    (H/'verified').write_text(str(n))
