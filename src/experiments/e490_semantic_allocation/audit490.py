from collections import Counter
from math import sqrt
from generate490 import HERE,read,write,execute


def flips(values):
    return [sum(x>y for x,y in values),sum(x<y for x,y in values)]


def audit(ds):
    plan=read(HERE/f'plan_{ds}.json')
    rows=read(HERE/f'paired_{ds}.json')
    refs=read(HERE/f'outputs_{ds}.json')
    core=plan['core']
    free=next(k for k in range(7) if k not in core)
    out={}
    for name,source in [('direct','think'),('think','direct'),('semantic','think'),('lite','direct'),
                        ('public','direct'),('facts','public'),('components','facts'),('tags','facts'),('all','public')]:
        tally=Counter()
        cand=[];submit=[];cost=Counter()
        correlations=[]
        for r in rows:
            a,b=r['arms'][name],r['arms'][source]
            ok,prev=a['slots'][free],b['slots'][free]
            cand.append((ok,prev))
            submit.append((a['turn'],b['turn']))
            tally['seven_missed']+=ok and not r['arms']['archive']['covered']
            tally['core_missed']+=ok and not r['arms']['core']['covered']
            tally['new_candidate_right_submission_flipped']+=ok and not prev and a['turn'] and not b['turn']
            if 'repaired' in a:
                sig=execute(ds,r['db'],a['repaired'][free])[1]
                tally['same_wrong_pairs']+=sum(not ok and not a['slots'][k] and sig is not None and
                    execute(ds,r['db'],a['repaired'][k])[1]==sig for k in core)
            packet=read(HERE/'requests'/ds/refs[r['did']][name])
            cost.update({k:packet['usage'][k] for k in ('prompt_tokens','completion_tokens')})
            cost['truncated']+=packet['finish']=='length'
            cost['parse_failed']+=not packet['sql']
        for k in core:
            x=[int(i[0]) for i in cand]
            y=[int(r['arms'][name]['slots'][k]) for r in rows]
            n=len(rows);sx=sum(x);sy=sum(y);den=sqrt(sx*(n-sx)*sy*(n-sy))
            if den:correlations.append((n*sum(a*b for a,b in zip(x,y))-sx*sy)/den)
        out[name]=dict(reference=source,candidate=flips(cand),submitted=flips(submit),
           correct=sum(x for x,_ in cand),mean_core_error_correlation=sum(correlations)/len(correlations) if correlations else None,
           counts=tally,usage=cost)
    strategies=['axis_a','axis_b','hedge']
    out['axis_oracle']={b:flips([(any(r['arms'][a]['turn'] for a in [b,*strategies]),r['arms'][b]['turn']) for r in rows])
                        for b in ('core','archive')}
    write(HERE/f'audit_{ds}.json',out)


if __name__=='__main__':
    for ds in ('sparc','cosql'):audit(ds)
