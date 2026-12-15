"""Profile the frozen message producer on the exact plan with cold process caches."""
import sys
from time import monotonic

from run544 import HERE,archive,read,write
from semantics import prepare_turn,execute
from evidence543 import known_value

def profile(ds):
    plans={}
    for name in ('natural','targeted'):
        plans.update(read(HERE/f'plan_{name}_{ds}.json'))
    data=archive(ds,plans)
    start=monotonic()
    rounds=0
    for did,x in plans.items():
        turns=data[did]
        questions=[t[5]['question'] for t in turns]
        donors=[[dict(sql=t[k]['pred_sql'],response=t[k]['response']) for k in (0,6)] for t in turns]
        for i, d in enumerate(donors):
            actual=prepare_turn(ds,x['db'],questions,i,d,donors[i-1] if i else ())
            assert actual==x['specs'][i],(ds,did,i)
            rounds+=1
    results=dict(rounds=rounds,producer_seconds=monotonic()-start,
                 execution_cache=execute.cache_info()._asdict(),
                 value_cache=known_value.cache_info()._asdict())
    write(HERE/f'profile_{ds}.json',results)
    print(ds,results,flush=True)

if __name__=='__main__':
    profile(sys.argv[1])
