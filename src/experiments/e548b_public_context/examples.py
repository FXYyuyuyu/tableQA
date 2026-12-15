from verify import H,read
from collections import Counter
import sys
C=H.parent/(sys.argv[1] if len(sys.argv)>1 else 'e548c_anchor_only')
base=H.parent/'e547_public_state'
n=int((H/'verified').read_text());m=int((C/'verified').read_text())
for ds in ('sparc','cosql'):
    a=read(H/f'calls{n}_{ds}.json');b=read(C/f'calls{m}_{ds}.json')
    stats=Counter()
    x=read(H/f'eval{n}'/f'paired_dev_{ds}.json')
    y=read(C/f'eval{m}'/f'paired_dev_{ds}.json')
    for r,o in zip(x,y):
        k=f"{r['did']}.{r['tid']}"
        if k not in a:continue
        v,u=a[k]['witness'],b[k]['witness']
        assert v['hint']==u['hint']
        if v['previous']==u['previous']:
            assert v['selected'][:3]==u['selected'][:3]
            if v['selected']==u['selected']:
                assert v['request']==u['request']
                assert r['sql']['witness']==o['sql']['witness']
                stats['same']+=1
            else:stats['fourth_only']+=1
        else:stats['propagated']+=1
        gain=int(r['labels']['witness']['ts'])-int(o['labels']['witness']['ts'])
        if gain:
            print(ds,k,gain,'same_prefix',v['previous']==u['previous'],u['selected'][-1],v['selected'][-1],v['axes'],sum(o['coverage']['witness']),sum(r['coverage']['witness']))
    print(ds,stats)
