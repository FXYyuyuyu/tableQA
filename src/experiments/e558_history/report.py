"""Validate main-arm identity and every causal prefix, then compute Table 3."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,hashlib
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
summary={}
for ds,n,nt in [('sparc',422,1203),('cosql',293,1007)]:
    paired=read(H/f'evaluation/paired_dev_{ds}.json')
    main=read(H.parent/f'e548b_public_context/eval3/paired_dev_{ds}.json')
    tab4=read(H.parent/f'e555_ablation/paired_{ds}.json')
    assert len(paired)==len(main)==len(tab4)==nt
    usage=Counter()
    for a,b,c in zip(paired,main,tab4):
        for field in ['did','tid','db']:assert a[field]==b[field]==c[field]
        for field in ['labels','coverage','sql']:assert a[field]['sixprivate']==b[field]['six']
        assert a['sql']['sixprivate']==c['arms']['select6']['sql']
        assert a['labels']['sixprivate']==c['arms']['select6']['final']
        if not a['tid']:
            assert all(a[f]['sixprivate']==a[f]['sixshared'] for f in ['coverage','sql','labels'])
            history=[];private=[[] for _ in range(6)];winner=None
            dialog=read(H/'shared'/ds/(a['did']+'.json'))
        t=dialog[a['tid']]
        for k,r in enumerate(t['chains']):
            prefix=history if winner is not None else private[k]
            assert r['history_input_sha256']==hashlib.sha256(json.dumps(prefix,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
            assert 'gold' not in r
            if not a['tid']:assert r['reuse']=='main'
            usage[r['reuse']]+=1
            private[k].append(dict(sql=r['pred_sql'],text=r['response']))
        winner=t['winner']
        history.append(private[winner or 0][-1])
    stats=dict(reuse=dict(usage))
    for model in ['sixprivate','sixshared']:
        flags=[r['coverage'][model] for r in paired]
        assert all(len(f)==6 for f in flags)
        foll=[f for r,f in zip(paired,flags) if r['tid']]
        assert len(foll)==nt-n
        dialogs=defaultdict(list)
        for r in paired:dialogs[r['did']].append(r['labels'][model]['ts'])
        stats[model]=dict(mean=100*sum(map(sum,flags))/(6*nt),coverage=sum(map(any,flags)),follow=sum(map(any,foll)),unique=sum(sum(f)==1 for f in foll),qm=sum(sum(v) for v in dialogs.values()),im=sum(all(v) for v in dialogs.values()))
        r=stats[model]
        print(ds,model,*['%.2f'%v for v in [r['mean'],100*r['coverage']/nt,100*r['follow']/(nt-n),100*r['qm']/nt,100*r['im']/n]])
    print(stats)
    summary[ds]=stats
(H/'results.json').write_text(json.dumps(summary,indent=2))
