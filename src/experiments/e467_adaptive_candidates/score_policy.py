from pathlib import Path
import sys
from collections import Counter
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e466_candidate_design'))
from score_design import prepare,read,write,report
results={}
for ds in ('sparc','cosql'):
    items=prepare(ds,H,'policy')
    existing=read(E/'e466_candidate_design'/f'paired_families_{ds}.json')
    assert len(items)==len(existing)
    for r,old in zip(items,existing):
        assert (r['did'],r['tid'],r['db'],r['labels']['base'])==(old['did'],old['tid'],old['db'],old['labels']['full'])
        r['labels']['five']=old['labels']['five_fixed']
        r['cover']=dict(adaptive=r['info']['arms']['adaptive']['covered'],base=old['cover']['full'],five=old['cover']['five_fixed'])
    n=len(items);visible=sum(r['info']['visible'] for r in items); charged=sum(r['info']['requests'] for r in items)
    assert 5*n<=visible<=charged<=7*n
    results[ds]=dict(turns=n,dialogues=len({r['did'] for r in items}),visible=visible,charged=charged,full=7*n,saved=7*n-charged,catchup=charged-visible,max_charged_single_turn=max(r['info']['requests'] for r in items),
       distribution=Counter(r['info']['visible'] for r in items),adaptive_vs_full=report(items,'adaptive','base'),adaptive_vs_five=report(items,'adaptive','five'))
    write(H/f'paired_{ds}.json',[{k:r[k] for k in ('did','tid','db','labels','cover')} for r in items])
write(H/'report.json',results)
