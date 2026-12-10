from pathlib import Path
from collections import defaultdict
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e462_referent_generation'))
from score import read,write,paired_counts,comparison
from score_experiments import prepare
out={}
for ds in ('sparc','cosql'):
    rows=prepare(ds,H,'cross')
    previous=read(H.parent/'e451_disputed_clusters'/f'paired_{ds}.json')
    assert len(rows)==len(previous)
    switches=sum(r['info']['arms']['execution']['switched'] for r in rows)
    for r,v in zip(rows,previous):
        assert (r['did'],r['tid'],r['db'],r['labels']['base'])==(v['did'],v['tid'],v['db'],v['labels']['base'])
        r['labels']['e451']=v['labels']['dispute']
    out[ds]=dict(turns=len(rows),dialogs=len(set(r['did'] for r in rows)),switches=switches,comparisons={})
    for a,b in [('execution','base'),('e451','base'),('execution','e451')]:
        counts=paired_counts(rows,a,b);comparison_stats=comparison(rows,a,b)
        by_db=defaultdict(list)
        for r in rows:by_db[r['db']].append(r)
        winners={}
        for db,part in by_db.items():
            win,loss=paired_counts(part,a,b)['IM-ex']
            if win or loss:winners[db]=[win,loss]
        out[ds]['comparisons'][a+'-'+b]=dict(counts=counts,ci=comparison_stats['ci'],by_db_im_ex=winners)
    write(H/f'paired_{ds}.json',[{k:r[k] for k in ('did','tid','db','q','labels','choices')} for r in rows])
write(H/'report.json',out)
