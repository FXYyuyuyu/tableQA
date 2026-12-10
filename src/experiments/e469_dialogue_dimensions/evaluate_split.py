from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e462_referent_generation'))
from score import score_job,read,write,comparison,paired_counts
from evaluate_probe import evaluate
def main():
    report={}
    for ds in ('sparc','cosql'):
        rr=read(H/f'paired_{ds}.json')
        by={r['did']:read(H/'split'/f"{ds}-{r['did']}.json") for r in read(H/f'panel_{ds}.json')}
        jobs=set()
        for t in rr:
            v=by[t['did']][t['tid']];t['arms']['split']=v
            jobs.update(('train',ds,t['db'],q,t['gold']) for q in [v['chosen'],*[q for k,q in v['candidates']]])
        with ProcessPoolExecutor(8) as ex:cache=dict(ex.map(score_job,sorted(jobs),chunksize=3))
        for t in rr:
            v=t['arms']['split'];label=lambda q:cache['train',ds,t['db'],q,t['gold']]
            t['cover']['split']=any(label(q)['ts'] for k,q in v['candidates'])
            t['labels']['split']=label(v['chosen'])
        r=dict(absolute=comparison(rr,'split','flat')['score'],covered_followups=sum(t['cover']['split'] for t in rr if t['tid']),contrasts={b:paired_counts(rr,'split',b) for b in ('full','flat')})
        data=read(H/f'split_probe_{ds}.json')
        jobs={(ds,d['db'],q,c['gold']) for d in data for c in d['cases'] for v in [c['arms']['split']] for q in [v['selected'],*[q for k,q in v['candidates']]]}
        with ProcessPoolExecutor(6) as ex:lab=dict(ex.map(evaluate,sorted(jobs),chunksize=3))
        detail=[]
        for d in data:
            rec=[]
            for c in d['cases']:
                hit=lambda q:lab[ds,d['db'],q,c['gold']];v=c['arms']['split']
                rec.append(dict(pop=c['pop'],hit=hit(v['selected']),covered=any(hit(q) for k,q in v['candidates']),rebuilt=any(hit(q) for k,q in v['candidates'] if k//2==1)))
            detail.append(rec)
        r['probe']=dict(correct=sum(x['hit'] for rec in detail for x in rec),covered=sum(x['covered'] for rec in detail for x in rec),complete=sum(all(x['hit'] for x in rec) for rec in detail),all_rebuilt=sum(x['rebuilt'] for rec in detail for x in rec if x['pop']=='all'))
        report[ds]=r;write(H/f'split_scored_{ds}.json',[{k:t[k] for k in ('did','tid','db','cover','labels')} for t in rr])
    write(H/'split_report.json',report)
if __name__=='__main__':main()
