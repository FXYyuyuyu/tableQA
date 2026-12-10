from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import sys
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e462_referent_generation'))
from score import read,write,score_job,paired_counts,comparison
def main():
    report={}
    for ds in ('sparc','cosql'):
        rr=[];jobs=set()
        ref={(x['did'],x['tid']):x for x in read(H.parent/'e433_projection_generation'/f'paired_train_{ds}.json')}
        panel=read(H/f'panel_{ds}.json')
        for d in panel:
            turns=read(H/'final'/f"{ds}-{d['did']}.json");assert len(turns)==len(d['qs'])
            for r in turns:
                old=ref[r['did'],r['tid']];assert (old['db'],old['q'])==(r['db'],r['q'])
                r['gold']=old['gold'];rr.append(r)
                jobs.update(('train',ds,r['db'],q,r['gold']) for v in r['arms'].values() for q in [v['chosen'],*v['candidates'].values()])
        with ProcessPoolExecutor(8) as pool:cache=dict(pool.map(score_job,sorted(jobs),chunksize=2))
        counts=Counter();usage={a:Counter() for a in ('factor','flat')}
        for r in rr:
            r['cover']={};r['labels']={};r['by_edit']={}
            label=lambda q:cache['train',ds,r['db'],q,r['gold']]
            for a,v in r['arms'].items():
                r['cover'][a]=any(label(s)['ts'] for s in v['candidates'].values())
                r['labels'][a]=label(v['chosen'])
                if a=='factor':
                    r['by_edit']={k:label(s)['ts'] for k,s in v['candidates'].items()}
                    if r['tid']:counts[v['pick'] if v['pick'] in v['candidates'] else 'fallback']+=1
                if a!='anchor' and v['request']:
                    u=read(H/'requests'/(v['request']+'.json'))['usage'];usage[a].update(calls=1,completion=u['completion_tokens'],prompt=u['prompt_tokens'])
        result=dict(dialogues=len(panel),turns=len(rr),picks=counts,usage=usage,metrics={})
        for a,b in [('factor','flat'),('factor','anchor'),('flat','anchor')]:
            stats=comparison(rr,a,b)
            result['metrics'][a+'-'+b]=dict(paired=paired_counts(rr,a,b),ci=stats['ci'],db_im_ts=stats['db_im_net'])
        result['arms']={a:dict(score=comparison(rr,a,'anchor')['score'],covered=sum(r['cover'][a] for r in rr if r['tid'])) for a in ('factor','flat','anchor')}
        result['recoveries']={k:sum(not r['labels']['anchor']['ts'] and r['by_edit'].get(k,False) for r in rr) for k in ('ROWS','VIEW','BOTH')}
        write(H/f'paired_{ds}.json',rr);report[ds]=result
    write(H/'report.json',report)
if __name__=='__main__':main()
