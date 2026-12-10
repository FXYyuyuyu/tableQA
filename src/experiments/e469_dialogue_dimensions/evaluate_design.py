from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e462_referent_generation'))
from score import read,write,score_job,paired_counts,comparison
ARMS=('full','row','view','neutral','flat')
def contrast(rr,a,b):
    c=comparison(rr,a,b)
    return dict(paired=paired_counts(rr,a,b),score=c['score'],ci=c['ci'],im_db_net=c['db_im_net'],
      pool=[sum(r['cover'][a]>r['cover'][b] for r in rr),sum(r['cover'][a]<r['cover'][b] for r in rr)])
def main():
    results={}
    for ds in ('cosql','sparc'):
        panel=read(H/f'panel_{ds}.json')
        gold={(r['did'],r['tid']):r for r in read(H.parent/'e433_projection_generation'/f'paired_train_{ds}.json')}
        subset={r['did'] for r in panel if r['outside']}
        rr=[];jobs=set()
        for d in panel:
            seq=read(H/'trajectories'/f"{ds}-{d['did']}.json");assert len(seq)==len(d['qs'])
            for j,r in enumerate(seq):
                ref=gold[r['did'],j];assert (r['db'],r['q'],r['tid'])==(ref['db'],ref['q'],j)
                r['gold']=ref['gold']
                for v in r['arms'].values():
                    jobs.update(('train',ds,r['db'],s,r['gold']) for s in [v['chosen'],*[s for _,s in v['candidates']]])
                rr.append(r)
        with ProcessPoolExecutor(8) as pool:lab=dict(pool.map(score_job,sorted(jobs),chunksize=3))
        usage=defaultdict(Counter);quality=defaultdict(Counter)
        for r in rr:
            label=lambda s:lab['train',ds,r['db'],s,r['gold']]
            r['labels']={};r['cover']={}
            for a,v in r['arms'].items():
                r['labels'][a]=label(v['chosen'])
                r['cover'][a]=any(label(s)['ts'] for _,s in v['candidates'])
                if not r['tid']:continue
                z=quality[a];z['followups']+=1;z['covered']+=r['cover'][a];z['correct']+=r['labels'][a]['ts'];z['valid_slots']+=len(v['candidates']);z['fallback_parents']+=sum(v['fallback']);z['no_valid']+=not v['candidates']
                z['unique_sql']+=len({s for _,s in v['candidates']})
                flags={k:label(s)['ts'] for k,s in v['candidates']}
                for name,subset_slots in [('carry_rows_only',(0,1)),('rebuild_rows_only',(2,3)),('carry_view_only',(0,2)),('new_view_only',(1,3))]:
                    z[name]+=r['cover'][a] and not any(value for k,value in flags.items() if k not in subset_slots)
                for k in v['requests']:
                    p=read(H/'requests'/(k+'.json'))
                    usage[a].update(calls=1,prompt=p['usage']['prompt_tokens'],completion=p['usage']['completion_tokens'],truncated=int(p['finish']=='length'))
        def pairs(rows):return {b:contrast(rows,'full',b) for b in ('row','view','neutral','flat')}
        results[ds]=dict(dialogues=len(panel),turns=len(rr),dbs=len({r['db'] for r in rr}),outside_dialogues=len(subset),quality=quality,usage=usage,contrasts=pairs(rr),
            outside=pairs([r for r in rr if r['did'] in subset]) if subset else {},absolute={a:comparison(rr,a,'flat')['score'] for a in ARMS})
        write(H/f'paired_{ds}.json',rr)
    write(H/'report.json',results)
if __name__=='__main__':main()
