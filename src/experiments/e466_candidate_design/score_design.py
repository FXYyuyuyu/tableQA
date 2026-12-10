from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e462_referent_generation'))
from score import comparison,paired_counts,read,write,score_job
from score_experiments import prepare

def report(rows,a,b):
    stats=comparison(rows,a,b)
    return dict(score=stats['score'],interval=stats['ci'],paired=paired_counts(rows,a,b),im_ts_db_net=stats['db_im_net'],
        pool_ts=sum(r['cover'][a] for r in rows),pool_wins=sum(r['cover'][a]>r['cover'][b] for r in rows),pool_losses=sum(r['cover'][a]<r['cover'][b] for r in rows))
def main():
    out={};subsets=['full','six','five_fixed','five_lexical','five_semantic','five_marginal']
    for ds in ('sparc','cosql'):
        ff=prepare(ds,H,'families')
        for r in ff:
            r['cover']={a:v['covered'] for a,v in r['info']['arms'].items()};assert r['labels']['base']==r['labels']['full']
        summary={a:report(ff,a,'full') for a in subsets}
        summary['fixed_vs_marginal']=report(ff,'five_fixed','five_marginal')
        write(H/f'paired_families_{ds}.json',[{k:r[k] for k in ('did','tid','db','labels','cover')} for r in ff])
        rows=read(H/f'pool_{ds}.json')
        refs={(r['did'],r['tid']):r for r in read(E/'e448_cluster_scores'/f'calibration_{ds}.json')}
        jobs={('train',ds,r['db'],s,r['gold']) for r in rows for v in r['arms'].values() for s in [v['sql'],*v['candidates']]}
        with ProcessPoolExecutor(8) as p:cache=dict(p.map(score_job,sorted(jobs),chunksize=3))
        for r in rows:
            label=lambda s:cache['train',ds,r['db'],s,r['gold']]
            r['labels']={a:label(v['sql']) for a,v in r['arms'].items()}
            r['cover']={a:any(label(s)['ts'] for s in v['candidates']) for a,v in r['arms'].items()}
            ref=refs[r['did'],r['tid']]
            assert r['labels']['archive']==ref['base'] and [label(s)['ts'] for s in r['arms']['archive']['candidates']]==ref['flags']
        write(H/f'paired_design_{ds}.json',rows)
        usage=defaultdict(Counter)
        panel={r['did'] for r in read(H/f'panel_mirror_{ds}.json')}
        for did in panel:
            for r in read(H/'dialogs'/f'mirror-{ds}-{did}.json'):
                for a,v in r['arms'].items():
                    u=read(H/'requests'/(v['request']+'.json'))['usage']
                    usage[a].update(calls=1,prompt=u['prompt_tokens'],completion=u['completion_tokens'])
        for line in (E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open():
            d=json.loads(line)
            if d['did'] in panel:
                for t in d['turns']:
                    for req in t['arms']['independent']['chains'][3]['requests']:
                        usage['archive_p4'].update(calls=1,prompt=req['prompt_tokens'])
        out[ds]=dict(full_turns=len(ff),full_dialogues=len({r['did'] for r in ff}),families=summary,
            design_turns=len(rows),design_dialogues=len(panel),usage=usage,
            design={a+'-'+b:report(rows,a,b) for a,b in [('archive','archive'),('direct','archive'),('scope','archive'),('scope','direct')]})
    write(H/'report.json',out)
if __name__=='__main__':main()
