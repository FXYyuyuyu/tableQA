from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e462_referent_generation'))
SUBMISSION = '--submission' in sys.argv
from score import read,write,score_job,paired_counts,comparison
def main(submission=False):
    prefix='semantic_' if submission else ''
    result={}
    for ds in ('sparc','cosql'):
        rows=read(H/f'{prefix}pool_{ds}.json');panel=read(H/f'panel_{ds}.json')
        jobs={('train',ds,r['db'],s,r['gold']) for r in rows for v in r['arms'].values() for s in [v['chosen'],*v['slots']]}
        with ProcessPoolExecutor(7) as pool:cache=dict(pool.map(score_job,sorted(jobs),chunksize=2))
        for r in rows:
            lookup=lambda s:cache['train',ds,r['db'],s,r['gold']]
            r['labels']={a:lookup(v['chosen']) for a,v in r['arms'].items()}
            r['slot_labels']={a:[lookup(s)['ts'] for s in v['slots']] for a,v in r['arms'].items()}
        arms=list(rows[0]['arms']);out=dict(dialogues=len(panel),absolute={},contrasts={},layer_counts=Counter(r['layer'] for r in panel))
        for a in arms:
            subset=[r for r in rows if r['tid']==1]
            out['absolute'][a]=dict(score=comparison(rows,a,'native')['score'],turn2_correct=sum(r['labels'][a]['ts'] for r in subset),turn2_covered=sum(any(r['slot_labels'][a]) for r in subset),turn2_correct_slots=sum(sum(r['slot_labels'][a]) for r in subset))
        extra=[('semantic_minor','native'),('semantic_minor','rawgate'),('semantic_minor','minor_only'),('semantic_minor','semantic_force'),('semantic_force','native')] if submission else []
        for a,b in extra+[('native','archive'),('own','native'),('minor_only','native'),('minor_only','rawgate'),('gated','own'),('gated','native'),('gated','minor_only'),('gated','rawgate'),('gated','dissent'),('minor_only','force'),('gated','force'),('force','native')]:
            x=comparison(rows,a,b)
            out['contrasts'][a+'-'+b]=dict(counts=paired_counts(rows,a,b),ci=x['ci'],by_db=x['db_im_net'])
        result[ds]=out;write(H/f'{prefix}paired_{ds}.json',rows)
    write(H/(prefix+'report.json'),result)
if __name__=='__main__':main(SUBMISSION)
