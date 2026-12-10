"""Grade changed submissions independently; inherit the verified e498 six metrics."""
import subprocess
import sys
from run import BASE, HERE, json, read, sources


def score(ds):
    run = read(HERE/f'dev_{ds}.json')
    ref = read(BASE/f'six_metrics_dev_{ds}.json')['scores']['combined']
    _, _, _, meta = sources(ds,'dev')
    changes = [e for e in run['events'] if 'complete_pool' in e['changes']]
    jobs = {( 'dev',ds,e['scores']['db'],sql,meta[e['i']]['gold'])
            for e in changes for sql in (e['incumbent'],e['changes']['complete_pool'])}
    scores = ref.copy()
    if jobs:
        jobfile = HERE/f'audit_{ds}.json'
        jobfile.write_text(json.dumps(sorted(jobs)))
        subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(jobfile)],check=True)
        labels = {tuple(k):v for k,v in read(jobfile.with_suffix('.labels'))}
        # Reuse all incumbent grades; rebuild interaction conjunctions for each metric.
        _,baseline,pool,_ = sources(ds,'dev')
        from run import base_slots
        features = read(BASE/f'features_dev_{ds}.json')
        cached = {tuple(k):v for k,v in read(BASE/f'six_metrics_jobs_{ds}.labels')}
        arms = {}
        for i,(b,r,k) in enumerate(zip(baseline,features,base_slots(ds,'dev',features))):
            sq = b['sql'] if k is None else pool[i]['sqls'][k]
            key = ('dev',ds,r['db'],sq,meta[i]['gold'])
            arms[i] = b['after'] if sq==b['sql'] else cached[key]
        for e in changes:
            i=e['i']
            prefix=('dev',ds,e['scores']['db'])
            assert all(arms[i][m]==labels[(*prefix,e['incumbent'],meta[i]['gold'])][m] for m in ('ts','em','ex'))
            arms[i]=labels[(*prefix,e['changes']['complete_pool'],meta[i]['gold'])]
            assert arms[i]['ts']==e['scores']['complete_pool']
        for m in ('ts','em','ex'):
            dialogs={}
            for i,b in enumerate(baseline):
                dialogs.setdefault(b['did'],[]).append(arms[i][m])
            scores['qm_'+m]=100*sum(v[m] for v in arms.values())/len(arms)
            scores['im_'+m]=100*sum(all(v) for v in dialogs.values())/len(dialogs)
    (HERE/f'six_{ds}.json').write_text(json.dumps(dict(e498=ref,complete_pool=scores,changes=len(changes)),indent=2)+'\n')

if __name__=='__main__':
    score(sys.argv[1])
