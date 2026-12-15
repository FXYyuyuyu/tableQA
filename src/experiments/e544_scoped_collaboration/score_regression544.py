"""Grade known regressions after all input manipulations and generations are fixed."""
import sys

DS=sys.argv[1]
sys.argv=sys.argv[:2]
from run544 import HERE,EXPS,read,write
from score543 import score

def grade(ds):
    result=read(HERE/f'regression_{ds}.json')
    turns={r['tid']:r for r in read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
           if r['did']==result['did']}
    arms=result['arms'].values() if ds=='sparc' else result['arms']
    default_turn=1 if ds=='sparc' else None
    tasks={('train',ds,result['db'], a['sql'],turns[a.get('turn',default_turn)]['gold'])
           for a in arms if a['sql']}
    score.HERE=HERE/'scores'/'regression'
    (score.HERE/'score_cache').mkdir(parents=True,exist_ok=True)
    labels=score.label(ds,tasks)
    for a in arms:
        label=labels.get(('train',ds,result['db'],a['sql'],turns[a.get('turn',default_turn)]['gold']),score.ZERO)
        a['label']=label
    write(HERE/f'regression_scored_{ds}.json',result)

if __name__=='__main__':
    grade(DS)
