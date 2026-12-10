from belief import H,X,write,sys
from priors import read
from experiment import groups
from collections import Counter
import pickle
def run():
    cache=pickle.loads((H/'dev/work_cache.pkl').read_bytes())
    report={}
    for ds in ('sparc','cosql'):
        raw=read(next(X.glob('e273*/cache_dev_e335ng_'+ds[0]+'.json')))
        official=read(next(X.glob('e422*/paired_dev_'+ds+'.json')))
        panel={r['i']:r for r in read(H/f'panel_dev_{ds}.json')['rows']}
        data=read(H/f'online_dev_{ds}.json')
        stats=Counter();flips=[]
        for e in data['events']:
            i=e['i'];p=panel[i];gold=' '.join(raw[i-1]['gold'].strip('\t ;').split());db=p['db']
            labels=[]
            for a in p['prior']:
                key=('label',(ds,a['sql'] or 'SELECT *',gold,db))
                if key in cache:labels.append(cache[key]['value']['ts'])
                else:
                    sys.path.insert(0,str(next(X.glob('e434_*'))))
                    from score_experiments import score_job
                    labels.append(score_job(('dev',ds,db,a['sql'],gold))[1]['ts'])
            if not official[i-1]['after']['ts'] and labels[1]:
                stats['previous_submission_wrong_runner_right']+=1
                for a in ('blind','first','both'):
                    stats[a+'_slot_correct']+=int(e['aux'][a]);stats[a+'_final_correct']+=int(e['final'][a])
            if e['final']['first']!=e['final']['both']:flips.append(dict(e,previous=labels,previous_submission=official[i-1]['after']['ts']))
        report[ds]=dict(stats=stats,flips=flips)
    write(H/'dev_attribution.json',report)
if __name__=='__main__':run()
