from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,json
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e434_field_roles'))
from score_experiments import trial,score_job,comparison
trial.SETDIRS.extend(E/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
def main():
    report={}
    for ds in ('sparc','cosql'):
        rows=trial.di.read(H/f'pool_{ds}.json');flat=[r for p in sorted((H/'dialogs').glob('mirror-'+ds+'-*.json')) for r in trial.di.read(p)]
        gen={(r['did'],r['tid']):r for r in flat}
        jobs=set()
        for r in rows:
            assert len(trial.fixtures(r['db']))==40
            for v in r['arms'].values():jobs.update(('train',ds,r['db'],s,r['gold']) for s in [v['sql'],*v['candidates']])
        with ProcessPoolExecutor(8) as ex:labs=dict(ex.map(score_job,sorted(jobs),chunksize=4))
        observations=Counter()
        for r in rows:
            packet=gen[r['did'],r['tid']];r['labels']={};r['slot']={};r['covered']={};r['input']={}
            for a,v in r['arms'].items():
                label=lambda s:labs['train',ds,r['db'],s,r['gold']]
                r['labels'][a]=label(v['sql']);r['slot'][a]=label(v['candidates'][2]);r['covered'][a]=any(label(s)['ts'] for s in v['candidates'])
                if a=='archive':continue
                evidence=packet['arms'][a]['evidence'];r['input'][a]=evidence
                if evidence:observations[a+'_own']+=1
                if len(evidence)==2:
                    observations[a+'_peer']+=1
                    observations[a+'_peer_'+evidence[1]['observation']['status']]+=1
                    observations[a+'_sql_shown']+=int('executed_SQL' in evidence[1])
        result=dict(turns=len(rows),dialogs=len(set(r['did'] for r in rows)),observations=observations,contrasts={})
        for a,b in [('plain','archive'),('own','plain'),('shared','own'),('sql','shared'),('shared','archive'),('sql','archive')]:
            result['contrasts'][a+'-'+b]=dict(final=comparison(rows,a,b),slot=comparison([dict(r,labels=r['slot']) for r in rows],a,b),
                coverage=[sum(r['covered'][a] and not r['covered'][b] for r in rows),sum(r['covered'][b] and not r['covered'][a] for r in rows)])
        trial.di.write(H/f'paired_{ds}.json',rows)
        report[ds]=result
    trial.di.write(H/'report.json',report)
if __name__=='__main__':main()
