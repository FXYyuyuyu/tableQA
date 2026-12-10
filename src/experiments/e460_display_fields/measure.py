from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
H=Path(__file__).resolve().parent;E=H.parent
sys.path.insert(0,str(E/'e434_field_roles'))
from score_experiments import trial,score_job,comparison
trial.SETDIRS.extend(E/e/'suite_extra' for e in ('e436_display_history','e437_sort_contract','e438_rowset_generation'))
read,write=trial.di.read,trial.di.write
def main():
    result={}
    for ds in ('sparc','cosql'):
        eligible={d['did'] for d in read(H/f'eligible_{ds}.json')}
        reference=read(E/'e433_projection_generation'/f'paired_train_{ds}.json')
        slots=read(E/'e448_cluster_scores'/f'calibration_{ds}.json')
        changed={(r['did'],r['tid']):r for r in read(H/f'pool_{ds}.json')}
        panel={d['did']:d for d in read(H/f'panel_mirror_{ds}.json')}
        labels=set()
        for r in changed.values():
            for a in r['arms'].values():
                for s in [a['sql'],*a['candidates']]:labels.add(('train',ds,r['db'],s,r['gold']))
        with ProcessPoolExecutor(8) as pool:cache=dict(pool.map(score_job,labels,chunksize=3))
        rows=[]
        for ref,cal in zip(reference,slots):
            did,j,db=ref['did'],ref['tid'],ref['db']
            if did not in eligible:continue
            item=dict(did=did,tid=j,db=db,q=ref['q'],labels={},slot={},covered={},trigger=bool(did in panel and panel[did]['facts'][j]))
            for arm in ('archive','plain','reminder','fields'):
                if (did,j) in changed:
                    r=changed[did,j];a=r['arms'][arm];score=lambda s:cache['train',ds,db,s,r['gold']]
                    item['labels'][arm]=score(a['sql']);item['slot'][arm]=score(a['candidates'][2])['ts'];item['covered'][arm]=any(score(s)['ts'] for s in a['candidates'])
                else:
                    item['labels'][arm]=cal['base'];item['slot'][arm]=cal['flags'][2];item['covered'][arm]=any(cal['flags'])
            assert item['labels']['archive']==cal['base'] and (cal['did'],cal['tid'])==(did,j)
            rows.append(item)
        write(H/f'paired_{ds}.json',rows)
        result[ds]={}
        for name,rr in [('outside',[r for r in rows if r['db']!='gas_company']),('motivation',[r for r in rows if r['db']=='gas_company'])]:
            if not rr:continue
            part=dict(turns=len(rr),dialogs=len({r['did'] for r in rr}),dbs=len({r['db'] for r in rr}),reads=sum(r['trigger'] for r in rr),affected_dialogues=len({r['did'] for r in rr if r['trigger']}),pairs={})
            for a,b in [('plain','archive'),('reminder','plain'),('fields','reminder'),('fields','archive')]:
                part['pairs'][a+'-'+b]=dict(final=comparison(rr,a,b),**{k:[sum(r[k][a] and not r[k][b] for r in rr),sum(r[k][b] and not r[k][a] for r in rr)] for k in ('slot','covered')})
            result[ds][name]=part
    write(H/'report.json',result)
if __name__=='__main__':main()
