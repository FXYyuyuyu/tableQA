"""Score the existing representative of each tied top execution cluster on the current seven-slot pools."""
from pathlib import Path
import sys,json,pickle
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict,Counter
import requests
from recipients import H,E,digest,read,AutoTokenizer,trial
sys.path.insert(0,str(E/'e448_cluster_scores'))
import rank
from score_experiments import comparison
def main():
    out={};tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    cache=pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes())
    import os
    os.chdir(H.parents[2])
    systems=rank.E.load_frozen()
    for ds in ('sparc','cosql'):
        S=systems[ds]['S'];records=read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json');S.set_ctx(records)
        cal=read(E/'e448_cluster_scores'/f'calibration_{ds}.json')
        selected=read(E/'e392_history_factorial'/f'selected_{ds}_independent.json')
        canon=read(E/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        archive={d['did']:d for d in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        schema={}
        for m in read(H.parents[2]/'data'/ds/'tables.json'):
            tables=m['table_names_original'];cols=m['column_names_original']
            schema[m['db_id']]='\n'.join(t+'('+', '.join(c for j,c in cols if j==i)+')' for i,t in enumerate(tables))+'\nForeign keys: '+', '.join(tables[cols[a][0]]+'.'+cols[a][1]+' = '+tables[cols[b][0]]+'.'+cols[b][1] for a,b in m['foreign_keys'])
        jobs={};candidates={};directory=H/'tiescores';directory.mkdir(exist_ok=True)
        for i,(r,c,s,f) in enumerate(zip(records,cal,selected,canon)):
            db=r['db'];cs=[];groups=defaultdict(list)
            if not r['tid']:history=[]
            for k,tr in enumerate(archive[r['did']]['turns'][r['tid']]['arms']['independent']['chains']):
                pkt=cache[ds,tr['pred_sql'],r['gold'],db]['value'];sql=pkt['sql'];assert sql==c['sqls'][k]
                v=pkt['executions'].get(sql)
                if v:
                    S._E[db,sql]=v;groups[v['sig']].append(dict(slot=k,sql=sql,r4=pkt['r4']))
            top=[g for g in groups.values() if len(g)==max(map(len,groups.values()))]
            if len(top)>1 and any(any(v['slot']==s['slot'] for v in g) for g in top):
                reps=[next((v for v in g if v['slot']==s['slot']),None) or S.stage2(g,db,ctx=r.get('ctx')) for g in top]
                prompt=tok.apply_chat_template([dict(role='system',content='Write one SQLite query for the question. Output SQL only.'),dict(role='user',content=schema[db]+'\n'+'\n'.join(history+['Question: '+r['q']]))],tokenize=True,add_generation_prompt=True,enable_thinking=False)
                candidates[i]=[]
                for rep in reps:
                    ids=tok.encode(rep['sql'],add_special_tokens=False);key=digest(prompt,ids);jobs[key]=(prompt,ids);candidates[i].append((key,rep['slot']))
            history.extend(['Question: '+r['q'],'SQL: '+f['sql']])
        def score(item):
            key,(p,ids)=item;path=directory/(key+'.json')
            if not path.exists():
                for attempt in range(3):
                    try:
                        res=requests.post('http://127.0.0.1:'+str(8017+int(key[:5],16)%2)+'/v1/completions',json=dict(model='Qwen3-8B',prompt=p+ids,max_tokens=1,temperature=0,prompt_logprobs=0),timeout=120);res.raise_for_status()
                        entries=res.json()['choices'][0]['prompt_logprobs'][len(p):];assert len(entries)==len(ids)
                        vals=[v[str(j)]['logprob'] for v,j in zip(entries,ids)][1:];path.write_text(json.dumps(sum(vals)/len(vals)));break
                    except Exception:
                        if attempt==2:raise
            return key,read(path)
        with ThreadPoolExecutor(20) as pool:lp=dict(pool.map(score,jobs.items()))
        rows=[];pairs=points=changes=0
        for i,(r,f,c,s) in enumerate(zip(records,canon,cal,selected)):
            old=s['slot'];best=old;db=r['db']
            if i in candidates:
                options=candidates[i];best=max(options,key=lambda v:(lp[v[0]],v[1]==old,-v[1]))[1];changes+=best!=old
                for a,k in options:
                    for b,j in options:
                        if c['flags'][k] and not c['flags'][j]:pairs+=1;points+=(lp[a]>lp[b])+.5*(lp[a]==lp[b])
            if not r['tid']:state=None
            sql,state,_=rank.submit(r['q'],c['sqls'][best],H.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),state)
            labels=c['base'] if sql==f['sql'] else trial.labels(('train',ds,db,sql,r['gold']))[1]
            rows.append(dict(did=r['did'],tid=r['tid'],db=db,labels=dict(base=c['base'],lp=labels)))
        out[ds]=dict(tied=len(candidates),changes=changes,requests=len(jobs),discordant=pairs,rank_points=points,paired=comparison(rows,'lp','base'))
        (H/'ties.json').write_text(json.dumps(out,indent=2));print(ds,out[ds],flush=True)
if __name__=='__main__':main()
