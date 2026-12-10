from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from collections import Counter
import json,hashlib,sys,pickle
import requests
from transformers import AutoTokenizer
H=Path(__file__).resolve().parent
E=H.parent
sys.path.insert(0,str(E/'e434_field_roles'))
from score_experiments import trial,score_job
read=trial.di.read
def digest(*args):return hashlib.sha256(json.dumps(args).encode()).hexdigest()
def main():
    tok=AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    cache=pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes())
    out={};jobdir=H/'scores';jobdir.mkdir(exist_ok=True)
    for ds in ('sparc','cosql'):
        archive=list(map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()))
        meta={m['db_id']:m for m in read(H.parents[2]/'data'/ds/'tables.json')}
        records={(r['did'],r['tid']):r for r in read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
        rows=[];dbs=set();requests_to_score={};labels=set()
        for d in sorted(archive,key=lambda d:digest('e458',ds,d['did'])):
            db=d['db'];did=d['did']
            if len(d['turns'])<2 or db in dbs or len(dbs)>=80:continue
            first=d['turns'][0]['arms']['independent'];second=d['turns'][1]['arms']
            if not 4<=first['votes']<=6:continue
            donor=first['winner'];raw=[c['pred_sql'] for c in first['chains']]
            recipients=[k for k,c in enumerate(second['sql_prev']['chains']) if c['history_intervened'] and raw[k]]
            if not recipients or not raw[donor]:continue
            dbs.add(db);m=meta[db];ts=m['table_names_original'];cols=m['column_names_original']
            sch='\n'.join(t+'('+', '.join(c for j,c in cols if j==i)+')' for i,t in enumerate(ts))
            sch+='\nForeign keys: '+', '.join(ts[cols[a][0]]+'.'+cols[a][1]+' = '+ts[cols[b][0]]+'.'+cols[b][1] for a,b in m['foreign_keys'])
            prompt=tok.apply_chat_template([dict(role='system',content='Write one SQLite query for the question. Output SQL only.'),dict(role='user',content=sch+'\nQuestion: '+first['chains'][0]['question'])],tokenize=True,add_generation_prompt=True,enable_thinking=False)
            keys={};before={};after={}
            for k in [donor,*recipients]:
                sql=raw[k];ids=tok.encode(sql,add_special_tokens=False);key=digest(prompt,ids)
                requests_to_score[key]=(prompt,ids);keys[k]=key;before[k]=('train',ds,db,sql,records[did,0]['gold']);labels.add(before[k])
            for mode in ['independent','sql_prev','block_prev']:
                gold=records[did,1]['gold'];after[mode]=[]
                for c in second[mode]['chains']:
                    s=cache[ds,c['pred_sql'],gold,db]['value']['sql'];job=('train',ds,db,s,gold);after[mode].append(job);labels.add(job)
            rows.append((db,did,donor,recipients,keys,before,after))
        def score(item):
            key,(prompt,ids)=item;f=jobdir/(key+'.json')
            if not f.exists():
                port=8017+int(key[:5],16)%2
                body=dict(model='Qwen3-8B',prompt=prompt+ids,max_tokens=1,temperature=0,prompt_logprobs=0)
                for attempt in range(3):
                    try:
                        r=requests.post(f'http://127.0.0.1:{port}/v1/completions',json=body,timeout=100);r.raise_for_status()
                        entries=r.json()['choices'][0]['prompt_logprobs'][len(prompt):]
                        assert len(entries)==len(ids)
                        vals=[v[str(i)]['logprob'] for v,i in zip(entries,ids)]
                        f.write_text(json.dumps(dict(mean=sum(vals[1:] or vals)/len(vals[1:] or vals),n=len(vals))));break
                    except Exception:
                        if attempt==2:raise
            return key,read(f)['mean']
        with ThreadPoolExecutor(16) as pool:scores=dict(pool.map(score,requests_to_score.items()))
        with ProcessPoolExecutor(8) as pool:flags={j:v['ts'] for j,v in pool.map(score_job,labels,chunksize=4)}
        stats=Counter();details=[]
        for db,did,donor,recips,keys,before,after in rows:
            lp=lambda k:scores[keys[k]]
            ts=lambda k:flags[before[k]]
            k=min(recips,key=lambda k:(lp(k),k));ctrl=min(recips,key=lambda k:digest(ds,did,k))
            stats['panels']+=1
            stats['donor_correct']+=ts(donor)
            base_next=[flags[s] for s in after['independent']]
            stats['uncovered_next']+=not any(base_next)
            for mode in ('sql_prev','block_prev'):
                possible=[j for j in recips if flags[after[mode][j]]]
                stats[mode+'_any_action_new_coverage']+=not any(base_next) and bool(possible)
                stats[mode+'_true_correction_new_coverage']+=not any(base_next) and ts(donor) and any(not ts(j) for j in possible)
            for j in recips:
                if ts(donor)!=ts(j):
                    stats['discordant']+=1;stats['rank_points']+=0.5 if lp(donor)==lp(j) else int((lp(donor)>lp(j))==ts(donor))
            if lp(donor)<=lp(k):continue
            event=dict(db=db,did=did,donor=donor,recipient=k,control=ctrl,donor_lp=lp(donor),recipient_lp=lp(k),next={})
            for name,j in [('lp',k),('control',ctrl)]:
                stats[name+'_prior_'+str(int(ts(donor)))+str(int(ts(j)))]+=1
                for mode in ('sql_prev','block_prev'):
                    base=[flags[s] for s in after['independent']];new=base.copy();new[j]=flags[after[mode][j]]
                    pref=name+'_'+mode
                    stats[pref+'_slot_win']+=new[j] and not base[j];stats[pref+'_slot_loss']+=base[j] and not new[j]
                    stats[pref+'_cover_win']+=any(new) and not any(base);stats[pref+'_cover_loss']+=any(base) and not any(new)
                    event['next'][pref]=[sum(base),sum(new)]
            details.append(event)
        out[ds]=dict(stats=stats,requests=len(scores),actions=details)
        (H/'report.json').write_text(json.dumps(out,indent=2));print(ds,len(rows),stats,flush=True)
if __name__=='__main__':main()
