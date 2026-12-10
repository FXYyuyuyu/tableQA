#!/usr/bin/env python3
import copy,json,os,pickle,sys,time
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2]
os.chdir(R);os.environ.update(UGROUND='1',IXPREF='1',NOJ2='1',NOR4PREF='1',UNCAST='1',R2_PREC='1',NP='8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path[:0]=[str(H),str(R/'src'),str(R/'src/experiments/e345_dev_fullstack')]
from probe import syntax,run,normalize
# Import initializer without importing another run.py by ambiguous module name.
import importlib.util
sp=importlib.util.spec_from_file_location('e345_bounded',R/'src/experiments/e345_dev_fullstack/run.py');bounded=importlib.util.module_from_spec(sp);sp.loader.exec_module(bounded)

def main():
    jobs=[];anats={};census={}
    for ds in ['sparc','cosql']:
        a=pickle.loads((R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl').read_bytes());anats[ds]=a
        history=defaultdict(list);stats=Counter()
        for i,t in enumerate(a['turns']):
            history[str(t['did'])].append(t['q']);cs=[]
            for k,s in enumerate(t['sqls']):
                spec=syntax(s,history[str(t['did'])]) if a['SG'][i][k] is not None else None
                cs.append(dict(slot=k,sql=s,syntax=spec))
                if spec:
                    stats['syntactic_candidates']+=1
                    for kind in spec['kinds']:stats[kind]+=1
            if any(c['syntax'] for c in cs):
                stats['eligible_turns']+=1;jobs.append(dict(dataset=ds,index=i,did=str(t['did']),tid=int(t['tid']),db=t['db'],candidates=cs))
        census[ds]=dict(stats)
    (H/'census.json').write_text(json.dumps(census,indent=2)+'\n');print('CENSUS',census,flush=True)
    cp=H/'probe_cache.pkl';cache=pickle.loads(cp.read_bytes()) if cp.exists() else {}
    todo=[j for j in jobs if (j['dataset'],j['index']) not in cache]
    with ProcessPoolExecutor(8,initializer=bounded.init_worker) as pool:
        for n,res in enumerate(pool.map(run,todo,chunksize=1),1):
            cache[(res['dataset'],res['index'])]=res
            if n%10==0:
                cp.write_bytes(pickle.dumps(cache));(H/'status.json').write_text(json.dumps(dict(state='probing',done=n,total=len(todo)),indent=2));print('PROBE',n,len(todo),flush=True)
    cp.write_bytes(pickle.dumps(cache));results=list(cache.values())
    (H/'proofs.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in results))
    ec=pickle.loads((R/'src/experiments/e347_binary_set/work_cache.pkl').read_bytes());report={'census':census,'datasets':{}}
    for ds in ['sparc','cosql']:
        sys.argv=['eval',ds,'train'];ns={'__name__':'frozen_selector'}
        source=(R/'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0];exec(compile(source,'frozen_div_eval','exec'),ns)
        S=ns['S'];base=ns['BASE'];a=anats[ds];flags={j['index']:{int(k) for k in j['flags']} for j in results if j['dataset']==ds}
        assert [[c['sql'] for c in t['cands']] for t in base]==[list(t['sqls']) for t in a['turns']]
        for (kind,arg),res in ec.items():
            if kind=='execute' and not res['error']:sql,db=arg;S._E[(db,sql)]=res['value']
        dsr={};ev=[];summ=Counter()
        for i,ks in flags.items():
            for k in ks:
                summ['flagged_candidates']+=1;summ['flagged_correct']+=bool(a['OK'][i][k]);summ['flagged_wrong']+=not a['OK'][i][k]
                summ['flags_in_original_winning_cluster']+=a['SG'][i][k]==a['w_sig'][i]
        for policy in ['raw','candidate']:
            pairs={}
            for action in ['baseline','filter']:
                table=copy.deepcopy(base);fallback=0
                for i,t in enumerate(table):
                    ks=flags.get(i,set());active={k for k,c in enumerate(t['cands']) if S.exq(c['sql'],t['db']) is not None}
                    keep_all=bool(ks) and active<=ks
                    if action=='filter' and keep_all:fallback+=1
                    for k,c in enumerate(t['cands']):
                        if action=='filter' and k in ks and not keep_all:c['sql']='';c['ok']=False
                        elif policy=='candidate':c['sql']=normalize(c['sql']);c['raw']=normalize(c['raw'])
                S.set_ctx(table);w,q,im,d=ns['score'](table);pairs[action]=(w,q,im,d)
                dsr[policy+'_'+action]=dict(qm=q,im=im,fallback=fallback)
            b,bq,bi,bd=pairs['baseline'];w,q,im,d=pairs['filter']
            flag=lambda xs:all(x[1] if isinstance(x,tuple) else x for x in xs)
            dsr[policy+'_filter'].update(delta_qm=q-bq,delta_im=im-bi,turn_wins=sum(x['ok'] and not y['ok'] for x,y in zip(w,b)),turn_losses=sum(y['ok'] and not x['ok'] for x,y in zip(w,b)),dialogue_wins=sum(flag(d[k]) and not flag(bd[k]) for k in bd),dialogue_losses=sum(flag(bd[k]) and not flag(d[k]) for k in bd))
            for i,(t,x,y) in enumerate(zip(base,b,w)):
                if x['sql']!=y['sql']:ev.append(dict(policy=policy,index=i,did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],before_sql=x['sql'],after_sql=y['sql'],before_ok=x['ok'],after_ok=y['ok']))
            if policy=='raw':
                same=[any(ok and sg==a['w_sig'][i] for ok,sg in zip(a['OK'][i],a['SG'][i])) and not a['WOK'][i] for i in range(len(base))]
                summ['original_same_cluster_headroom']=sum(same);summ['solved_original_same_cluster']=sum(s and bool(x['ok']) for s,x in zip(same,w))
        dsr['flag_summary']=dict(summ);dsr['unknown_probe_turns']=sum('unknown' in x for x in results if x['dataset']==ds)
        report['datasets'][ds]=dsr
        (H/f'changes_{ds}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in ev))
        print('RESULT',ds,json.dumps(dsr),flush=True)
    xs=[d['raw_filter'] for d in report['datasets'].values()]
    report['primary_train_gate']=all(x['delta_qm']>=0 and x['delta_im']>=0 for x in xs) and any(x['delta_im']>0 for x in xs)
    (H/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');(H/'status.json').write_text(json.dumps(dict(state='complete',train_gate=report['primary_train_gate']),indent=2)+'\n')
if __name__=='__main__':main()
