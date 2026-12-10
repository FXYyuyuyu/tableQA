"""Matched selector controls on the e358 formal seven-slot pools, using the frozen submission rewrites."""
import importlib.util
import json
import os
import pickle
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
ROOT=OUT.parents[2]
os.environ['EXPERIMENT_OUT']=str(OUT)
spec=importlib.util.spec_from_file_location('frozen_core',EXPS/'e345_dev_fullstack/run.py')
core=importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
sys.path.insert(0,str(EXPS/'e396_dev_history'))
from audit_chapter import read,paired
from summarize import counts
import sel as S

def winning_slot(slots,keys):
    groups=defaultdict(list)
    for i in slots:groups[keys[i]].append(i)
    return max(groups.values(),key=lambda g:(len(g),-g[0]))[0] if groups else 0

def main():
    cache=pickle.loads((EXPS/'e396_dev_history/history/work_cache.pkl').read_bytes())
    sys.path.insert(0,str(EXPS/'e158_calibration_hints'))
    from h1_rule import rewrite as h1b
    rw={}
    source=(EXPS/'e316_paper_runs/em_rewrite_abl.py').read_text().split('split = sys.argv[1]')[0]
    exec(compile(source,'frozen_submission_rewrite','exec'),rw)
    @lru_cache(None)
    def submit(s,q,db):
        s=h1b(s,q,True) or s
        s=rw['rewrite'](s,db) or s
        return h1b(s,q,True) or s
    report={}
    for ds in ('sparc','cosql'):
        raw=read(EXPS/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
        for r in raw:r['cands']=r['cands'][:7]
        rows=core.formal_candidates(ds,raw,S)
        ref=read(EXPS/'e396_dev_history/history'/f'paired_{ds}.json')
        baseline=core.load_predictions(EXPS/'e358_select_fullstack'/f'pred_{ds}_typed_select.sql',rows)
        before_rewrite=core.load_predictions(EXPS/'e334_witness_chain'/f'pred_e335ng_{ds[0]}_X.sql',rows)
        for event in map(json.loads,(EXPS/'e358_select_fullstack/selection_events.jsonl').read_text().splitlines()):
            if event['dataset']==ds and event['layer']=='core' and event['before']!=event['after']:
                i=event['index']
                assert before_rewrite[i]==event['before']
                before_rewrite[i]=event['after']
        paired_rows=[];events=[];no_group=0
        for r,t,b,original in zip(rows,ref,baseline,before_rewrite):
            assert (r['did'],r['tid'],r['db'])==(t['did'],t['tid'],t['db'])
            sql=[c['sql'] or '' for c in r['cands']]
            gold=' '.join(r['gold'].strip('\t ;').split());db=r['db']
            def label(s):
                key=('label',(ds,s or 'SELECT *',gold,db))
                if key not in cache:
                    _,cache[key]=core.pool_job(key)
                result=cache[key]
                assert not result['error'],(ds,r['did'],r['tid'],result['error'])
                return result['value']
            arms={'full':t['arms']['typed_select']}
            assert len(sql)==7 and label(b)==arms['full']['final']
            flags=[label(s)['ts'] for s in sql]
            assert flags==arms['full']['slots']
            sigs=[]
            for s in sql:
                e=cache['execute',(s,db)] if s else {'value':None,'error':None}
                assert not e['error']
                sigs.append(e['value']['sig'] if e['value'] else None)
            valid=[i for i,s in enumerate(sigs) if s is not None]
            text=[i for i,s in enumerate(sql) if s]
            picks={'text':winning_slot(text,sql),'valid_text':winning_slot(valid,sql),'execution':winning_slot(valid,sigs),'p1':0}
            assert submit(original,r['q'],db)==b,(ds,r['did'],r['tid'])
            chosen_execution=cache.get(('execute',(original,db)))
            if chosen_execution is None:
                _,chosen_execution=core.pool_job(('execute',(original,db)))
            assert not chosen_execution['error']
            same=[i for i in valid if chosen_execution['value'] is not None and sigs[i]==chosen_execution['value']['sig']]
            picks['fixed_group']=min(same) if same else None
            no_group+=not same
            entry={}
            for name,k in picks.items():
                s=b if k is None or r['q'].strip()=='* I have left the chat *' else submit(sql[k] or 'SELECT *',r['q'],db)
                lab=label(s)
                slots=[flags[0]] if name=='p1' else flags
                arms[name]=dict(final=lab,slots=slots,support=sum(slots))
                entry[name]=dict(slot=k+1 if k is not None else None,submitted=s,ts=lab['ts'])
            events.append(dict(did=r['did'],tid=r['tid'],db=db,variants=entry))
            paired_rows.append(dict(did=r['did'],tid=r['tid'],db=db,arms=arms))
        assert len(paired_rows)==len(ref)==len(raw)==len(baseline)
        metrics={}
        for name in arms:
            a,_=counts(paired_rows,name);v=a.sum(axis=0)
            metrics[name]=dict(coverage=100*v[1]/v[4],qm=100*v[2]/v[4],im=100*v[3]/v[5])
        comparisons=[('full','p1'),('full','text'),('execution','valid_text'),('full','execution'),('valid_text','text'),('full','fixed_group')]
        report[ds]=dict(metrics=metrics,no_matching_group=no_group,paired={f'{a}-{b}':paired(paired_rows,a,b) for a,b in comparisons})
        print(ds,metrics,flush=True)
        (OUT/f'choices_{ds}.json').write_text(json.dumps(events))
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
