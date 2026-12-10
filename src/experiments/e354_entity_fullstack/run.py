#!/usr/bin/env python3
"""e345 frozen full stack, one preselected entity-count repair arm."""
import os,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(EXPERIMENT_OUT=str(H),EXPERIMENT_MODES='baseline,entity_count')
if not (H/'work_cache.pkl').exists():shutil.copy2(R/'src/experiments/e345_dev_fullstack/work_cache.pkl',H/'work_cache.pkl')
s=(R/'src/experiments/e345_dev_fullstack/run.py').read_text()
a=s.index('def apply_binary(');b=s.index('\ndef formal_candidates(',a)
fn='''def apply_binary(table,ds,layer):
    import importlib.util
    spec=importlib.util.spec_from_file_location('entity_count_rule',ROOT/'src/experiments/e353_entity_count/rule.py')
    rule=importlib.util.module_from_spec(spec);spec.loader.exec_module(rule)
    proofs=[]
    for i,t in enumerate(table):
        allsql=[c['sql'] for c in t['cands'] if c['sql']]
        for c in t['cands']:
            p=rule.structural(c['sql'],t['db'],t['q'])
            if p:p=rule.prove(c['sql'],p,t['db'],i,allsql)
            if not p:continue
            proofs.append(dict(dataset=ds,layer=layer,index=i,did=t['did'],tid=t['tid'],slot=c['slot'],db=t['db'],q=t['q'],before=c['sql'],after=p['sql'],evidence=p['proof'],entity=p['entity']))
            c['sql']=p['sql'];c['raw']=p['sql']
    return table,proofs

'''
s=s[:a]+fn+s[b:];s=s.replace('binary_signature','entity_count')
s=s.replace("mode in ['signature','entity_count']","mode in ['signature']")
__file__=str(R/'src/experiments/e345_dev_fullstack/run.py')
exec(compile(s,__file__,'exec'),globals())
