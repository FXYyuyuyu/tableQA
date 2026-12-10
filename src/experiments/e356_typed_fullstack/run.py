#!/usr/bin/env python3
import os,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(EXPERIMENT_OUT=str(H),EXPERIMENT_MODES='baseline,typed_reference')
if not (H/'work_cache.pkl').exists():shutil.copy2(R/'src/experiments/e345_dev_fullstack/work_cache.pkl',H/'work_cache.pkl')
s=(R/'src/experiments/e345_dev_fullstack/run.py').read_text();a=s.index('def apply_binary(');b=s.index('\ndef formal_candidates(',a)
fn='''def apply_binary(table,ds,layer):
    spec=importlib.util.spec_from_file_location('typed_reference_rule',ROOT/'src/experiments/e355_typed_reference/rule.py')
    rule=importlib.util.module_from_spec(spec);spec.loader.exec_module(rule)
    return rule.apply_table(table,ds,layer)

'''
s=s[:a]+fn+s[b:];s=s.replace('binary_signature','typed_reference').replace("mode in ['signature','typed_reference']","mode in ['signature']")
__file__=str(R/'src/experiments/e345_dev_fullstack/run.py')
exec(compile(s,__file__,'exec'),globals())
