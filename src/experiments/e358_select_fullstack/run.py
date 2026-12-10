#!/usr/bin/env python3
import os,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(EXPERIMENT_OUT=str(H),EXPERIMENT_MODES='baseline,typed_select')
if not (H/'work_cache.pkl').exists():shutil.copy2(R/'src/experiments/e345_dev_fullstack/work_cache.pkl',H/'work_cache.pkl')
s=(R/'src/experiments/e345_dev_fullstack/run.py').read_text()
s=s.replace('                plan=[]','''                if mode=='typed_select':
                    import importlib.util
                    spec=importlib.util.spec_from_file_location('contract_selector',ROOT/'src/experiments/e357_contract_select/selector.py')
                    selector_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(selector_module)
                    proxy_selector=selector_module.Selector(S);core_selector=selector_module.Selector(S)
                preserved_pool=tuple(tuple(c['sql'] for c in t['cands']) for t in table)
                preserved_core=tuple(tuple(c['sql'] for c in t['cands']) for t in core)
                plan=[]''')
s=s.replace("info={};ch=S.select(t,prune=False,use_route=False,info=info)","info={};ch=proxy_selector.choose(t,info=info) if mode=='typed_select' else S.select(t,prune=False,use_route=False,info=info)")
s=s.replace("core_ch=S.select(core[i],prune=False,use_route=False)","core_ch=core_selector.choose(core[i]) if mode=='typed_select' else S.select(core[i],prune=False,use_route=False)")
s=s.replace('                plans[ds][mode]=plan','''                assert preserved_pool==tuple(tuple(c['sql'] for c in t['cands']) for t in table)
                assert preserved_core==tuple(tuple(c['sql'] for c in t['cands']) for t in core)
                if mode=='typed_select':
                    with (HERE/'selection_events.jsonl').open('a') as f:
                        for layer,instance in [('core',core_selector),('representative',proxy_selector)]:
                            for event in instance.events:f.write(json.dumps(dict(dataset=ds,layer=layer,**event),ensure_ascii=False)+'\\n')
                plans[ds][mode]=plan''')
# A replay must not append duplicate selection events.
(H/'selection_events.jsonl').write_text('')
__file__=str(R/'src/experiments/e345_dev_fullstack/run.py')
exec(compile(s,__file__,'exec'),globals())
