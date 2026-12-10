#!/usr/bin/env python3
import json,os,shutil,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ.update(EXPERIMENT_OUT=str(H),EXPERIMENT_MODES='baseline,typed_select,parser_filter')
if not(H/'work_cache.pkl').exists():shutil.copy2(R/'src/experiments/e358_select_fullstack/work_cache.pkl',H/'work_cache.pkl')
sys.path[:0]=[str(R/'src'),str(R)]
from mtsql.gen.parser import extract_sql_block
from mtsql.gen.sql_guard import validate_sql
from functools import lru_cache
RUNS={'sparc':'e316r_e215d_e055fp_lessonfirst e318d_plan1 e316r_e139_edit e316r_e224d_e170_fix e316r_e139_e005 e313d_p5 e316r_e142_chainrw_bankv2'.split(),
      'cosql':'e316c_e055fp_lesson e318c_plan1 e316c_edit e316c_e170fix e316c_e005 e318c_a7ng e316c_chainrw'.split()}
@lru_cache(None)
def invalid(ds,did,tid,db,q,slot):
    run=RUNS[ds][slot]
    if run not in LOOKUP:
        LOOKUP[run]={(str(t['dialog_id']),int(t['turn_id'])):t for t in map(json.loads,(R/f'src/runs/{run}/traces.jsonl').read_text().splitlines())}
    tr=LOOKUP[run][(str(did),int(tid))];assert(tr['db_id'],tr['question'])==(db,q)
    source=tr['pred_sql'] if tr.get('assembled') else extract_sql_block((tr.get('response') or '').split('</think>')[-1])
    if not source and tr['pred_sql']:return False
    return not bool(validate_sql(source,R/f'data/sparc/database/{db}/{db}.sqlite').sql)
LOOKUP={}
s=(R/'src/experiments/e345_dev_fullstack/run.py').read_text()
s=s.replace('                S.set_ctx(table);S.exq=', '''                if mode=='parser_filter':
                    for layer in [table,core]:
                        for row in layer:
                            for candidate in row['cands']:
                                if invalid(ds,row['did'],row['tid'],row['db'],row['q'],candidate['slot']):
                                    candidate['sql']='';candidate['raw']=''
                S.set_ctx(table);S.exq=''')
s=s.replace('                plan=[]','''                if mode in ['typed_select','parser_filter']:
                    import importlib.util
                    spec=importlib.util.spec_from_file_location('parser_contract_selector',ROOT/'src/experiments/e357_contract_select/selector.py')
                    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
                    proxy_selector=mod.Selector(S);core_selector=mod.Selector(S)
                plan=[]''')
s=s.replace("info={};ch=S.select(t,prune=False,use_route=False,info=info)","info={};ch=proxy_selector.choose(t,info=info) if mode in ['typed_select','parser_filter'] else S.select(t,prune=False,use_route=False,info=info)")
s=s.replace("core_ch=S.select(core[i],prune=False,use_route=False)","core_ch=core_selector.choose(core[i]) if mode in ['typed_select','parser_filter'] else S.select(core[i],prune=False,use_route=False)")
s=s.replace("    report=dict(protocol='e345_dev_fullstack',datasets={})",'''    for ds in data:
        assert (HERE/f'pred_{ds}_typed_select.sql').read_bytes()==(ROOT/f'src/experiments/e358_select_fullstack/pred_{ds}_typed_select.sql').read_bytes()
    report=dict(protocol='e365_fullstack_parser_filter__TS_EX_primary',datasets={})''')
__file__=str(R/'src/experiments/e345_dev_fullstack/run.py');exec(compile(s,__file__,'exec'),globals())
