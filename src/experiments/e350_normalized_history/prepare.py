#!/usr/bin/env python3
import copy,json,os,pickle,sys,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
os.chdir(ROOT);os.environ.update(UGROUND='1',IXPREF='1',NOJ2='1',NOR4PREF='1',UNCAST='1',R2_PREC='1',NP='8')
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]

def main():
 from eval.exec_eval import postprocess,remove_distinct
 norm=lambda s:remove_distinct(postprocess(s)) if s else s
 cache=pickle.loads((ROOT/'src/experiments/e347_binary_set/work_cache.pkl').read_bytes())
 cfgs={}
 for ds in ['sparc','cosql']:
  sys.argv=['prepare',ds,'train'];ns={'__name__':'frozen_selector'}
  source=(ROOT/'src/experiments/e339_diverse_prompts/div_eval.py').read_text().split('for nm in names:')[0]
  exec(compile(source,'frozen_div_eval','exec'),ns)
  S=ns['S'];base=ns['BASE'];old=S.exq
  for (kind,arg),v in cache.items():
   if kind=='execute' and not v['error']:
    sql,db=arg;S._E[(db,sql)]=v['value']
  raw=ns['W0'];nt=copy.deepcopy(base)
  for t in nt:
   for c in t['cands']:c['sql']=norm(c['sql']);c['raw']=norm(c['raw'])
  S.set_ctx(nt);new=[S.select(t,prune=False,use_route=False) for t in nt]
  feedback=[dict(did=str(t['did']),tid=int(t['tid']),db=t['db'],q=t['q'],raw=a['sql'],normalized=b['sql']) for t,a,b in zip(base,raw,new)]
  (HERE/f'feedback_{ds}.json').write_text(json.dumps(feedback,ensure_ascii=False,indent=2)+'\n')
  # The same generation/retrieval configuration on both datasets.
  import yaml
  cfg=yaml.safe_load((ROOT/'src/runs/e316r_e215d_e055fp_lessonfirst/config.yaml').read_text())
  cfg.update(run_name=f'e350_{ds}',dataset=ds,split='train',base_url=f'http://127.0.0.1:{8017 if ds=="sparc" else 8018}/v1',n_workers=8,max_tokens=4000,history_source='predicted',retrieval_exclude_same_db=True,first_turn_only=False,online_repair=False,history_repair=False,max_dialogs=0)
  # IDs follow the exact old mirrored dialogue order; runtime validates every q/db.
  cfg['dialog_ids']='src/experiments/e340_error_targeted/ids_sptr_all.json' if ds=='sparc' else 'src/experiments/e326_cosql_train_mirror/dialog_ids_600.json'
  assert (ROOT/cfg['dialog_ids']).exists(),cfg['dialog_ids']
  (HERE/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
  cfgs[ds]=dict(turns=len(feedback),teacher_sql_changes=sum(a['sql']!=b['sql'] for a,b in zip(raw,new)))
 (HERE/'preparation.json').write_text(json.dumps(cfgs,indent=2)+'\n');print(cfgs)
if __name__=='__main__':main()
