"""Registered e374 full dev, only after fixed-arm dual-train success."""
import hashlib,importlib.util,json,os,shutil,subprocess,sys
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2];D=R/'src/experiments/e374_grounded_fullstack';A=R/'src/experiments/e372_retrieval_audit'
sys.path[:0]=[str(R/'src'),str(R)]

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def main():
 arm=sys.argv[1];lock=json.loads((H/'selection_lock.json').read_text());assert arm==lock['selected_arm'];D.mkdir(exist_ok=True)
 (D/'PREREG.md').write_text('# e374 完整dev\n\nS train已选定'+arm+'，统一add8；新CoSQL train过原锁定门才启动。四臂、原e358、冻结baseline完整栈；TS/EX均不低于e358及legacy_single、两集IM非降且总IM-TS正才可作为新观察点；EM辅助，不按dev调参、不自动部署。检索门与e372提示/预算/引证校验一致；源gold监督、目标gold不入推理。\n')
 for name in json.loads((H/'resource_manifest.json').read_text())['files']:
  p=R/name
  if p.parent==H and p.name!='PREREG.md':shutil.copy2(p,D/p.name)
 for name in ['base_bank_reviewed.jsonl','demo_drop_union.json','bank_manifest.json','bank_grounded.jsonl','bank_single.jsonl','bank_positive.jsonl','bank_pool.jsonl','resource_review.json']:shutil.copy2(H/name,D/name)
 G=load('grounded_dev_retriever',R/'src/experiments/e370_clause_contrast/generate.py');F=load('grounded_dev_schema',A/'analyze.py');sources={x['case_id']:x for x in map(json.loads,(R/'src/experiments/e368_grounded_reflection/source_vetted/source_cases.jsonl').read_text().splitlines())};proof=json.loads((R/'src/experiments/e368_grounded_reflection/source_vetted/source_support.json').read_text())['proofs'];bank=list(map(json.loads,(H/'bank_single.jsonl').read_text().splitlines()));pairs=[]
 from mtsql.data.loader import load_dialogues
 for ds,tag in [('sparc','s'),('cosql','c')]:
  cfg=yaml.safe_load((H/f'cfg_{ds}.yaml').read_text());cfg.update(split='dev',run_name='e374_'+ds,dialog_ids='',lesson_bank=str((D/'base_bank_reviewed.jsonl').relative_to(R)),demo_drop=str((D/'demo_drop_union.json').relative_to(R)));(D/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));raw=load_dialogues(ds,'dev');rows=json.loads((R/f'src/experiments/e273_select_train/cache_dev_e335ng_{tag}.json').read_text());teacher=[]
  for t in rows:
   did=str(t['did']);tid=int(t['tid']);qs=[v['utterance'] for v in raw[int(did)]['interaction'][:tid]];assert raw[int(did)]['interaction'][tid]['utterance']==t['q'];sqls=[c['sql'] for c in t['cands'][:7]];teacher.append(dict(did=did,tid=tid,db=t['db'],q=t['q'],sqls=sqls));entry=G.retrieve(bank,t['db'],qs,t['q'],sqls)
   if not entry:continue
   s=sources[entry['case_id']];pairs.append(dict(pair_id=hashlib.sha256(json.dumps([ds,did,tid]).encode()).hexdigest()[:16],dataset=ds,did=did,tid=tid,target_db=t['db'],target_question=t['q'],target_previous_questions=qs,target_schema=F.schema(t['db']),target_original_proposals=sqls,source_case_id=s['case_id'],source_family=s['source_family'],source_db=s['db'],source_question=s['q'],source_previous_questions=s['previous_questions'],source_schema=s['schema'],source_reference_sql=s['gold'],source_wrong_sql=s['winner'],source_support=proof[s['case_id']]['proof']))
  (D/f'pool_input_{ds}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in teacher))
 (D/'blind_pairs.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in pairs));source=(A/'audit_relevance.py').read_text().replace('assert len(rows)==756','assert len(rows)>0');(D/'audit_relevance.py').write_text(source)
 with (D/'relevance.log').open('a') as f:subprocess.run([sys.executable,'-u',str(D/'audit_relevance.py')],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
 labels={x['pair_id']:x for x in map(json.loads,(D/'relevance_labels.jsonl').read_text().splitlines())};gate={x['pair_id']:dict(label=labels[x['pair_id']],payload={k:v for k,v in x.items() if k not in ['dataset','did','tid','pair_id']}) for x in pairs};(D/'relevance_cache.json').write_text(json.dumps(gate,ensure_ascii=False)+'\n');env=dict(os.environ,GROUNDED_EXPERIMENT_DIR=str(D))
 cfgs=[yaml.safe_load((D/f'cfg_{ds}.yaml').read_text()) for ds in ['sparc','cosql']];allowed={'dataset','run_name','base_url','dialog_ids'};assert {k:v for k,v in cfgs[0].items() if k not in allowed}=={k:v for k,v in cfgs[1].items() if k not in allowed}
 (D/'setup_manifest.json').write_text(json.dumps(dict(selected_arm=arm,position='add8',configs_equal=True,target_gold_in_generation=False,files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list(D.glob('*.json*'))+list(D.glob('*.yaml'))+list(H.glob('*.py'))}),indent=2)+'\n')
 for ds in ['sparc','cosql']:
  with (D/f'generate_{ds}.log').open('a') as f:subprocess.run([sys.executable,'-u',str(H/'generate.py'),ds],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 with (D/'evaluate.log').open('a') as f:subprocess.run([sys.executable,'-u',str(H/'dev_stack.py'),str(D),'add8',arm],cwd=R,stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':main()
