"""Audit historical sampling settings and token-measurement availability."""
import hashlib,json
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]
RUNS={'sparc':'e316r_e215d_e055fp_lessonfirst e318d_plan1 e316r_e139_edit e316r_e224d_e170_fix e316r_e139_e005 e313d_p5 e316r_e142_chainrw_bankv2'.split(),'cosql':'e316c_e055fp_lesson e318c_plan1 e316c_edit e316c_e170fix e316c_e005 e318c_a7ng e316c_chainrw'.split()}
report=dict(definition='Historical configuration/provenance audit, not actual total-token measurement',datasets={})
for ds,runs in RUNS.items():
 entries=[];cfgs=[];sampling=[];identity=None
 for run in runs+[('e316sc_' if ds=='sparc' else 'e316csc_')+'s'+str(i) for i in range(8)]:
  p=R/f'src/runs/{run}';cfg=yaml.safe_load((p/'config.yaml').read_text());cfgs.append(cfg);rows=list(map(json.loads,(p/'traces.jsonl').read_text().splitlines()));keys=[(str(t['dialog_id']),t['turn_id']) for t in rows];assert len(keys)==len(set(keys))==(1203 if ds=='sparc' else 1007)
  current_identity={(str(t['dialog_id']),t['turn_id'],t['db_id'],t['question']) for t in rows}
  if identity is None:identity=current_identity
  assert current_identity==identity,run
  if len(cfgs)>7:
   meta=json.loads((p/'sampling.json').read_text())
   assert (meta['temperature'],meta['top_p'],meta['top_k'],meta['seed'],meta['sync'])==(.6,.95,20,1000+len(cfgs)-8,False),run
   sampling.append(meta)
  usage=sum(any(k in t for k in ['usage','prompt_tokens','completion_tokens']) for t in rows)
  entries.append(dict(run=run,rows=len(rows),config_sha256=hashlib.sha256((p/'config.yaml').read_bytes()).hexdigest(),think=cfg['think'],max_tokens=cfg['max_tokens'],gen_mode=cfg['gen_mode'],records_with_usage=usage,records_with_think_tag=sum('<think>' in t['response'] for t in rows),resource_paths={k:cfg.get(k) for k in ['transition_k','transition_embed','lesson_bank','lesson_k','demo_drop','retrieval_exclude_same_db']}))
 ignore={'run_name','base_url','api_key_env','out_root'}
 p0=cfgs[0]
 diffs={}
 for entry,sc in zip(entries[7:],cfgs[7:]):
  differences={k:dict(pool_p0=p0.get(k),sc=sc.get(k)) for k in set(p0)|set(sc) if k not in ignore and p0.get(k)!=sc.get(k)}
  if differences:diffs[entry['run']]=differences
 report['datasets'][ds]=dict(runs=entries,sc_vs_pool_p0_config_differences=diffs,sampling_sidecars=sampling,question_identity_verified=True)
source=(R/'src/experiments/e316_paper_runs/sc_run.py').read_text()
assert 'temperature=0.6' in source and 'top_p=0.95' in source and 'top_k=20' in source and 'seed=1000 + k' in source
report['sampling']=dict(temperature=.6,top_p=.95,top_k=20,seeds=list(range(1000,1008)),source_sha256=hashlib.sha256(source.encode()).hexdigest(),caveat='These settings are in the historical runner; config.yaml alone does not encode them. They are not a new seeded replay verification.')
(H/'audit_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
for ds,v in report['datasets'].items():print(ds,'config differences',v['sc_vs_pool_p0_config_differences'],'usage_records',sum(x['records_with_usage'] for x in v['runs']))
