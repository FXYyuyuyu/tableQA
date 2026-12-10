#!/usr/bin/env python3
"""Keep a live status; publish full train results only when both datasets finish."""
import datetime,hashlib,json,time,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]

def read(p):
 try:return json.loads(p.read_text())
 except (OSError,json.JSONDecodeError):return {}

def main():
 while True:
  gen={ds:read(H/f'status_{ds}.json') for ds in ['sparc','cosql']};ev=read(H/'evaluation_status.json')
  state='complete' if ev.get('state')=='complete' else 'running'
  if any(v.get('state')=='failed' for v in gen.values()) or ev.get('state')=='failed':state='failed'
  snap=dict(state=state,updated_at=datetime.datetime.now().isoformat(),generation=gen,evaluation=ev)
  (H/'workflow_status.json').write_text(json.dumps(snap,indent=2)+'\n')
  if state=='complete':break
  if all(v.get('state')=='complete' for v in gen.values()) and ev.get('state')=='ready_to_aggregate':
   processes=subprocess.check_output(['ps','-eo','args'],text=True).splitlines()
   if not any(x.startswith('/home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -u src/experiments/e350_normalized_history/evaluate.py ') for x in processes):
    snap.update(state='evaluation_stopped',note='Read evaluate.log; full generation is preserved but no complete metric claim.')
    (H/'workflow_status.json').write_text(json.dumps(snap,indent=2)+'\n');return
  if state=='failed':return
  time.sleep(30)
 from error_correlations import augment
 report=augment(read(H/'report.json'));keys=['qm','im','first_qm','followup_qm','mean_double_fault_pct','mean_wrong_same_union_error_pct','mean_error_phi','mean_wrong_same_given_both_wrong_pct','new_covered_turns']
 text='# e350：三臂完整历史传播与入池验收\n\n已完成，两数据集同配置。own=自身历史，pool_raw=原池SQL写回，pool_norm=预处理池SQL写回；模型本轮自己生成的SQL才作候选，老师SQL只进入下一轮历史。完全相同提示共享响应，分叉后独立生成；详见PREREG与test_pairing.py。所有成绩为完整冻结train选择代理，不能冒充正式dev六指标。\n\n'
 for ds,d in report['datasets'].items():
  text+='## '+ds+'\n\n'
  for protocol,e in d.items():
   text+='### '+protocol+'\n\n| 单链方式 | QM-TS | IM-TS | 首轮 | 追问 | 双错均值% | 错并集同答% | 错误phi | 同错条件同答% | 新覆盖轮 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
   for mode,x in e['chains'].items():text+='| '+mode+' | '+' | '.join(f'{x[k]:.4f}' for k in keys)+' |\n'
   text+='\n| 入池方式 | QM-TS | IM-TS | ΔQM | ΔIM | 轮赢/输 | 段赢/输 |\n|---|---:|---:|---:|---:|---|---|\n'
   for mode,x in e['pools'].items():text+='| '+mode+' | '+' | '.join(f'{x[k]:.4f}' for k in ['qm','im','delta_qm','delta_im'])+f" | {x['turn_wins']}/{x['turn_losses']} | {x['dialogue_wins']}/{x['dialogue_losses']} |\n"
   text+='\n复制对照与基线见report.json，同位置全部7个复制对照完整保留。\n\n'
 text+='## 主臂验收\n\n'+str(report['gates'])+'。预定主臂位置：'+str(report['dev_position'])+'；未过门不再扫槽位/阈值。单链涨分、多样性或预处理静态收益不能代替池级/整段结果；有状态输出修复的e355/e356另计，不混入本实验。\n'
 costs={}
 for ds in ['sparc','cosql']:
  rows=[json.loads(l) for l in (H/f'dialogs_{ds}.jsonl').read_text().splitlines()];counts={}
  for row in rows:
   for k,v in row['request_counts'].items():counts[k]=counts.get(k,0)+v
  costs[ds]=counts
 text+='\n实际模型调用与共享调用：'+str(costs)+'。完成对话前被恢复丢弃的未完成请求见resume_checkpoint_1.json与归档日志，不混入完成轨迹成本。\n'
 (H/'README.md').write_text(text)
 paths=[H/f'{stem}_{ds}{ext}' for ds in ['sparc','cosql'] for stem,ext in [('cfg','.yaml'),('feedback','.json'),('dialogs','.jsonl')]]
 paths += list(H.glob('*.py'))+[H/'PREREG.md',H/'candidate_cache.pkl',H/'config_consistency.json']
 paths += [R/f'data/{ds}/train.json' for ds in ['sparc','cosql']]
 (H/'verification.json').write_text(json.dumps(dict(files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},request_cost=costs,complete=True),indent=2)+'\n')
 report['request_cost']=costs;(H/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':
 try:main()
 except Exception as exc:
  current=read(H/'workflow_status.json');current.update(state='summary_failed',error=repr(exc));(H/'workflow_status.json').write_text(json.dumps(current,indent=2)+'\n');raise
