"""Persist panel outcomes when the supervised background run completes."""
import json,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
for _ in range(360):
 p=H/'workflow_status.json';state=json.loads(p.read_text()) if p.exists() else {}
 if state.get('state')=='failed':raise RuntimeError(state)
 if state.get('state')=='complete':break
 time.sleep(30)
else:raise TimeoutError('Panel supervisor did not finish in 3h')
subprocess.run([sys.executable,str(H/'analyze_panel.py')],check=True)
r=json.loads((H/'panel_report.json').read_text());a=json.loads((H/'structure_cost_audit.json').read_text())
lines=['# e390 固定首轮面板结果','', 'SParC train诊断面板：76首轮（38七链全错＋38可覆盖），不报告完整train准确率或对话IM。TS采用既有冻结train suite代理，非dev正式确认。','', '| 单候选 | QM-EM | QM-TS | QM-EX | 新TS覆盖 | 编译失败 |','|---|---:|---:|---:|---:|---:|']
for m,x in r['chains'].items():lines.append('| '+m+' | '+' | '.join(f'{x["metrics"][k]:.2f}' for k in ['em','ts','ex'])+f' | {len(x["new_covered"])} | {x["compile_failures"]} |')
lines+=['','| 面板选择代理 | QM-EM | QM-TS | QM-EX | TS赢/输 |','|---|---:|---:|---:|---:|']
lines.append('| 原七链 | '+' | '.join(f'{r["baseline"][k]:.2f}' for k in ['em','ts','ex'])+' | — |')
for m,x in r['pools'].items():lines.append('| '+m+' | '+' | '.join(f'{x["metrics"][k]:.2f}' for k in ['em','ts','ex'])+f' | {x["wins"]}/{x["losses"]} |')
lines+=['',f'普通对照SQL相同：{r["ordinary_controls_identical"]}/76。', '结构/成本审计：'+json.dumps(a['structure_changed_vs_p6'])+'；'+json.dumps(a['cost']), '', '结构不同不等于语义正确；编译失败未删除；未按gold挑选分支。机制对照输入指令长度不同，成本见实际token统计。后续是否开展全轨迹，需要结合新增覆盖逐例审核和对照误伤判断。']
(H/'RESULTS_PANEL.md').write_text('\n'.join(lines)+'\n')
entry='\n\n### e390面板完成自动登记\n\n'+ '\n'.join(lines[2:])+'\n'
for f in ['docs/EXPERIMENT_LOG.md','docs/RESEARCH_LEDGER.md']:
 with (R/f).open('a') as out:out.write(entry)
print('Panel results and records persisted',flush=True)
