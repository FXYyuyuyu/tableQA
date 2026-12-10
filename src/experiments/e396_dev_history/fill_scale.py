"""Insert the fully evaluated cross-model comparison into the author's table 3."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
p=D.parents[2]/'docs/paper/引言与相关工作_11-9修订.md'
a=json.loads((D/'scale/report.json').read_text())['datasets']
s=p.read_text()
marker='表 3 比较同一七链配置在三个基座上的表现。'
start=s.index(marker)
end=s.index('###### 4.2.3',start)
lines=[marker+'三个基座均从首轮重新生成完整对话，各链保留自己的预测历史。', '', '| 数据集 | 基座 | QM-EM | QM-EX | QM-TS | IM-EM | IM-EX | IM-TS | 候选覆盖率 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for ds,title in [('sparc','SParC'),('cosql','CoSQL')]:
 rows=json.loads((D/f'scale/paired_{ds}.json').read_text())
 for m in ['q4b','q8b','q14b']:
  v=a[ds][m]['metrics']
  values=[v[k] for k in ('QM-EM','QM-EX','QM-TS','IM-EM','IM-EX','IM-TS')]+[100*sum(r['arms'][m]['support']>0 for r in rows)/len(rows)]
  lines.append('| '+title+' | '+m[1:].upper()+' | '+' | '.join(f'{x:.2f}' for x in values)+' |')
for ds,title in [('sparc','SParC'),('cosql','CoSQL')]:
 v=[a[ds][m]['metrics'] for m in ('q4b','q8b','q14b')]
 lines+=['',f"{title} 上，从 4B 到 8B，逐轮 TS 的变化为 {v[1]['QM-TS']-v[0]['QM-TS']:+.2f} 个百分点，整段 TS 的变化为 {v[1]['IM-TS']-v[0]['IM-TS']:+.2f} 个百分点。从 8B 到 14B，两项差值分别为 {v[2]['QM-TS']-v[1]['QM-TS']:+.2f} 和 {v[2]['IM-TS']-v[1]['IM-TS']:+.2f} 个百分点。"]
p.write_text(s[:start]+'\n'.join(lines)+'\n\n'+s[end:])
