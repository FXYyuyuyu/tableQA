"""Exact unique coverage census of frozen deployed SParC dev seven-chain core."""
import os,json,pickle,copy
from pathlib import Path
from collections import Counter,defaultdict
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ['EXPERIMENT_OUT']=str(H)
ns={'__name__':'definitions_only','__file__':str(H.parent/'e345_dev_fullstack/run.py')}
exec(compile((H.parent/'e345_dev_fullstack/run.py').read_text(),'frozen_fullstack_definitions','exec'),ns)
import sel as S
rows=json.loads((H.parent/'e273_select_train/cache_dev_e335ng_s.json').read_text())
for t in rows:t['cands']=t['cands'][:7]
rows=ns['formal_candidates']('sparc',rows,S)
cache=pickle.loads((H.parent/'e389_sparc_dev_confirmation/dev/work_cache.pkl').read_bytes())
final=ns['load_predictions'](H.parent/'e383_baseline_interface/dev/pred_sparc_typed_select.sql',rows)
for t,f in zip(rows,final):
 for c in t['cands']:
  p=cache['label',('sparc',c['sql'] or 'SELECT *',t['gold'],t['db'])];assert not p['error'];c['labels']=p['value']
 p=cache['label',('sparc',f or 'SELECT *',t['gold'],t['db'])];assert not p['error'];t['final_labels']=p['value']
names=['think+词面检索','先规划','最小编辑','think+语义检索','no-think结构化','先定操作','自足改写']
report=dict(dataset='sparc',split='dev',turns=len(rows),dialogues=len({t['did'] for t in rows}),definition='Frozen e358 seven-chain core after original R1/R2/R4 preparation; static prediction coverage, not regenerated histories; P0-P6 slot IDs',metrics={},chains=[])
for metric in ['ts','ex','em']:
 supports=Counter(sum(c['labels'][metric] for c in t['cands']) for t in rows)
 report['metrics'][metric]=dict(support_distribution=dict(sorted(supports.items())),covered_turns=len(rows)-supports[0],all_wrong=supports[0],unique_total=supports[1])
for k,name in enumerate(names):
 entry=dict(slot=k,paper_id='P'+str(k+1),name=name,metrics={})
 for m in ['ts','ex','em']:
  unique=[t for t in rows if t['cands'][k]['labels'][m] and sum(c['labels'][m] for c in t['cands'])==1]
  by=defaultdict(list);without=defaultdict(list)
  for t in rows:
   by[str(t['did'])].append(any(c['labels'][m] for c in t['cands']))
   without[str(t['did'])].append(any(c['labels'][m] for j,c in enumerate(t['cands']) if j!=k))
  entry['metrics'][m]=dict(single_correct=sum(t['cands'][k]['labels'][m] for t in rows),unique_turns=len(unique),unique_first=sum(t['tid']==0 for t in unique),unique_follow=sum(t['tid']>0 for t in unique),unique_final_correct=sum(t['final_labels'][m] for t in unique),oracle_dialogues_lost_without=sum(all(v) and not all(without[did]) for did,v in by.items()),cases=[dict(did=t['did'],tid=t['tid'],db=t['db'],q=t['q'],sql=t['cands'][k]['sql'],final_correct=t['final_labels'][m]) for t in unique])
 report['chains'].append(entry)
for metric in ['ts','ex','em']:assert sum(c['metrics'][metric]['unique_turns'] for c in report['chains'])==report['metrics'][metric]['unique_total']
(H/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
lines=['# SParC dev七链独有正确覆盖','', '1203轮/422段，当前冻结e358原七链，原修复后core候选；e389完整官方dev标签缓存，unknown=0。P0–P6是代码槽号，论文P1–P7。','', '| 槽/链 | 单链TS正确 | 独有TS | 首轮/追问 | 独有EX | 独有TS中最终答对 | 移除后oracle全对对话损失 |','|---|---:|---:|---:|---:|---:|---:|']
for c in report['chains']:
 t=c['metrics']['ts'];lines.append(f'| P{c["slot"]} {c["name"]} | {t["single_correct"]} | {t["unique_turns"]} | {t["unique_first"]}/{t["unique_follow"]} | {c["metrics"]["ex"]["unique_turns"]} | {t["unique_final_correct"]} | {t["oracle_dialogues_lost_without"]} |')
lines+=['', 'TS支持数分布：'+json.dumps(report['metrics']['ts']['support_distribution']), '', '独有正确是该固定池中唯一正确，不是其它系统都答不出的新题。移除后的oracle损失是覆盖损失，不是重新投票的实际系统损失。最终答对不等于提交SQL逐字来自该槽，包含正式提交改写。','', '非独有仍可能具有重要共识支持作用；独有正确不是互补性的唯一判据。静态移除也不模拟移除链后历史重新演化。']
(H/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
