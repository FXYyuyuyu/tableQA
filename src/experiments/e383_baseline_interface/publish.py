import json
from pathlib import Path
H=Path(__file__).resolve().parent
r=json.loads((H/'train_report.json').read_text());d=json.loads((H/'dev/report.json').read_text())
lines=['# e383 基线审计与修复重评（2026-11-16）','','28个冻结运行、38507条候选轮次：缺失0、重复0、身份错位0、终端query标签0。两类e381生成故障未污染冻结七链。另确认跨列value_snap会破坏已正确的Lewis等取值。默认改为按可证明目标列绑定的唯一大小写匹配；已精确命中、歧义、未支持语法不改。统一封装解析/完整性闸门已修，14项接口测试通过。','','本次为冻结原始模型历史上的候选输出修复及完整重选，未重新生成旧历史。旧轨迹与缓存原地不改，不能将结果称为模型读到修复历史后的新轨迹。31条生成层提交变化：S train14/C train1/S dev0/C dev16；所有9条旧parser来源重建均已核对，来源与旧value_snap结果精确对齐。value_census.json初扫的30条/9未还原是阶段记录，最终以value_changes.json及source_reconstruction_resolved.json为准。','','## 七链实际结果','','train为冻结选择代理+e358契约选择；dev为完整正式选择/提交栈。百分数。','', '|数据/划分|版本|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|','|---|---|---:|---:|---:|---:|---:|---:|']
for ds in ['sparc','cosql']:
 for mode in ['baseline','scoped_values']:
  m=r['datasets'][ds][mode]['selectors']['typed_select']['metrics'];lines.append('|'+ds+' train|'+mode+'|'+'|'.join(f'{m[k][z]:.4f}' for z in ['qm','im'] for k in ['em','ts','ex'])+'|')
for ds in ['sparc','cosql']:
 for mode in ['typed_select','typed_scoped_values']:
  m=d['datasets'][ds][mode]['metrics'];lines.append('|'+ds+' dev|'+mode+'|'+'|'.join(f'{m[z+"-"+k]:.4f}' for z in ['QM','IM'] for k in ['EM','TS','EX'])+'|')
lines+=['','S train TS/EX均2轮赢0输、1段赢0输；EM不变。C train持平。双dev全部六项持平，未超越e358。dev报告strict_improvement=true的参照是旧baseline(e336)，是原有e358契约收益，不能算此次取值修复新增。原core/e286/final和e358最终SQL均有精确复现断言。','','## 每条基线候选（train，输出修复后）','','|数据|槽|QM-EM|QM-TS|QM-EX|IM-EM|IM-TS|IM-EX|','|---|---|---:|---:|---:|---:|---:|---:|']
for ds in ['sparc','cosql']:
 for slot,m in r['datasets'][ds]['scoped_values']['single_candidates'].items():lines.append('|'+ds+' train|P'+slot+'|'+'|'.join(f'{m[k][z]:.4f}' for z in ['qm','im'] for k in ['em','ts','ex'])+'|')
lines+=['','完整单链修复前后见train_report.json；生成提交/修复后候选逐项损益见value_changes.json、train_candidate_events.json、dev/candidate_events.json。dev单链完整六指标本次未重新汇总，已复评所有发生变化的候选及全部系统最终答案。','','下一步e384：修复后原池首轮共错38段（原39中Lewis退出），S train全420首轮固定P6生成器，对比同预算自由改写/精简作用域状态，报告真新增覆盖和固定add8实际选中。首轮不算IM，不自动迁移CoSQL/dev。']
(H/'README.md').write_text('\n'.join(lines)+'\n')
(H/'workflow_status.json').write_text(json.dumps(dict(state='complete',audit='28 runs / 38507 candidate turns; no missing/tag corruption',train='complete, unknowns=0',dev='complete, e358 exactly reproduced; six metrics unchanged',history='static repair of frozen trajectories',next='e384_first_scope'),indent=2)+'\n')
