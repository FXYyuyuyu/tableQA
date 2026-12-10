"""Summarize the paired four-slot experiment and same-gate three-vote diagnostic."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
labels={'native3':'三链独立归档','native4':'四链独立归档','control4':'四链同批普通 P7','pulse4':'四链双解释共享','witness4':'四链字段角色共享','control3':'三票普通（门使用 P3）','pulse3':'三票共享（门使用 P3）','cards_on_witness4':'同字段门内双解释共享'}
pairs={'native4-native3':'独立四链 − 独立三链','control4-control3':'同批四票 − 三票（同门）','pulse4-control4':'四链双解释 − 同批普通','pulse3-control3':'三票双解释 − 同批普通（同门）','control4-native4':'同批普通 − 四链归档','witness4-control4':'四链字段 − 同批普通','cards_on_witness4-control4':'同字段门双解释 − 同批普通'}
lines=['# e529 三条私有供体与一条条件接收链','',
       '两个训练镜像使用相同配置。P1 绑定、P3 编辑、P6 操作映射各保留私有历史。P1、P6 当前结果均非空且不同，且 P3 以不同 AST 节点类型序列在原库复现其中之一时，P7 在首次触发追问读取两份匿名条件与执行摘要。不传票数。两项解释的正误用统一 TS 套件判定。四链的同批无消息臂和共享臂从同一 P7 私有前缀真实生成到段末。独立供体输出和未触发前缀使用真实归档。','',
       '字段臂在相同首次分歧时要求当前问句逐词命中列名（下划线分词），且该物理字段及子句角色同时出现在 P3 和所支持的解释中、另一个解释缺少它。单次只传一项。其他对话沿用同批无消息臂。三票同门回放仍使用 P3 决定触发，用于诊断多一票的影响。','']
for ds in ('sparc','cosql'):
    folder=HERE/ds
    r=read(folder/'results.json')
    diagnosis=read(folder/'diagnosis.json')
    gen=folder/'generation'
    requests=sum(1 for _ in (gen/'requests'/ds).glob('*.json'))
    lines += [f'## {ds}', '',f"{r['dialogs']} 段，{r['turns']} 轮，首次触发 {r['triggered']} 段，双解释及普通臂实际使用 {requests} 个唯一模型请求。", '',
              '| 配置 | QM-TS | IM-TS | 覆盖率 |','|---|---:|---:|---:|']
    for a in labels:
        s=r['scores'][a]
        lines.append('| '+' | '.join([labels[a],*(f"{s[k]}/{n} ({s[k]*100/n:.2f}%)" for k,n in [('qm',r['turns']),('im',r['dialogs']),('coverage',r['turns'])])])+' |')
    lines += ['','| 配对 | 逐轮赢/输 | 整段赢/输 | 覆盖增/损 | 整段差 95% 区间，百分点 |','|---|---:|---:|---:|---:|']
    for a,name in pairs.items():
        block=r['comparisons'][a];c=block['counts'];ci=block['ci_pp'][1]
        lines.append(f"| {name} | {c.get('qm_win',0)}/{c.get('qm_loss',0)} | {c['im_win']}/{c['im_loss']} | {c['coverage_gain']}/{c['coverage_loss']} | {ci[0]:.2f} 至 {ci[1]:.2f} |")
    lines+=['','| 追问门 | 轮数 | P1/P6 两解释都错 | 获 P3 支持的代表通过 TS |','|---|---:|---:|---:|']
    for a,name in [('P1_P6_split','两个结果不同'),('P3_agrees','P3 同结果'),('distinct_plan_agrees','P3 同结果且结构有别')]:
        c=diagnosis[a]
        lines.append(f"| {name} | {c['turns']} | {c['both_options_wrong']} | "+(str(c['supported_option_correct']) if a!='P1_P6_split' else '—')+' |')
    lines+=['']
    sym=read(folder/'symmetric'/'results.json')
    gates=read(folder/'symmetric'/'transfer_plan.json')['selected']
    lines+=['### 允许编辑链提供少数解释', '',
            f"首个结构有别的非空 2∶1 门覆盖 {len(gates)} 段，其中 {sum(x['kind']=='P3_minority' for x in gates.values())} 段由 P3 给出独有解释。P1 和 P6 结果一致时取 P1 为该簇代表。", '',
            '| 配置 | QM-TS | IM-TS | 覆盖 |','|---|---:|---:|---:|']
    for a in ('native3','native4','control4','pulse4'):
        z=sym['scores'][a]
        lines.append(f"| {labels[a]} | {z['qm']}/{sym['turns']} | {z['im']}/{sym['dialogs']} | {z['coverage']}/{sym['turns']} |")
    for a in ('pulse4-control4','control4-control3','pulse3-control3'):
        blk=sym['comparisons'][a];c=blk['counts'];ci=blk['ci_pp'][1]
        lines+=['',f"{pairs[a]}：逐轮 {c.get('qm_win',0)}/{c.get('qm_loss',0)}，整段 {c['im_win']}/{c['im_loss']}，覆盖 {c['coverage_gain']}/{c['coverage_loss']}。整段差的对话配对 bootstrap 95% 区间为 [{ci[0]:.2f}, {ci[1]:.2f}] 个百分点。"]
    base_rows=read(folder/'rows.json')
    newly=[r['arms']['native4'] for r in base_rows if any(r['arms']['native4']['ok']) and not any(r['arms']['native3']['ok'])]
    lines+=['',f"第四槽提供 {len(newly)} 个原三链均错的正确候选，常规四票最终选中其中 {sum(v['ts'] for v in newly)} 个。"]
    reserve=read(folder/'symmetric'/'reserve.json')
    lines+=['',f"附加选择端诊断。先看 P1/P6/P7 的修复后执行结果，只在三个核心槽无两条可执行结果相同时纳入 P3，重新运行冻结选择器与提交保护。所有生成、费用保持四槽。独立臂开放 {reserve['exposed']['native4']} 轮。", '',
            '| 对照 | 逐轮赢/输 | 整段赢/输 |','|---|---:|---:|']
    for key,title in [('vs_trio','条件计入 P3 的独立四链 − 原生三链'),('sharing','同一条件计票下的共享 − 普通')]:
        c=reserve[key];lines.append(f"| {title} | {c['qm_win']}/{c['qm_loss']} | {c['im_win']}/{c['im_loss']} |")
    tri=read(folder/'trio_rewrite.json')['counts']
    lines+=['',f"独立三链选择端核验：原问或显式回指的前问、自足改写与供体非空等值文本筛选互相佐证，而原提交和 P7 SQL 同时缺失字面值时才改选。触发 {tri['changed']} 轮，逐轮 {tri['qm_win']}/{tri['qm_loss']}，整段 {tri['im_win']}/{tri['im_loss']}。",'']
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
