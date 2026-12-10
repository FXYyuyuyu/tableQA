"""Render checks, descriptive propagation and paired terminal submissions."""
from common479 import DATASETS,HERE,read

FIELDS=('QM-em','QM-ts','QM-ex','IM-em','IM-ts','IM-ex')
CONTRASTS=('conditions-control','results-control','runner_conditions-control','runner_results-control',
           'conditions-results','control-archive','conditions-archive','results-archive')


def ratio(x,y):
    return f'{100*x/y:.1f}%' if y else '—'


def pairs(values):
    return '/'.join(map(str,values))


def render():
    lines=['# e479 条件共享、传播与低置信再生成','',
           '## E1 上一轮状态与可触及的追问','',
           '| 训练集 | 分组 | 追问 | 最终答错 | 池有解未选中 | 七链全错 |',
           '|---|---|---:|---:|---:|---:|']
    categories=(('first_followup','首个追问'),('later_previous_correct','后续追问，上一轮提交对'),
                ('later_previous_wrong','后续追问，上一轮提交错'))
    for ds in DATASETS:
        d=read(HERE/f'e1_{ds}.json')
        for key,label in categories:
            p=d['parts'][key]
            lines.append('| '+' | '.join(map(str,[ds,label,p['turns'],p['selected_wrong'],p['covered_but_wrong'],p['all_wrong']]))+' |')
    lines+=['','| 数据集 | 全部追问中的错选可覆盖 | 前轮提交对，至少一条原生私有 SQL 错 | 错选可覆盖且符合前项 | 其中有槽连续两轮错 | 全池票差 ≤2 且错选可覆盖 |',
             '|---|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        d=read(HERE/f'e1_{ds}.json')
        a=read(HERE/f'e1_private_{ds}.json')['scope']
        row=[ds,d['parts']['all']['covered_but_wrong'],a['prev_correct_private_wrong'],
             a['covered_miss_prev_correct_private_wrong'],a['covered_miss_prev_correct_same_slot_twice_wrong'],
             d['parts']['all']['weak_margin_covered_miss']]
        lines.append('| '+' | '.join(map(str,row))+' |')
    lines+=['','历史正确性用槽在原生轨迹中实际携带的 SQL。下表是当前修复后候选 TS，由上一轮本槽原生 SQL 的 TS 分组。'
             '按各线索类型完整计数见 [SParC 逐槽](e1_private_sparc.json) 与 [CoSQL 逐槽](e1_private_cosql.json)。',
             '', '| 数据集 | P1 前对 / 前错 | P2 | P3 | P4 | P5 | P6 | P7 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        s=read(HERE/f'e1_private_{ds}.json')['slots']['all']
        row=[ds]+[' / '.join(ratio(x[k+'_repaired_current'],x[k+'_previous']) for k in ('correct','wrong')) for x in s]
        lines.append('| '+' | '.join(row)+' |')
    lines += ['', '前后正确性的关联可能同时受问题、库和链稳定性影响。35/37 是历史正确且至少一个私有状态错误的实际候选作用面。'
              '其中 29/34 个已有正确候选却选错，且至少一个槽在两轮都错，可考虑纠偏。','',
              '## E2 谓词和实体键','',
              '| 数据集 | 门 | 范围轮数 | 胜出簇可核验 | 正确胜簇被约束判违规 | 正确候补可翻转 | 若按最高票合格簇换选的净上界 |',
              '|---|---|---:|---:|---:|---:|---:|']
    for ds in DATASETS:
        for mode,label in [('e2','初版'),('e2_extended','扩展绑定')]:
            data=read(HERE/f'{mode}_{ds}.json')
            s=data['cohorts']['prior5:*']['either']
            row=[ds,label,s['turns'],s['decidable_selected_cluster'],s['false_selected_failed'],
                 s['true_opportunities'],f"{s['net_upper_pp']:+.2f} 点"]
            lines.append('| '+' | '.join(map(str,row))+' |')
    lines+=['','在允许先给部分违规票扣分的宽松诊断中，仍要求有已证实满足约束的候补正确槽。'
            '两集有用机会均为零。严格门内的绑定瓶颈见 [SParC 缺口](e2_gaps_sparc.json) 与 [CoSQL 缺口](e2_gaps_cosql.json)。','']
    lines+=['','E2 净上界未达到预定 +0.30 点，E3 硬/软投票停止。'
             '移除问句门和票门的敏感性检验计入同口径误剪。'
             '分线索和规则结果见 [SParC](e2_extended_sparc.json) 和 [CoSQL](e2_extended_cosql.json)。','',
             '## 低置信事实共享','',
             '冻结 P2–P6 的五槽，P1/P7 各读一个原库执行解释。两者收到领先/次簇的顺序以对话散列交换，'
             '隐藏票数和原 SQL。条件版本附上结构化条件摘要。首轮至倒数第二轮与未触发对话沿用已生成归档，'
             '实际生成只干预自然末轮。此对照用同次本地服务重生成的原模板与同批约束提示配对。'
             '正负输赢都计入，所有方法用冻结七链选择。','']
    for ds in DATASETS:
        e=read(HERE/f'e1_{ds}.json')
        r=e['first_wave']['1,7']
        n=r['eligible']
        lines.append(f"- {ds} 的全追问中，第一波低置信非空触发 {n} 轮。其中 {r['eligible_full_covered_miss']} 轮全池有解但未选中，"
                     f"{r['eligible_top_two_covered_miss']} 轮的正确候选在五槽前两簇中，{r['eligible_control_already_correct']} 轮原提交已经正确。")
    lines+=['','| 数据集 | P1/P7 合计独有追问 | 最低准确率槽 | 第一波非空领先正确率 2 票 | 3 票 | 4 票 | 末轮空簇领先 |',
             '|---|---:|---|---:|---:|---:|---:|']
    for ds in DATASETS:
        data=read(HERE/f'e1_{ds}.json')
        stats=data['first_wave']['1,7']
        weak_slot=min(enumerate(data['slots'],1),key=lambda item:item[1]['followup_correct'])
        surface=read(HERE/f'terminal_surface_{ds}.json')
        values=[ds,str(data['pairs']['1,7']['lost_native_coverage']),f"P{weak_slot[0]}"]
        for n in (2,3,4):
            k=f'nonempty_lead_{n}'
            values.append(ratio(stats[k+'_correct'],stats[k]))
        values.append(str(surface['empty_leader']['turns']))
        lines.append('| '+' | '.join(values)+' |')
    lines+=['','e478 两次误伤的实际五槽领先均只有两票（2–2–1 和 2–1–1–1）。'
             '因此四票屏障本身不会屏蔽它们。P1/P7 是保护 P2/P3/P5 后、对双训练追问联合覆盖影响最小的一对。','']
    paths={ds:HERE/f'terminal_report_{ds}.json' for ds in DATASETS}
    if all(p.is_file() for p in paths.values()):
        lines+=['','| 训练集 | 方法 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX | 七链覆盖 |',
                 '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for ds,p in paths.items():
            report=read(p)
            for a,result in report['arms'].items():
                vals=[f"{result['metrics'][x]:.2f}" for x in FIELDS]
                lines.append('| '+' | '.join([ds,a,*vals,f"{result['coverage']}/{report['turns']}"])+' |')
        lines+=['','| 数据集 | 对照 | 追问赢/输 | 整段赢/输 | ΔQM-TS | 逐轮 DB 配对 95% CI | 覆盖增/损 | 整段精确配对 p | 原错簇领先后改对 |',
                 '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for ds,p in paths.items():
            d=read(p)
            for a in CONTRASTS:
                s=d['comparisons'][a]
                lo,hi=s['ci'][2]
                w,l=s['metrics']['QM-ts']
                delta=100*(w-l)/d['turns']
                row=[ds,a,pairs(s['followup_ts']),pairs(s['metrics']['IM-ts']),f'{delta:+.2f}',
                     f'[{lo:.2f}, {hi:.2f}]',pairs(s['coverage']),f"{s['paired_exact_p']['IM-ts']:.3f}",
                     str(s['wrong_plurality_converted'])]
                lines.append('| '+' | '.join(row)+' |')
        lines+=['','置信区间以数据库分组为单位配对重采样。精确配对检验使用发生 TS 变化的对话。'
                 '单槽消融保留普通领先解释接收槽，只将次簇证据给另一槽。'
                 '各组实调数量、六项绝对分数及逐例变化见 [SParC](terminal_report_sparc.json) 和 [CoSQL](terminal_report_cosql.json)。']
    audits=[HERE/f'unseen_{ds}.json' for ds in DATASETS]
    if all(p.is_file() for p in audits):
        lines+=['','### 排除以前实调对话的复算','',
                '| 数据集 | 保留段数 | 触发末轮 | 条件与执行事实 QM / IM 赢输 | 仅执行事实 | 单槽条件 | 单槽执行事实 |',
                '|---|---:|---:|---:|---:|---:|---:|']
        for ds,p in zip(DATASETS,audits):
            audit=read(p)
            ref=audit['unseen_dialogues']
            values=[]
            for a in ('conditions','results','runner_conditions','runner_results'):
                q,i=(ref['effects'][a][m] for m in ('QM-TS','IM-TS'))
                values.append(f"{q['won']}–{q['lost']} / {i['won']}–{i['lost']}")
            lines.append('| '+' | '.join([ds,str(ref['dialogues']),str(ref['terminal_triggers']),*values])+' |')
        lines+=['','仅排除曾经实调的相同训练对话，保留相同数据库。新调用、输入与输出 token 见 [SParC](unseen_sparc.json) 与 [CoSQL](unseen_cosql.json)。']
    six=[HERE/f'six_{ds}.json' for ds in DATASETS]
    if all(p.is_file() for p in six):
        lines+=['','### 六槽确认后的单槽接收','',
                'SParC 结果出炉后固定，只在六个普通候选中仍有两组竞争解释时发给第七槽。保留的六个输出来自同一次终轮实验。','',
                '| 数据集 | 六槽确认触发 | 条件与事实 追问 / 整段赢输 | 仅执行事实 | 排除旧对话后条件与事实 |',
                '|---|---:|---:|---:|---:|']
        for ds,p in zip(DATASETS,six):
            sample=read(p)
            comps=sample['comparisons']
            def pair_line(name):
                a=comps[name]
                return pairs(a['question'])+' · '+pairs(a['dialogue'])
            row=[ds,str(sample['triggers']['applied']),pair_line('all_runner_conditions'),
                 pair_line('all_runner_results'),pair_line('unseen_dialogues_runner_conditions')]
            lines.append('| '+' | '.join(row)+' |')
        lines+=['','[SParC 逐例](six_sparc.json) · [CoSQL 逐例](six_cosql.json)']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    render()
