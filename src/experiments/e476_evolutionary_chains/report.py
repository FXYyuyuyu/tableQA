import json
from collections import defaultdict

import numpy as np
from policy import ARMS, HERE


def read(path):
    return json.loads(path.read_text())


def receiver_interval(cases):
    by_db=defaultdict(lambda: [0,0])
    for c in cases:
        new,old=c['receiver_ts']
        by_db[c['db']][0]+=int(new)-int(old)
        by_db[c['db']][1]+=1
    counts=np.array(list(by_db.values()))
    draw=np.random.default_rng(476).multinomial(len(counts),[1/len(counts)]*len(counts),size=10000)@counts
    return np.percentile(100*draw[:,0]/draw[:,1],[2.5,97.5])


def render():
    panels = read(HERE/'panels.json')
    audit = read(HERE/'dev_exposure.json')
    lines = ['# e476　七个固定生成槽的跨轮交互', '',
        '## 冻结双 train 面板', '',
        '每集按对话 ID 散列顺序取 24 个不同库，每库一段完整对话。六种方法从首轮开始使用 Qwen3-8B 重新生成，'
        '同一对话同一槽在所有臂固定使用同一服务。旧参考校准在 8017 和 8018 上分别匹配 1/6、6/6，所有面板因果差异均相对本次重生成对照。每槽只允许一次解码。'
        '评估采用冻结训练选择器、e422 提交检查及每库 40 个套件实例；TS 为训练镜像套件口径。', '',
        '| 数据集 | 方法 | QM-EM | QM-TS | QM-EX | IM-EM | IM-TS | IM-EX | 七链 TS 覆盖 | 追问赢/输 | 整段赢/输 | 覆盖增/损 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    reports = {ds:read(HERE/f'report_{ds}.json') for ds in panels}
    rates = ('QM-em','QM-ts','QM-ex','IM-em','IM-ts','IM-ex')
    for ds,r in reports.items():
        for arm in ARMS:
            a = r['absolute'][arm]
            idx = r['paired'].get(arm+'-independent')
            delta = [idx['followup_ts'], idx['counts']['IM-ts'], idx['coverage']] if idx else []
            lines.append('| ' + ' | '.join([ds,arm,*[f"{a['pool'][m]:.2f}" for m in rates],
                f"{a['coverage']}/{r['turns']}", *(['/'.join(map(str,v)) for v in delta] or ['—']*3)])+' |')
    lines += ['', 'x 只换供体 SQL。M1 精简历史并换入供体 SQL。M2 保留私有历史并附上两份 SQL 及样例。'
              'M3 对拥挤主簇的一个槽加粒度和成员检查。evo 对接收槽用 M2、对拥挤槽用 M3。', '',
              '## 共享与拥挤突变各自的增量', '',
              '| 数据集 | 对照 | 追问 TS 赢/输 | 整段 TS 赢/输 | ΔIM-TS 的 95% 配对区间（百分点） | 七链覆盖增/损 |',
              '|---|---|---:|---:|---:|---:|']
    passed = True
    for ds,r in reports.items():
        for name in ('evo-independent','evo-m3','evo-m2','m2-x'):
            d = r['paired'][name]
            interval = d['ci'][d['ci_order'].index('IM-ts')]
            cols = [ds,name,*(f'{v[0]}/{v[1]}' for v in (d['followup_ts'],d['counts']['IM-ts'])),
                    f'[{interval[0]:.2f}, {interval[1]:.2f}]', '/'.join(map(str,d['coverage']))]
            lines.append('| '+' | '.join(cols)+' |')
        d=r['paired']['evo-independent']
        w,l=d['counts']['IM-ts']
        g,h=d['coverage']
        passed &= w>l and g>=h
    lines += ['', '区间按数据库配对重采样 10,000 次。此面板每库一段。差异稀少时区间可能退化。', '',
        '## 调用与触发', '']
    for ds,r in reports.items():
        triggers = r['triggers']['evo']
        counts = r['calls']['evo']
        base = r['calls']['independent']
        lines.append(f"- {ds} 为 {r['dialogues']} 段、{r['turns']} 轮、{r['followups']} 个追问。"
                     f"每臂 {counts['logical']} 次逻辑调用。六臂合并后实际完成 {r['unique_completed_requests']} 个不同请求。"
                     f"主臂 M2/M3 槽次为 {triggers.get('m2',0)}/{triggers.get('m3',0)}。"
                     f"主臂输入/输出 token 为 {counts['prompt_tokens']:,}/{counts['completion_tokens']:,}，"
                     f"独立对照为 {base['prompt_tokens']:,}/{base['completion_tokens']:,}。")
    lines += ['', 'SParC 训练镜像的对话 188 第三个问题询问未通过测试的完成日期。独立臂七条链均未通过 TS。'
              '组合臂中，接受 M3 提示的 P6 改为关联课程注册表并输出 date_of_completion，成为该轮唯一通过 TS 的槽。'
              '冻结选择器仍输出 date_test_taken，该轮最终判错。']
    lines += ['', '阈值与停止条件见 [实验协议](PROTOCOL.md)。双集进入全量训练镜像的条件为主臂两集均整段 TS 净正且覆盖不降。'
              + ('本次达到该条件。' if passed else '本次未达到该条件，保留面板结论。'), '',
              '## 全 dev 历史轨迹的触发回查', '',
              '以下统计使用既有独立历史和全共享成对预测。新规则只读取独立臂上一轮的七条 SQL 来标记追问。'
              '这些交集刻画可触及的样本，因果收益见上面的重新生成面板。', '']
    for ds,st in audit.items():
        all_ = st['all']
        eligible=lambda key:st['receive'][key]+st['explore+receive'][key]
        lines.append(f"- {ds} 完整共享改对 {all_['shared_win']} 个追问，其中 {all_['shared_win_new_coverage']} 个有新覆盖。"
                     f"改错 {all_['shared_loss']} 个，其中 {all_['shared_loss_became_uncovered']} 个失去全部正确候选，"
                     f"{all_['shared_loss_still_covered']} 个仍有正确候选。弱链接收门触及 {eligible('shared_win')} 个旧收益轮。"
                     f"独立轨迹的探索槽在 {st['slot_explore']['next_sole_correct']} 个下一轮提供唯一正确候选。")
    lines += ['', '## 首个追问的一槽 SQL 交叉', '',
              '该补充比较使用 e392 对同一条提示的真实模型输出。入选的接收槽改读 C1 的 SQL，'
              '其余六槽沿用同轮独立臂。逐例核对接收槽历史指纹，C2 作供体时弃权。'
              '这是首个追问的确切反事实；这里的整段分母仅含自然两轮对话。旧生成器有二次解码回退，'
              '额外次数见机器可读结果。', '']
    for ds in panels:
        r=read(HERE/f'first_crossover_{ds}.json')
        cases=read(HERE/f'first_crossover_cases_{ds}.json')
        gains=[c for c in cases if c['receiver_ts']==[True,False]]
        already=sum(c['labels']['archive']['ts'] for c in gains)
        im=r['natural_two_turn_paired']['IM-ts']
        lo,hi=receiver_interval(cases)
        lines.append(f"- {ds} 共 {r['complete_first_followups']} 个首个追问，交叉 {r['triggered']} 次。"
                     f"接收候选 TS 改对/改错 {r['receiver_ts'][0]}/{r['receiver_ts'][1]}，"
                     f"按触发库配对重采样的接收候选 ΔTS 95% 区间为 [{lo:.2f}, {hi:.2f}] 个百分点。其间 {already}/{len(gains)} 个改对案例在独立臂已提交正确答案。"
                     f"七链提交改对/改错 {r['followup_selected_ts'][0]}/{r['followup_selected_ts'][1]}。"
                     f"自然两轮对话 {r['natural_two_turn_dialogues']} 段，IM-TS 赢/输 {im[0]}/{im[1]}。")
    lines += ['', 'e461 的 39/49 是完整系统仅错一轮、错在追问且池内无解的对话数。'
              '历史实验独立臂全部无解追问有 148/157 个。主峰票数、空集和单票都是可观测信号，正确性只用于事后评分。', '',
              '逐臂七个槽的六指标、同错对、实际选中新覆盖次数、逐库和逐例差异、服务 token 明细，'
              '见 [SParC](report_sparc.json) 和 [CoSQL](report_cosql.json)。原始触发分母见 [训练镜像](panels.json) 和 [开发集](dev_exposure.json)。']
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return passed


if __name__=='__main__':
    print('full_train_gate', render())
