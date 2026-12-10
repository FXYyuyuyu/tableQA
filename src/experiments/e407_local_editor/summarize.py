from common import *

LABELS={'fresh':'原 P3（同期重生成）','copy':'直接复制六链起点','rewrite':'整句重写','local':'局部编辑（含前史）',
        'masked':'局部编辑（屏蔽前史）','local_guard':'局部编辑 + 学习准入'}


def main():
    result=read(OUT/'report.json')
    cost=read(OUT/'cost.json')
    diagnosis=read(OUT/'diagnosis.json')
    lines=['# e407　固定七槽的本轮候选编辑','',
           '在 e392 双训练子集按数据库分区，75 库供生成示范，34 库供证据准入校准，30 库供最终比较。两集同名库只进入一个分区。Qwen3-8B 参数冻结，三种新编辑器按同一问句检索同一组训练示范。库中有 1,447 条保留、195 条投影修正、89 条筛选修正。仅证据准入层拟合逻辑回归。原七链、确定性修正及选择代理沿用之前研究设置。这批训练轨迹曾用于发现问题，不属于此前无人查看的测试库。','',
           '每轮取另外六链最大原库结果簇的最早槽作编辑起点，P3 槽每个新臂调用模型一次。返回保留或核验失败时，该槽重复起点。原 P3 自行生成。无显式前史臂的起点仍来自有历史的六链，消融衡量的是给编辑器额外提供上一问和本臂上一轮 SQL 的效果。','',
           '## 确认库上的实际提交','',
           '六项指标和覆盖率均为百分数。赢/输相对同期原 P3，依次报告轮和段。每个实验臂都从空历史处理完整对话。','',
           '|训练留出集|配置|覆盖|QM-EM|QM-EX|QM-TS|IM-EM|IM-EX|IM-TS|轮赢/输|段赢/输|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for ds in SETS:
        dsout=result['datasets'][ds]
        n=cost[ds]['test']['turns']
        for a,label in LABELS.items():
            r=dsout[a+'-base'];c=r['counts']
            lines.append('| '+' | '.join([ds,label,f"{100*c['coverage']/n:.2f}",*[f'{v:.2f}' for v in r['score']],
                f"{c['turn_wins']}/{c['turn_losses']}", f"{r['dialog_wins']}/{r['dialog_losses']}"])+' |')
    lines+=['','## 将覆盖、选中和整段收益分开','',
           '|数据集|比较（前者减后者）|覆盖新增/丢失（轮）|新增覆盖且选中（轮）|ΔQM-TS [95% 区间]|ΔIM-TS [95% 区间]|整段净增/持平/净减库|',
           '|---|---|---:|---:|---:|---:|---:|']
    for ds in SETS:
        for pair in ('local-fresh','local-rewrite','local-masked','local-copy','local_guard-local'):
            a,b=pair.split('-')
            r=result['datasets'][ds][pair];c=r['counts']
            def ci(k):
                return f"{r['delta'][k]:+.2f} [{r['ci'][k][0]:+.2f}, {r['ci'][k][1]:+.2f}]"
            lines.append('| '+' | '.join([ds,LABELS[a]+' 对 '+LABELS[b],f"{c['coverage_gain']}/{c['coverage_loss']}",
                         str(c['new_and_selected']),ci(2),ci(5),'/'.join(map(str,r['databases_wtl']))])+' |')
    lines+=['','区间按库配对重采样 10,000 次，单位为百分点。新增覆盖且选中表示对照的七链全错、本臂出现正确候选且最终提交正确。完整报告还含各臂 P3 槽本身的六项指标与所有准入变体。','',
            '## 哪个环节限制了局部编辑','']
    for ds in SETS:
        d=diagnosis[ds]['counts']
        lines.append(f"- {ds} 原七链有 {d['uncovered']} 轮全错。选定的六链起点中，{d['uncovered_seed_near']} 轮与参考仅相差一个允许修改的子句块，其中 {d['uncovered_seed_near_edited']} 轮实际执行了局部改写，{d['uncovered_seed_near_fixed']} 轮的新槽通过 TS。相对直接保留起点，局部编辑槽改对 {d['seed_wrong_to_correct']} 轮、改错 {d['seed_correct_to_wrong']} 轮。")
    f=result['calibration']
    lines+=['',f"准入校准使用两集共 63 段、206 轮。三个新臂的已接受编辑与起点中，共有 {f['n']} 个正误不同的臂次，其中新 SQL 独对 {f['positive']} 个。相同轮次在不同臂可以重复计入。",'',
            '## 计算开销与复现','',
            '|数据集|替换槽|调用数|输入 token 合计|输出 token 合计|平均请求耗时（秒）|',
            '|---|---|---:|---:|---:|---:|']
    for ds in SETS:
        c=cost[ds]['test']
        for a in ('fresh','rewrite','local','masked'):
            v=c['fresh_p3'] if a=='fresh' else c['arms'][a]['cost']
            lines.append(f"| {ds} | {LABELS[a]} | {v['calls']} | {v['prompt']} | {v['completion']} | {v['mean_seconds']:.2f} |")
        six=c['other_six']
        lines.append(f"| {ds} | 共用其余六槽（归档） | {six['calls']} | {six['prompt']} | {six['completion']} | {six['mean_seconds']:.2f} |")
    lines+=['','六槽归档含历史配置的直接回退调用，SParC 多 3 次、CoSQL 多 21 次，各臂相同。六槽行的均值按槽统计，回退耗时计入所属槽。原 P3 与替换槽均为每轮一次请求。请求延迟包含并发排队，不是用户端整轮延迟；新编辑器等待另外六链提供起点，部署时需单独测量这部分串行等待。','',
           f"三个新臂共完成 2,970 个逻辑槽调用，复用请求后实际发送 {cost['physical_requests']} 个。另在同服务实际重生成原 P3 的 784 轮。核对了每轮请求摘要、响应全文和 SQL，及原选择代理回放后的提交与标签。训练规模与开发集主表分开。",'',
           '[实验协议](./PROTOCOL.md) · [六项结果与区间](./report.json) · [开销与分库清单](./cost.json) · [逐例诊断](./diagnosis.json)']
    lines[2:2]=['**实验决策。** 保留原 P3。带历史局部编辑在两个训练留出集各净少答对一段，均未通过预注册的开发集确认条件。整句重写与局部编辑的 IM 相同；显式历史在 SParC 净损一段，在 CoSQL 持平。','']
    lines[lines.index('## 计算开销与复现'):lines.index('## 计算开销与复现')]=[
        'SParC 的 9 个可单块修正的起点中，模型有 7 次交回同结构 SQL、2 次明确保留；这 9 轮均在字段核验之前就已保留原预测。CoSQL 的 11 个相应起点中，5 次交回同结构 SQL、1 次保留、1 次未通过字段核验、4 次真正改写。只放宽字段核验，对 SParC 这组错误没有帮助。','',
        'CoSQL 的两轮新增覆盖均发生在追问。ship_1 中，编辑将按军衔排除整个集合改为按船级排除记录；chinook_1 中，上轮筛选单价大于 1 的曲目，本轮要求统计上一张表的记录数，编辑删除了旧价格条件。两条新 SQL 均通过训练测试套件。原种子所在结果组已分别得到其他六链中的 5 票、6 票，最终提交都保留了种子。后一例也说明，套件所采用的范围解释应与用户问句可能存在的其他解释分开。','',
        '该实现把独立 P3 替换为对多数结果的编辑。模型保留种子时，系统失去一个独立候选；成功产生新答案时，该答案又须与其余六链的原有多数竞争。复制对照量化了前者，两个新增正确但未提交的病例记录了后者。现有证据支持保留原 P3 及正式开发集结果。','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
