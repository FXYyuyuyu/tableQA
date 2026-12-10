"""Write the experiment record directly from paired outcomes."""
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
def read(name):return json.loads((OUT/name).read_text())
def wl(v):return f"{v['wins']}/{v['losses']}"
def main():
    first=read('first_report.json');sel=read('selection_report.json');meta=read('meta_report.json');direct=read('direct_report.json');add=read('additive_report.json')
    text=['# e400 首轮模式增强与多轮选择', '',
          '开发集主结果对应 e358 冻结的独立历史七链提交。以下干预实验使用 e392 的双训练集候选、训练用数据库测试套件和选择流程。首轮实验沿用 e392 的生成解析及取值处理。绝对值只在各自协议下比较。', '',
          '## 首轮配对实验', '',
          '每集按预先固定的散列顺序取 96 段，保留五条原链，另两槽在同批服务上生成原版和特化版。P3 增加连接粒度和实际外键提示，P7 增加输出角色和表列核对。整段回放重新执行选择器，保留原有追问候选。下表的箭头表示同步原版到特化版的正确数。', '',
          '|训练面板|P3|P7|首轮至少一链正确|首轮提交正确|首轮赢/输|整段全对|整段赢/输|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for ds,v in first.items():
        c=v['comparisons']['schema_control'];s=v['slot_correct']
        cells=[ds,*[f"{s['control'][i]} → {s['schema'][i]}" for i in (0,1)],
               *[f"{v[key]['control']} → {v[key]['schema']}" for key in ('covered','first_correct')],
               wl(c['first']['QM-TS']),f"{c['replay']['IM-TS']['before']} → {c['replay']['IM-TS']['after']}",wl(c['replay']['IM-TS'])]
        text.append('| '+' | '.join(cells)+' |')
    text+=['','整段 IM-TS 差值及 95% 区间由对话配对重采样 10,000 次获得。','']
    for ds,v in first.items():
        p=v['paired_95']['replay']['IM-TS'];c=v['comparisons']['control_archive']
        text.append(f"- {ds} 为 {p[0]:+.2f} [{p[1]:.2f}, {p[2]:.2f}] 个百分点。同步原版与归档版的首轮 TS 赢/输为 {wl(c['first']['QM-TS'])}。")
    text+=['','SParC 新覆盖的单个首问要求列出 Dayana Robel 的保单，最终选择仍错。CoSQL 改对的三个首问原池均已有正确候选。例如询问房间数最少的公寓类型时，原提交同时输出类型和最小房间数，特化后选中仅输出类型的查询。三个首问中的一个在同一输入串中包含澄清及追问。按竖线分隔符计，CoSQL 面板有 12/96 个首问、开发集有 32/293 个首问包含此类分段；首个计分轮也可能承载对话内容。']
    closed=read('closed_report.json')
    text+=['','## 同一面板的闭环追问','',
           '两集的原版首轮 P3/P7 共 384 个 SQL 和携带文本与 e392 归档逐一相同。将特化后的输出写入各链自己的历史后，按原配置递推生成追问。完全相同的模型请求复用原预测。表中轮赢/输仅统计追问，段赢/输包括首轮和全部追问。','',
           '|训练面板|追问中重新生成的槽位 / 总槽位（P3、P7）|追问 TS 赢/输|全轮 QM-TS 正确数|整段 IM-TS 正确数|段赢/输|IM-TS 差值及 95% 区间（百分点）|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for ds,v in closed.items():
        trajectories=[json.loads(p.read_text()) for p in (OUT/'closed'/ds).glob('*.json')]
        slots=[t for d in trajectories for t in d['turns'][1:]]
        c=v['comparisons']['schema_control'];q=c['replay']['QM-TS'];d=c['replay']['IM-TS'];f=c['first']['QM-TS']
        assert f==first[ds]['comparisons']['schema_control']['first']['QM-TS']
        p,lo,hi=v['paired_95']['replay']['IM-TS']
        text.append(f"| {ds} | {sum(t['source']=='generated' for t in slots)} / {len(slots)} | {q['wins']-f['wins']}/{q['losses']-f['losses']} | {q['before']} → {q['after']} / {q['n']} | {d['before']} → {d['after']} / {d['n']} | {wl(d)} | {p:+.2f} [{lo:.2f}, {hi:.2f}] |")
    text+=['','CoSQL 回放中改对的两段对话（面板对话 80、295）在闭环中均保持全对。另一个追问改对后，其所在对话仍有其他错误。SParC 的首轮及追问提交均无 TS 翻转。原定双集首轮同向净增条件未达到，开发集部署沿用 e358。']
    text+=['', '## 过期约束与投影选择','',
           '|完整训练集|机制|实际改选|TS 轮赢/输|TS 段赢/输|',
           '|---|---|---:|---:|---:|']
    for ds in first:
        for title,m,n in [('同列新值的池内替换',sel[ds]['metrics']['stale'],sum(e['mode']=='stale' for e in sel[ds]['events'])),
                          ('同列新值的直接 AST 替换',direct[ds]['metrics'],len(direct[ds]['events'])),
                          ('问句显式列举字段',sel[ds]['metrics']['projection'],sum(e['mode']=='projection' for e in sel[ds]['events'])),
                          ('投影元簇及跨库五折裁决',meta[ds]['metrics'],len(meta[ds]['events'])),
                          ('显式追加字段时保留上轮字段',add[ds]['metrics']['baseline'],sum(e['arm']=='baseline' for e in add[ds]['events']))]:
            text.append(f"| {ds} | {title} | {n} | {wl(m['QM-TS'])} | {wl(m['IM-TS'])} |")
    text+=['','同一条件出现在连续两轮并不意味着错误继承。两集分别观察到 129、112 次继承且旧值未在本问重述的等值条件，没有一次满足明确替换的全部条件。旧值仍可合法限定指代集合。校验用例中明确年份替换可以触发，单纯询问年份和极值保持原提交。', '',
           '独立重建的元簇以执行行多重集合的相容投影为边，取连通分量。这里的候选来自 e392，基础提交分别正确 920/1,233 与 1,458/2,058 轮；用户描述的实验对应 919 与 1,459 个正确提交。原实验的逐例实现未在本项目定位。', '']
    for ds,data in meta.items():
        c=data['counts'];text.append(f"- {ds} 原来漏选但池内有解的 {c['missed_covered']} 轮中，第一大元簇覆盖 {c['missed_in_top']} 轮，其中 {c['missed_in_top_already_contains_baseline']} 轮的原错误提交也在第一大元簇。原已答对的轮次中有 {c['correct_displaced']} 轮的全部正解落在该元簇以外。若给定各轮正误标签并在簇内择优，理想 QM-TS 为 {c['oracle_correct']}/{c['n']}（{100*c['oracle_correct']/c['n']:.2f}%）。")
    text+=['','CoSQL 的 “corresponding party id and host id to each theme” 明确点名两个 ID，参考还保留作为对应对象的 theme。仅按被点名的列筛选，把一段原已全对的对话改错。SParC 的 “Please also show the donor name” 中，元簇裁决丢掉了此前的金额。回指范围和输出之间的对应关系都是第二阶段需要保留的信息。', '',
           '## 复现与核验','',
           '在仓库根目录用 CoE-SQL Python 环境，设置 PYTHONPATH=src:.、PYTHONHASHSEED=0。分别运行本目录 generate.py sparc 和 generate.py cosql，再运行 first_eval.py。闭环部分分别运行 closed.py sparc 和 closed.py cosql，再运行 first_eval.py closed。选择与归因依次运行 selection.py、direct.py、meta.py、additive.py、opportunities.py。最后运行 summarize_results.py。', '',
           'first_report.json 给出三个版本的两两六指标、区间和配对计数；panel_sparc.json、panel_cosql.json 保存逐轮标签。meta_report.json 保存折外事件和训练样本数，selection_report.json、direct_report.json、additive_report.json 保存其余规则的六指标与改选。first_opportunities.json 单列冻结开发集的事后归因。']
    (OUT/'RESULTS.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
