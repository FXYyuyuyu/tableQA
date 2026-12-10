from pathlib import Path
import json
root=Path(__file__).resolve().parent
lines=['# e506 同族实体粒度生成与全池核验','',
       '沿用 e505 的全部触发轮。首问及其他追问提交 e498，在整段计分时一起纳入。七链冻结，每臂在触发轮额外调用一次 Qwen3-8B。普通直答和 P5 条件共享复用配对缓存，实体粒度臂重新生成，先识别每行代表的实体及回指对象，在仅用于判定成员资格时优先用 EXISTS。三臂均使用相同解码参数。','',
       '全池核验允许七个位置任意 SQL 胜出。要求接收槽与候选在原库与删去部分记录的扰动视图上结果一致，优先相同 SQL，再按原槽序选择。直接提交臂在两库均可执行时提交接收槽 SQL。TS 评分使用归档正式评测器。扰动视图可能破坏外键关系。','',
       '| 数据 | 生成方式 | 单槽正确/触发 | 新增覆盖/原七链全错 | 双库匹配轮数 | 全池核验 QM · IM | 直接提交 QM · IM |',
       '|---|---|---:|---:|---:|---|---|']
def fmt(x):
    return ' · '.join(f'{a}/{b}' for a,b in x)
for ds in ['sparc','cosql']:
    d=json.loads((root/f'result_{ds}.json').read_text())
    r=d['report']
    assert len(d['details'])==3*r['panel']
    for a,name in [('plain','普通直答'),('share','P5 条件共享'),('entity','实体粒度')]:
        c=r['counts'][a]
        lines.append(f"| {ds} | {name} | {c['correct']}/{r['panel']} | {c['new']}/{r['blind']} | {c['matched']} | {fmt(r['paired'][a])} | {fmt(r['paired'][a+'_direct'])} |")
lines+=['','QM 与 IM 均报告相对 e498 的改对/改错。dev 多次用于探索。实验只覆盖 e505 的平票门，未测干预后历史写回。']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
