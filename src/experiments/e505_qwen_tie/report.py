import json
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
lines = ['# e505 同族共享在正式选择器平票轮的配对回放','',
         '七条 Qwen3-8B 私有轨迹使用 dev 归档。当前追问有多个并列最高执行簇且 e498 提交位于其中时，增加一个无状态 Qwen3-8B 请求。普通臂读问句历史与 schema，共享臂追加同轮 P5 的结构化解释。只有接收槽执行结果支持另一并列簇才切换，采用该簇槽序最前代表。所有首问与追问都计入整段评分。每个臂在触发轮用八次调用，其余七次。','',
         '| 数据 | 触发 / 有字段 | 触发中 e498 正确 | 普通对 e498 轮 · 段 | 共享对 e498 轮 · 段 | 共享对普通轮 · 段 | 普通 / 共享实际改选次数 |','|---|---:|---:|---|---|---|---:|']
def fmt(values):
    return ' · '.join(f'{w}/{l}' for w,l in values)
for ds in ('sparc','cosql'):
    data=json.loads((root/f'result_{ds}.json').read_text())
    r=data['report']
    states=data['outcomes']
    events=data['events']
    ids={e['i'] for e in events}
    assert len(ids)==r['trigger'] and len(events)==2*len(ids)
    switches=Counter(e['arm'] for e in events if e['switch'])
    lines.append(f"| {ds} | {len(ids)} / {r['cards']} | {sum(states[i]['base'] for i in ids)} | {fmt(r['vs_e498']['plain'])} | {fmt(r['vs_e498']['share'])} | {fmt(r['vs_plain']['share'])} | {switches['plain']} / {switches['share']} |")
lines+=['','成对计数顺序为改对/改错。两臂触发、提示模板、解码设置与提交规则相同。实验使用多次探索过的 dev。e498 历史冻结，本回放衡量当轮选择效果。']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
