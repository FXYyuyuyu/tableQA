"""Audit paired opportunity, flips and receiver coverage on the frozen sample."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from math import comb

HERE = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_text())

def opportunities(ds):
    plan = read(HERE/ds/'transfer_plan.json')['selected']
    ref = read(HERE.parent/f'e523_compact_roster/rows_full_{ds}.json')
    counts = Counter()
    for row in ref:
        gate = plan.get(row['did'])
        if gate is None or row['tid']!=gate['first']:
            continue
        a = row['arms']['P167']
        counts['both_wrong'] += not any(a['ok'][:2])
        counts['one_right'] += sum(a['ok'][:2])==1
        counts['both_right'] += all(a['ok'][:2])
        counts['already_correct'] += a['label']['ts']
        counts['available_not_selected'] += not a['label']['ts'] and any(a['ok'])
        counts['uncovered'] += not any(a['ok'])
    assert sum(counts[k] for k in ('both_wrong','one_right','both_right'))==len(plan)
    return counts

def report(ds):
    plan = read(HERE/ds/'transfer_plan.json')
    result = read(HERE/ds/'transfer_scores.json')
    rows = read(HERE/ds/'transfer_rows.json')
    c = result['panels']['fresh']
    assert c['dialogues']==len(plan['selected'])==24
    grouped=defaultdict(list)
    counts=Counter()
    for r in rows:
        grouped[r['did']].append(r)
        ctl, msg = (r['arms'][a] for a in ('control','pulse'))
        assert ctl['slots'][:2] == msg['slots'][:2]
        if r['tid']<plan['selected'][r['did']]['first']:
            assert ctl==msg
        counts['p7_win']+=msg['ok'][2] and not ctl['ok'][2]
        counts['p7_loss']+=ctl['ok'][2] and not msg['ok'][2]
    im_win,im_loss = (c.get('im_'+key,0) for key in ('win','loss'))
    n = im_win+im_loss
    p = min(1,2*sum(comb(n,i) for i in range(min(im_win,im_loss)+1))/(2**n))
    o=opportunities(ds)
    lines=[f'## {ds}', '',f"首次符合门的对话有 {plan['eligible']} 段，排除旧面板后有 {plan['fresh_eligible']} 段。按对话 ID 哈希抽取 24 段，共 {c['turns']} 轮，接收链每臂重生成 {c['generated_turns_per_arm']} 个槽轮。",'',
           '| 指标 | 普通 P7 | 共享 P7 | 赢 / 输 |','|---|---:|---:|---:|',
           f"| QM-TS 正确轮数 | {c['qm_control']} | {c['qm_pulse']} | {c.get('ts_win',0)} / {c.get('ts_loss',0)} |",
           f"| IM-TS 正确段数 | {c['im_control']} | {c['im_pulse']} | {im_win} / {im_loss} |",
           '',f"整段配对精确双侧检验 p={p:.3f}。P7 自身逐轮 TS 赢/输为 {counts['p7_win']}/{counts['p7_loss']}，三链池覆盖新增/丢失为 {c.get('coverage_win',0)}/{c.get('coverage_loss',0)}。",
           '', f"归档首次触发轮中，两供体都错/恰一正确/都正确为 {o['both_wrong']}/{o['one_right']}/{o['both_right']}；三链已正确提交/池有解但错选/池缺解为 {o['already_correct']}/{o['available_not_selected']}/{o['uncovered']}。",'']
    for f in result['flips']:
        lines.append(f"- 对话 {f['did']}，第 {f['tid']+1} 轮，{'发消息时' if f['first'] else '后续轮'}{'改对' if f['win'] else '改错'}。{f['q']}")
    return lines+['']

def rank_report(ds):
    source=HERE/'rank_only'/ds
    result=read(source/'transfer_scores.json')
    plans=read(source/'transfer_plan.json')['selected']
    panels=result['panels']
    assert sum(c['dialogues'] for c in panels.values())==len(plans)
    lines=[f'### {ds}', '',f'全训练镜像共有 {len(plans)} 段命中。只在第一个符合形态的追问发送同样的消息。','',
           '| 面板 | 段数 | QM 赢/输 | IM 赢/输 | 覆盖新增/丢失 |','|---|---:|---:|---:|---:|']
    for panel,c in panels.items():
        lines.append(f"| {panel} | {c['dialogues']} | {c.get('ts_win',0)}/{c.get('ts_loss',0)} | {c.get('im_win',0)}/{c.get('im_loss',0)} | {c.get('coverage_win',0)}/{c.get('coverage_loss',0)} |")
    return lines+['']

if __name__=='__main__':
    lines=['# e528 原生三链同轮条件共享复验','',
           '首个符合以下条件的追问中，P1 与 P6 在原库产生两个不同的非空执行结果时，由 P7 接收匿名条件和执行摘要一次。两臂使用同一私有前缀、三槽选择器及 TS 套件，从分叉真实生成 P7 至段末。供体使用其冻结独立输出。每臂每轮三次逻辑调用。抽样排除 e525 已测 CoSQL 对话及 e527 两集已干预对话，采用与金标无关的固定哈希顺序，数据库可能与旧面板重叠。此处评估自然触发对话的条件效果。','']
    for ds in ('sparc','cosql'):
        lines.extend(report(ds))
    lines.extend(['## 单行极值与并列集合的专门门控','',
                  '根据 e525 和 e527 的既有病例，预先限定为问句有极值词（或回指含极值词的前问），且两供体分别使用排序取一条、MIN/MAX，执行结果非空且不同。扫描所有追问，包含此前做过的对话并单列。此前用过的数据库可能出现在两个面板。', ''])
    for ds in ('sparc','cosql'):
        lines.extend(rank_report(ds))
    (HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n')
