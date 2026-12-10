"""Render paired selector, receiver and conditional-budget outcomes."""
import json
import os
from pathlib import Path
HERE=Path(os.environ.get('E532_RESULTS',Path(__file__).resolve().parent))
if os.getenv('E532_ABLATION'):
    HERE=HERE/os.environ['E532_ABLATION']
elif os.getenv('DIRECT_RECEIVER')=='1':
    HERE=HERE/'direct'
elif os.getenv('PROBE_WITNESS')=='1':
    HERE=HERE/'probe'
names={'three':'重构三链','ordinary':'四链普通','messages':'四链共享','tie_choice':'四链共享与平局提名',
       'gated_ordinary':'按需普通','gated_messages':'按需共享','gated_choice':'按需共享与平局提名',
       'split_ordinary':'无供体多数时按需普通','split_messages':'无供体多数时按需共享',
       'split_consistent_ordinary':'无供体多数时普通且有执行佐证','split_consistent_messages':'无供体多数时共享且有执行佐证'}
out=['# e532 条件接收链配对结果','']
for ds in ('sparc','cosql'):
    data=json.loads((HERE/f'results_{ds}.json').read_text())
    g=data['gate']; rx=data['receiver']; turns=data['turns']; dialogs=data['dialogues']
    rows=json.loads((HERE/f'rows_{ds}.json').read_text())
    active=[r for r in rows if r['message']]
    assert len(active)==g['triggered']
    slot_count={a:sum(row['arms'][a]['ok'][-1] for row in active) for a in ('ordinary','messages')}
    assert slot_count['messages']-slot_count['ordinary']==rx['win']-rx['loss']
    out.extend([f'## {ds}','',f'{turns} 轮、{dialogs} 段。触发 {g["triggered"]} 轮，其中 {g["prior_retention"]} 轮有上轮条件证据，{g.get("synthetic_witness",0)} 轮由合成实例暴露分歧。'
                f'触发时三链池已有解 {g["has_answer"]} 轮。普通四链已答对 {g["ordinary_right"]} 轮，'
                f'普通四链答错但三链池有解 {g["ordinary_wrong_donor_right"]} 轮。'
                f"接收槽在触发轮从 {slot_count['ordinary']}/{len(active)} 到 {slot_count['messages']}/{len(active)}，"
                f'赢/输 {rx["win"]}/{rx["loss"]}，为原来全错的三链池带来普通接收者未找到的正确解 {rx["new_coverage"]} 轮。','',
                f'按需部署的平均调用数为每轮 {data["gated_calls_per_turn"]:.3f} 次。'
                f'模型显式提名符合执行平局门 {data["tie_proposals"]} 轮，改变选择器 SQL {data["tie_changed"]} 轮。','',
                '| 方法 | QM-TS | IM-TS | 覆盖 |','|---|---:|---:|---:|'])
    for a,s in data['scores'].items():
        out.append(f"| {names[a]} | {s['correct_turns']}/{turns} | {s['correct_dialogues']}/{dialogs} | {s['candidate_coverage']}/{turns} |")
    out.extend(['','| 配对 | 逐轮赢/输 | 整段赢/输 | 覆盖新增/丢失 | IM 95% 区间 (pp) |','|---|---:|---:|---:|---:|'])
    for key,value in data['comparisons'].items():
        a,b=key.split('-')
        c=value['counts']; ci=value['ci'][1]
        out.append(f"| {names[a]}减{names[b]} | {c.get('qm_win',0)}/{c.get('qm_loss',0)} | {c.get('im_win',0)}/{c.get('im_loss',0)} | {c['cover_gain']}/{c['cover_loss']} | {ci[0]:.2f} 至 {ci[1]:.2f} |")
    out.append('')
(HERE/'RESULTS.md').write_text('\n'.join(out)+'\n')
