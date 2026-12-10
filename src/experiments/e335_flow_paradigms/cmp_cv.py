#!/usr/bin/env python3
"""e335 用户 11-04 晚第 1 点(零 GPU 评估):覆盖式动作示例 cv / cv + 动作标注与指令 cva,对照 th(无示例)、dm(词面 4 例，首轮也给)、cs(骨架重排，首轮不给)。subgoal,train。
① 单链首轮 / 追问;② 与 dm、cs 历史相同的追问轮上逐轮翻对 / 翻错(排除级联);③ 示例含 gold 动作率(重建检索)、本链输出动作 = gold 动作率(仅历史对)、
输出动作 ∈ 所给示例动作率 —— 看"含正确动作"是否真被模型参考。用法:cmp_cv.py <sparc|cosql>"""
import os, sys, json
from collections import Counter
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds = sys.argv[1]
sys.path[:0] = ['.', 'src', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e335_flow_paradigms']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
from slot_swap import S, labeled
from delta_parts import action
pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]; ix = TR.TransitionIndex(ds)
V = [v for v in ('th', 'dm', 'cs', 'cv', 'cva') if os.path.exists(f'src/runs/{pre}subgoal_{v}/traces.jsonl') and v not in os.environ.get('SKIP', '').split(',')]
L = {v: labeled(ds, [pre + 'subgoal_' + v] * 8, 'e334_' + pre + 'subgoal_' + v) for v in V}
T = L['dm']; key = lambda t: (str(t['did']), int(t['tid']))
RAW = {v: {(str(t['dialog_id']), int(t['turn_id'])): (t['pred_sql'] or '').strip() for t in map(json.loads, open(f'src/runs/{pre}subgoal_{v}/traces.jsonl'))} for v in V}
OK = {v: [t['cands'][0]['ok'] for t in L[v]] for v in V}; SQ = {v: [t['cands'][0]['sql'] for t in L[v]] for v in V}
IX = {key(t): i for i, t in enumerate(T)}
FU = [i for i, t in enumerate(T) if int(t['tid']) > 0]; FT = [i for i, t in enumerate(T) if int(t['tid']) == 0]
print(f'######## {ds} train subgoal 单链(首轮 n={len(FT)} / 追问 n={len(FU)})')
for v in V:
    print(f'  {v:4s} 全部 {100 * sum(OK[v]) / len(T):5.1f} | 首轮 {100 * sum(OK[v][i] for i in FT) / len(FT):5.1f} | 追问 {100 * sum(OK[v][i] for i in FU) / len(FU):5.1f}'
          + ('' if v == 'th' else f' | 首轮与 th 逐字相同 {100 * sum(RAW[v][key(T[i])] == RAW["th"][key(T[i])] for i in FT) / len(FT):.0f}%'))
print('  历史相同追问轮(上一轮两链预测逐字相同)上 新 − 旧:翻对/翻错(净 %)')
for a in ('cv', 'cva'):
    if a not in V: continue
    for b in ('dm', 'cs', 'th', 'cv'):
        if b not in V or b == a: continue
        I = [i for i in FU if RAW[a].get((key(T[i])[0], key(T[i])[1] - 1)) == RAW[b].get((key(T[i])[0], key(T[i])[1] - 1))]
        w = sum(OK[a][i] and not OK[b][i] for i in I); l = sum(OK[b][i] and not OK[a][i] for i in I)
        print(f'    {a} − {b}: n={len(I)} {w}/{l}({100 * (w - l) / max(1, len(I)):+.1f})')


def demos(v, q, pq):
    if v == 'dm': return ix.retrieve(q, 4, prev_q=pq)
    if v in ('cv', 'cva'):
        l30 = ix.retrieve(q, 30, prev_q=pq); acts = [action(e.get('prev_sql') or '', e['cur_sql']) for e in l30]
        pick = [next(i for i in range(len(l30)) if acts[i] == a) for a, _ in Counter(acts).most_common(4)]
        pick += [i for i in range(len(l30)) if i not in pick][:4 - len(pick)]
        return [l30[i] for i in sorted(pick)]
    return []


print('  示例与输出动作(追问;"历史对" = 本链上一轮正确)')
for v in [x for x in V if x != 'cs']:
    C = Counter()
    for i in FU:
        t = T[i]; d, j = key(t); p = IX.get((d, j - 1))
        if p is None: continue
        ga = action(T[p]['gold'], t['gold']); TR._TLS.exclude_db = t['db']
        da = [action(e.get('prev_sql') or '', e['cur_sql']) for e in demos(v, t['q'], T[p]['q'])]
        C['n'] += 1; C['demo_has_g'] += ga in da
        if not OK[v][p]: continue
        oa = action(SQ[v][p], SQ[v][i]); C['h'] += 1; C['out_g'] += oa == ga; C['out_in_demo'] += oa in da
        if ga in da: C['h_has'] += 1; C['h_has_out_g'] += oa == ga; C['h_has_ok'] += OK[v][i]
        else: C['h_no'] += 1; C['h_no_out_g'] += oa == ga; C['h_no_ok'] += OK[v][i]
    TR._TLS.exclude_db = None
    print(f'    {v:4s} 示例含 gold 动作 {100 * C["demo_has_g"] / C["n"]:5.1f} | 历史对 n={C["h"]}:输出动作=gold {100 * C["out_g"] / C["h"]:5.1f},输出动作∈示例 {100 * C["out_in_demo"] / C["h"]:5.1f}'
          f' | 示例含 gold 动作时 输出动作=gold {100 * C["h_has_out_g"] / max(1, C["h_has"]):5.1f} 正确 {100 * C["h_has_ok"] / max(1, C["h_has"]):5.1f}'
          f' | 不含时 {100 * C["h_no_out_g"] / max(1, C["h_no"]):5.1f} / {100 * C["h_no_ok"] / max(1, C["h_no"]):5.1f}')
