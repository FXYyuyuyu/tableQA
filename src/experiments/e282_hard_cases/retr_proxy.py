#!/usr/bin/env python3
"""e282 代理:检索能否把"结构对口"的 train 难例送到 dev 难轮 —— 对 dev 每轮按现有检索(追问 retrieve(本问, 上一问);首轮 retrieve_first)取前 6,
看示例 gold 与目标 gold 在难点结构(集合运算 / 嵌套 / 分组)上是否相同;按 池无正解 / 有正解 分组;另报"目标含该结构时,示例中含该结构的比例"。"""
import json, os, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e282_hard_cases')]
import sel as S
import mtsql.planning.transition as TR
import sqlglot
from sqlglot import exp


def feat(g):
    try: a = sqlglot.parse_one((g or '').replace('"', "'"), read='sqlite')
    except Exception: return set()
    f = set()
    if a.find(exp.Intersect) or a.find(exp.Except) or a.find(exp.Union): f.add('集合运算')
    if len(list(a.find_all(exp.Select))) > 1: f.add('嵌套')
    if a.find(exp.Group): f.add('分组')
    return f


T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl'); idx = {(t['did'], t['tid']): t for t in T}
I = TR.TransitionIndex('sparc'); C = defaultdict(Counter)
for t in T:
    grp = '无正解' if not any(c['ok'] for c in t['cands']) else '有正解'
    if t['tid'] == 0: ex = I.retrieve_first(t['q'], 6)
    else: ex = I.retrieve(t['q'], 6, prev_q=idx[(t['did'], t['tid'] - 1)]['q'])
    gf = feat(t['gold'])
    for f in ('集合运算', '嵌套', '分组'):
        if f in gf:
            C[(grp, f)]['目标含'] += 1; C[(grp, f)]['示例含比例和'] += sum(f in feat(e['cur_sql']) for e in ex) / max(len(ex), 1)
            C[(grp, f)]['至少一个示例含'] += any(f in feat(e['cur_sql']) for e in ex)
print('dev:目标 gold 含某难点结构时,检索前 6 示例中含该结构的比例(平均)/ 至少一个示例含的轮比例')
for (grp, f), v in sorted(C.items()):
    n = v['目标含']; print(f'   {grp} · {f:<5} n={n:>3}  示例含比例 {100*v["示例含比例和"]/n:5.1f}%  至少一个 {100*v["至少一个示例含"]/n:5.1f}%')
