#!/usr/bin/env python3
"""e335 用户 11-04 晚第 1 点(零 GPU):"复杂 schema 不给示例"门控的 J5。旧分层用的是 gold 用表数(推理时不可得),这里换成推理时可得的代理：
  P1 本链(dm)上一轮预测 SQL 用表数;P2 库表数;P3 库外键数;参照 gold 用表数、本链本轮输出用表数(事后)。
量：示例增益 dm−th(subgoal + linkfirst 两链合计，错→对/对→错);门控静态近似 = 门控轮改用 th 的对错(忽略级联)。
用法:gate_j5.py <sparc|cosql> <train|dev>"""
import os, sys, re, json
from collections import defaultdict
exec(open('src/experiments/e335_flow_paradigms/cosql_abl.py').read().split('NT = {}')[0])
NF = {}; NT = {}
for f in ('data/sparc/tables.json', 'data/cosql/tables.json', 'data/cosql_dataset/tables.json'):
    if os.path.exists(f):
        for d in json.load(open(f)): NT[d['db_id']] = len(d['table_names_original']); NF[d['db_id']] = len(d['foreign_keys'])
ntab = lambda s: len(set(re.findall(r'\b(?:from|join)\s+([a-z_0-9]+)', (s or '').lower())))
IDX = {(str(t['did'] if 'did' in t else t['dialog_id']), int(t['tid'] if 'tid' in t else t['turn_id'])): i for i, t in enumerate(T)}
key = lambda t: (str(t['did'] if 'did' in t else t['dialog_id']), int(t['tid'] if 'tid' in t else t['turn_id']))
I = [i for i, t in enumerate(T) if key(t)[1] > 0]
print(f'######## {ds} {sp} 追问 {len(I)} 轮;示例增益 dm−th 两链合计(每链每轮 %)')
def strat(nm, fn):
    B = defaultdict(lambda: [0, 0, 0])
    for i in I:
        for m in ('subgoal', 'linkfirst'):
            b = fn(i, m); d, th = LAB[(m, 'dm')][i][0], LAB[(m, 'th')][i][0]
            B[b][0] += 1; B[b][1] += d and not th; B[b][2] += th and not d
    print(f'  {nm}:' + ' | '.join(f'{b}(n={v[0] // 2}) {v[1]}/{v[2]} {100 * (v[1] - v[2]) / v[0]:+.1f}' for b, v in sorted(B.items())))
c3 = lambda n: '3+' if n >= 3 else str(n)
def prevk(i):
    d, j = key(T[i]); return IDX.get((d, j - 1))
strat('P1 上一轮 dm 预测用表', lambda i, m: c3(ntab(LAB[(m, 'dm')][prevk(i)][1])) if prevk(i) is not None else 'NA')
strat('P2 库表数', lambda i, m: '≤4' if NT.get(T[i]['db'], 0) <= 4 else ('5–8' if NT[T[i]['db']] <= 8 else '>8'))
strat('P3 库外键数', lambda i, m: '≤3' if NF.get(T[i]['db'], 0) <= 3 else ('4–7' if NF[T[i]['db']] <= 7 else '8+'))
strat('参照 gold 用表', lambda i, m: c3(ntab(T[i]['gold'])))
strat('参照 dm 本轮输出用表(事后)', lambda i, m: c3(ntab(LAB[(m, 'dm')][i][1])))
strat('参照 th 本轮输出用表(事后)', lambda i, m: c3(ntab(LAB[(m, 'th')][i][1])))
