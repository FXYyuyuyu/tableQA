#!/usr/bin/env python3
"""e274:E 类(原库结果对、测试库错)49 轮解剖 —— 池里有无测试库也对的候选;提交与 gold 的成分差;逐条列出。"""
import json, re, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e248_ops_check']
sys.argv = sys.argv[:1] + ['dev']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import opdiff as O
OUT = 'src/experiments/e160_shape_values/out'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open(f'{OUT}/pred_e268_B.sql', encoding='utf-8')]; it = iter(lines); PRED = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): PRED.append(next(it))
f = lambda p: {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(p).read())}
TS, EX = f(f'{OUT}/dev_ts_e268_B.txt'), f(f'{OUT}/dev_ex_e268_B.txt')
K = [(int(r['dialog_id']), r['turn_id']) for r in R]
w = Counter(d for d, t in TS); one = {d for d, c in w.items() if c == 1}
CJ = json.load(open('src/experiments/e268_value_audit/chan_eval_r2p.json'))
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
c = Counter(); rows = []
for q, k in enumerate(K):
    if k not in TS or k in EX: continue
    has = [i for i, ch in enumerate(CH) if CJ[f'e241_{ch}']['ts'][str(q)]]
    L = O.diff(O.comp(R[q]['gold']), O.comp(PRED[q])) or {'SAME'}
    L = {x.rstrip('+-~') for x in L}
    kind = '同构(只差细节)' if L <= {'SAME'} else ('只差投影' if L <= {'S', 'A', 'SAME'} else '+'.join(sorted(L - {'SAME'})))
    tag = ('只错一轮' if k[0] in one else '其他') + '|' + ('池有测试库也对的候选' if has else '池无')
    c[tag] += 1; c[('成分', kind)] += 1
    rows.append(f'[{tag}] {R[q]["db_id"]} | {R[q]["question"]}\n   gold: {R[q]["gold"]}\n   提交: {PRED[q]}\n   成分差: {kind};池中对的链: {has}')
for x, v in sorted(c.items(), key=str): print(x, v)
open('src/experiments/e274_headroom/eclass_cases.txt', 'w').write('\n'.join(rows))
