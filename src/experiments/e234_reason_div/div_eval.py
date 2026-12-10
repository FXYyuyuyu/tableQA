#!/usr/bin/env python3
"""e234 首轮推理多样性评估:新链 TS(test-suite)正确率;与部署池 8 链的同错率 P(池链错|新链错)、P(新链错|池链错)及独立基线;
新链独有正解(池内全错时它对);新链加入池后的首轮 oracle;按题型正确率。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e163_first_error', 'src/experiments/e221_follow_lesson']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from first_error import ts
from diag import comps
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
RI = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
P = {'e055fp+经验': 'e215d_e055fp_lessonfirst', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e170+修正': 'e224d_e170_fix',
     'e005': 'e139_e005', 'A7': 'e179d_opfirst_a7', '链式改写': 'e142_chainrw_bankv2', '编辑词表+修正': 'e224d_compedit_fix'}
first = [t for t, r in enumerate(R) if r['turn_id'] == 0]; n = len(first)
pool = {c: [bool(CH[r]['ts'].get(str(t), False)) for t in first] for c, r in P.items()}
def kind(sql):
    c = comps(sql)
    if not c: return '?'
    if c['SETOP'] or c['NEST']: return '嵌套/集合'
    if c['GROUP']: return '分组'
    if c['ORDER']: return '排序'
    return f'连接{min(len(c["FROM"]), 3)}表'
K = defaultdict(list)
for i, t in enumerate(first): K[kind(R[t]['gold'])].append(i)
for v in sys.argv[1:]:
    T = {int(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{v}/traces.jsonl')) if t['turn_id'] == 0}
    jobs = [(T[int(R[t]['dialog_id'])]['pred_sql'] if int(R[t]['dialog_id']) in T else '', R[t]['gold'], R[t]['db_id']) for t in first]
    with ProcessPoolExecutor(16) as ex: ok = list(ex.map(ts, jobs, chunksize=8))
    acc = 100 * sum(ok) / n
    ce1 = [sum((not pool[c][i]) for i in range(n) if not ok[i]) / max(sum(not x for x in ok), 1) for c in P]
    ce2 = [sum((not ok[i]) for i in range(n) if not pool[c][i]) / max(sum(not x for x in pool[c]), 1) for c in P]
    uniq = sum(ok[i] and not any(pool[c][i] for c in P) for i in range(n))
    orc0 = sum(any(pool[c][i] for c in P) for i in range(n)); orc1 = sum(any(pool[c][i] for c in P) or ok[i] for i in range(n))
    print(f'## {v}:首轮 {acc:.1f}(覆盖 {len(T)}/{n});P(池链错|新错) 平均 {100*sum(ce1)/len(ce1):.1f}%;P(新错|池链错) 平均 {100*sum(ce2)/len(ce2):.1f}%(独立基线 {100-acc:.1f}%)')
    print(f'   池内全错时它答对 {uniq} 轮;首轮 oracle {100*orc0/n:.1f} → {100*orc1/n:.1f}')
    best = {k: max(100 * sum(pool[c][i] for i in idx) / len(idx) for c in P) for k, idx in K.items()}
    print('   按题型(新链 / 池内最强):' + ' | '.join(f'{k} {100*sum(ok[i] for i in idx)/len(idx):.0f}/{best[k]:.0f}' for k, idx in sorted(K.items(), key=lambda x: -len(x[1]))))
