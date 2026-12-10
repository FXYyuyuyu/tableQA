#!/usr/bin/env python3
"""e265 首轮跨基座解剖(零 GPU,dev 首轮 422):各基座 8 链单链首轮 TS、池首轮数票、pass@8、裸模型(Rose 式 3 例 + CoT,温度 0)首轮。
问题:同一基座、首轮无上下文,为什么我们的首轮(8B 81.0 / gpt-oss 80.1)与 Rose 推算的 gpt-oss ~89 差距大。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
from first_error import ts
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
NM = ['e055fp', 'plan2', 'edit*', 'e170', 'e005*', 'A7', 'chainrw', 'compedit']
BASE = {'4B': ('q4bs5_q4b_', ['q4b_rbase_s0', 'q4b_bare']), '8B': ('e241_', ['q8b_rbase_s0', 'e125a_bare_think']),
        '14B': ('q14bs5_q14b_', ['q14b_rbase_s0']), 'gpt-oss': ('oss3s5_oss3_', ['oss_rbase_s0', 'oss_rbase_s1', 'oss2_bare'])}
F = lambda r: {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
T = {}
for b, (pre, bare) in BASE.items():
    for c in CH: T[b, c] = F(pre + c)
    for r in bare:
        if os.path.exists(f'src/runs/{r}/traces.jsonl'): T[b, r] = F(r)
keys = sorted(T['8B', CH[0]], key=int)
G = {k: (T['8B', CH[0]][k]['gold'], T['8B', CH[0]][k]['db_id']) for k in keys}
allq = sorted({((t.get(k) or {}).get('pred_sql') or '', *G[k]) for t in T.values() for k in keys})
with ProcessPoolExecutor(16) as ex: R = dict(zip(allq, map(bool, ex.map(ts, allq, chunksize=8))))
ok = lambda t, k: R[((t.get(k) or {}).get('pred_sql') or '', *G[k])]
acc = lambda t: 100 * sum(ok(t, k) for k in keys) / len(keys)
json.dump({f'{b}|{r}': [k for k in keys if ok(t, k)] for (b, r), t in T.items()}, open('src/experiments/e265_first_gap/ok_first.json', 'w'))


def vote(cols, k):
    grp = defaultdict(list)
    for i, t in enumerate(cols):
        s = SR.sig(t[k]['pred_sql'] or '', G[k][1], 'sparc')
        if s is not None: grp[s].append(i)
    if not grp: return ok(cols[0], k)
    w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); return ok(cols[min(grp[w])], k)


print(f'dev 首轮 {len(keys)} 轮 TS;* = 不开思考的链')
for b, (pre, bare) in BASE.items():
    cols = [T[b, c] for c in CH]
    print(f'{b:<8} 链: ' + ' '.join(f'{n} {acc(t):.1f}' for n, t in zip(NM, cols)))
    v = 100 * sum(vote(cols, k) for k in keys) / len(keys); p8 = 100 * sum(any(ok(t, k) for t in cols) for k in keys) / len(keys)
    th = [cols[i] for i in range(8) if i not in (2, 4)]
    v6 = 100 * sum(vote(th, k) for k in keys) / len(keys)
    print(f'         池数票 {v:.2f} | pass@8 {p8:.2f} | 只用 6 条思考链数票 {v6:.2f} | ' + ' '.join(f'{r} {acc(T[b, r]):.1f}' for r in bare if (b, r) in T))
