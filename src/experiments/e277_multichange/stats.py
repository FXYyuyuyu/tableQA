#!/usr/bin/env python3
"""e277 用户问题 1:"多处改动的追问"——按 gold 转移(上一轮 gold → 本轮 gold)改动的成分数分层,
报 dev 现役最优追问轮 TS、池 pass@8(上一轮提交对 / 错分开,去掉级联);以及 e055fp 检索到的转移示例里多处改动示例的比例(示例的 prev_sql → cur_sql)。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e248_ops_check']
sys.argv = sys.argv[:1] + ['dev']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import opdiff as O
import mtsql.planning.transition as TR
OUT = 'src/experiments/e160_shape_values/out'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
TSF = {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(f'{OUT}/dev_ts_e268_B.txt').read())}
CJ = json.load(open('src/experiments/e268_value_audit/chan_eval_r2p.json'))
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
K = [(int(r['dialog_id']), r['turn_id']) for r in R]; idx = {k: q for q, k in enumerate(K)}
def nchg(a, b):
    L = O.diff(O.comp(a), O.comp(b)) or set()
    return len({x.rstrip('+-~') for x in L} - {'SAME'})
def band(n): return '0(只换取值 / 同构)' if n == 0 else '1 处' if n == 1 else '2 处' if n == 2 else '≥3 处'
stat = defaultdict(lambda: [0, 0, 0])
for q, k in enumerate(K):
    if k[1] == 0: continue
    pq = idx[(k[0], k[1] - 1)]; n = nchg(R[pq]['gold'], R[q]['gold'])
    prev_ok = K[pq] not in TSF
    s = stat[(band(n), prev_ok)]; s[0] += 1; s[1] += k not in TSF; s[2] += any(CJ[f'e241_{c}']['ts'][str(q)] for c in CH)
print('dev 追问轮(按 gold 转移改动成分数;上一轮提交对 / 错分开)')
for b in ('0(只换取值 / 同构)', '1 处', '2 处', '≥3 处'):
    for po in (True, False):
        n, a, p = stat[(b, po)]
        if n: print(f'  {b:<14} 上一轮{"对" if po else "错"}:n={n:>4} 部署 TS {100*a/n:5.1f}% | 池 pass@8 {100*p/n:5.1f}%')
# 检索示例中多处改动示例的比例(e055fp:词面检索 k=6,按问句类别分桶)
idxT = TR.TransitionIndex('sparc'); c = Counter(); tot = Counter()
for q, k in enumerate(K):
    if k[1] == 0: continue
    pq = idx[(k[0], k[1] - 1)]; n = nchg(R[pq]['gold'], R[q]['gold'])
    ex = idxT.retrieve(R[q]['question'], 6, prev_q=R[pq]['question'])
    m = sum(nchg(e['prev_sql'], e['cur_sql']) >= 2 for e in ex)
    tot[n >= 2] += 1; c[n >= 2] += m / max(len(ex), 1)
print(f'检索示例中"多处改动"示例占比:目标为多处改动的轮 {100*c[True]/tot[True]:.1f}% / 目标为单处改动的轮 {100*c[False]/tot[False]:.1f}%')

# 多处改动、上一轮对、本轮错:gold 改了哪些成分;我们的提交与 gold 差在哪
lines = [l.rstrip('\n') for l in open(f'{OUT}/pred_e268_B.sql', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
it = iter(lines); PRED = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): PRED.append(next(it))
gc, dc, ex = Counter(), Counter(), []
for q, k in enumerate(K):
    if k[1] == 0 or k not in TSF: continue
    pq = idx[(k[0], k[1] - 1)]
    if K[pq] in TSF: continue
    G = {x.rstrip('+-~') for x in (O.diff(O.comp(R[pq]['gold']), O.comp(R[q]['gold'])) or set())} - {'SAME'}
    if len(G) < 2: continue
    D = {x.rstrip('+-~') for x in (O.diff(O.comp(R[q]['gold']), O.comp(PRED[q])) or set())} - {'SAME'}
    gc['+'.join(sorted(G))] += 1
    dc['只差投影' if D <= {'S', 'A'} else ('差在 gold 改动的成分之内' if D <= G else '差在 gold 没改动的成分(继承丢失 / 多改)')] += 1
    if len(ex) < 12: ex.append(f'[{R[q]["db_id"]}] 上一问: {R[pq]["question"]} | 本问: {R[q]["question"]}\n   上一轮 gold: {R[pq]["gold"]}\n   本轮 gold: {R[q]["gold"]}\n   我们: {PRED[q]}')
print(f'多处改动、上一轮对、本轮错 {sum(dc.values())} 轮;gold 改动成分:', dict(gc.most_common(8)))
print('  我们与 gold 的差:', dict(dc))
open('src/experiments/e277_multichange/cases.txt', 'w').write('\n'.join(ex))
