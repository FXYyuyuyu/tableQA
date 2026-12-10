#!/usr/bin/env python3
"""e168 dev 一次性检验(规则见 PREREG.md):简化数票口径的改判对错 + 生成完整部署栈的新预测文件(再用 compare_h1.py 报六指标与四门)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e168_pandas_ref']
import anatomy as A
from blocs import load
from transform_probe import run
import ref as RF

keys, OK, SIG, FORM = load('dev')
_, META, SQL, _ = A.load('dev')
R = {(str(json.loads(l)['key'][0]), int(json.loads(l)['key'][1])): json.loads(l) for l in open(f'{RF.OUT}/refs_dev.jsonl', encoding='utf-8')}
with ProcessPoolExecutor(max_workers=16) as ex: EX = dict(ex.map(RF.exec_ref, sorted({(v['code'], v['db']) for v in R.values()}), chunksize=4))
jobs = sorted({(SQL[(n, k)], META[k]['db']) for k in R for n in A.NM})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=16))
print('dev 参照解执行状态:' + ' / '.join(f'{a} {b}' for a, b in Counter(EX[(v['code'], v['db'])][0] for v in R.values()).most_common()))
REPL = {}; c = Counter()
for k, v in R.items():
    if v['gate'] != '票差大·低独立': continue
    st, ref = EX[(v['code'], v['db'])]
    c['门控轮'] += 1
    if st != 'ok': continue
    g = defaultdict(list)
    for n in A.NM:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
    rep = lambda s: max(g[s], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
    ex3 = [s for s in g if s != best and len(g[s]) >= 2 and RF.level(ref, RF.norm_rows(RAW[(SQL[(g[s][0], k)], v['db'])])) == 3]
    if not ex3 or RF.level(ref, RF.norm_rows(RAW[(SQL[(g[best][0], k)], v['db'])])) == 3: continue
    tgt = max(ex3, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
    c['改判'] += 1; c['改判后对'] += OK[(rep(tgt), k)]; c['原数票对'] += OK[(rep(best), k)]
    REPL[k] = SQL[(rep(tgt), k)]
print(f'预注册规则(简化数票口径):门控 {c["门控轮"]} 轮,改判 {c["改判"]},改判后对 {c["改判后对"]} / 原数票对 {c["原数票对"]},净 {c["改判后对"]-c["原数票对"]:+d}')
# 完整部署栈:在现役预测上替换改判轮
Rc = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in Rc: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
it = iter(lines); out = []
for i in range(max(by) + 1):
    if i > 0: next(it); out.append('')
    for j in sorted(by.get(i, {})):
        s = next(it); out.append(REPL.get((str(i), j), s))
open(f'{RF.OUT}/pred_e168_B.sql', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print(f'写出 {RF.OUT}/pred_e168_B.sql(替换 {len(REPL)} 轮);下一步:python src/experiments/e160_shape_values/compare_h1.py src/experiments/e160_shape_values/out/pred_e160_A.sql {RF.OUT}/pred_e168_B.sql e168')
