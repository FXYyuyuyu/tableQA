#!/usr/bin/env python3
"""收回空结果过滤后的官方六指标(用户要求:实际场景中 gold 可能为空)。

现规则给候选取签名要求 `status=='ok' and n_rows>0`,空结果候选**完全不参与聚类**,永远选不中。
但 gold 自身在 SParC dev 上就有 53 轮(4.41%)返回空 —— 那些轮的正确答案被过滤器直接扔掉,
该子集 TS 只有 50.94(收空后 69.81)。全量净效应 +0.25(χ²=0.53,不显著),属**口径修正**而非增益:
它把一个已知会在真实场景系统性犯错的硬约束去掉,代价在噪声内。

同时对齐第 21 节的最优簇内规则(列名**多数票** → 形式规则打破平局),而不是 medoid 版。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
OUT = 'src/experiments/e081_contrastive'
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def ex_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = (None, None) if e.status != 'ok' else \
                 ((tuple(sorted(e.rows)), len(e.columns)), tuple(c.lower() for c in e.columns))
    return _EX[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def pick(r, keep_empty):
    g = defaultdict(list)
    for i in range(8):
        c = r['cands'][i]
        key, _ = ex_of(c['sql'], r['db_id'])
        if key is None: continue                      # 执行报错:两档都排除
        if key[0] == () and not keep_empty: continue  # 空结果:仅"收空"档参与
        g[key].append(i)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    db = r['db_id']
    C = {i: ex_of(r['cands'][i]['sql'], db)[1] for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:                                   # 列名多数票
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else:
        lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
res = {}
for nm, ke in (('A 现部署:过滤空结果', False), ('B 收空:空结果参与聚类', True)):
    by = defaultdict(dict)
    for r in R:
        by[int(r['dialog_id'])][r['turn_id']] = r['cands'][pick(r, ke)]['sql'] or 'SELECT *'
    p = f'{OUT}/pred_keepempty_{int(ke)}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for tag, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{tag}_ke{int(ke)}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{tag}_ke{int(ke)}.txt')
        m[f'QM-{tag.upper()}'] = 100 * qm; m[f'IM-{tag.upper()}'] = 100 * im
        m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    res[nm] = m
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print('\n=== 官方六指标(SParC dev 全量,单一 Qwen3-8B,免训练,因果口径,无 gold)===')
print(f'{"配置":26s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, m in res.items():
    print(f'{nm:26s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
a, b = res['A 现部署:过滤空结果'], res['B 收空:空结果参与聚类']
print(f'{"Δ(B−A)":26s} ' + ' '.join(f'{b[c]-a[c]:+7.2f}' for c in cols))
