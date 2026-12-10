#!/usr/bin/env python3
"""对一份部署提交(pred.sql)先做 e143 等价改写,再用官方评测器算六指标;与原版并列输出。"""
import json, os, sys
from collections import defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e143_em_diagnosis')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
Example.configuration('sparc')
from normalize import normalize
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
dev = load_dialogues('sparc', 'dev')
OUT = 'src/experiments/e143_em_diagnosis'
def official(sqls, tag):
    by = defaultdict(dict)
    for r, s in zip(R, sqls): by[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/rep_{t}_{tag}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/rep_{t}_{tag}.txt')
        m[f'QM-{t.upper()}'] = 100 * qm; m[f'IM-{t.upper()}'] = 100 * im; m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    return m
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
src = sys.argv[1]; tag = sys.argv[2]
pred = [l.strip() for blk in open(src, encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
norm = []; n = 0
for r, s in zip(R, pred):
    s2, ch = normalize(s, r['db_id']); norm.append(s2); n += ch
a = official(pred, tag + '_orig'); b = official(norm, tag + '_norm')
print(f'等价改写 {n} 轮')
print(f'  {"":<10}' + ''.join(f'{c:>8}' for c in cols))
print(f'  {"原版":<10}' + ''.join(f'{a[c]:8.2f}' for c in cols))
print(f'  {"等价改写":<8}' + ''.join(f'{b[c]:8.2f}' for c in cols))
print(f'  {"Δ":<10}' + ''.join(f'{b[c]-a[c]:+8.2f}' for c in cols))
