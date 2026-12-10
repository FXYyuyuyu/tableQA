#!/usr/bin/env python3
"""e273:复刻选择在 dev 上与真部署栈(e271 栈 X 提交)逐轮对齐;并报两划分复刻准确率。"""
import json, os, sys
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S
for sp, route in (('dev', 'src/runs/e140_route_det/traces.jsonl'), ('train', None)):
    T = S.prepare(sp, route)
    ch = [S.select(t) for t in T]
    acc = 100 * sum(c['ok'] for c in ch) / len(T)
    line = f'{sp}:{len(T)} 轮,复刻选择准确率 {acc:.2f}'
    if sp == 'dev':
        X = [l.rstrip('\n') for l in open('src/experiments/e236_pool_prev_hint/out/pred_e271_X.sql') if l.strip()]
        same = sum(c['sql'] == x for c, x in zip(ch, X)); line += f' | 与部署栈 X 提交逐字相同 {same}/{len(T)}'
    print(line, flush=True)
