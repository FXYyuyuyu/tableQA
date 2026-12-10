#!/usr/bin/env python3
"""接 repair_scope:R1/R2 作为"多数"比作"一票"多 +0.42。那么其他已验证正向机制能否同样受益?

关键判据(由 R1/R2 与 plan 协议两个对照推出的原则):
    **让机制成为众数会放大它 —— 但前提是它在单候选上是正的。**
    R1/R2 单候选 +0.34(66.33→66.67)⇒ 全池施加 +0.50
    plan 协议单候选 −0.37(第 32 节同源对照)⇒ 全池施加 −1.58 SIG
所以对每个候选机制,先量它的**单候选符号**,再决定要不要做成多数。

本脚本量三个候选侧机制在**同源**条件下的单候选符号:
  H2 投影约定 proj_conv(e044_projconv,本地,transition_k=0)
  骨架优先 skeleton(e053_skeleton)
  M-Schema(e029_mschema_qwen)
对照基座:e017_think_qwen(纯 think 无检索,与 e044/e053/e029 同为 transition_k=0)。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}
def repair(sql, db):
    if db not in _FSUP: _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    if s2: sql = s2
    return sql

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
KEY = [(r['dialog_id'], r['turn_id']) for r in R]
ARMS = {'e017 基座(think 无检索)': 'e017_think_qwen',
        'e044 +H2投影约定': 'e044_projconv',
        'e053 +骨架优先': 'e053_skeleton',
        'e029 +M-Schema': 'e029_mschema_qwen',
        'e018 纯think朴素': 'e018_plain_think_qwen'}
SRC = {}
for nm, run in ARMS.items():
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t.get('pred_sql', '') or ''
    SRC[nm] = d
def work(a):
    k, db, gold, nm = a
    raw = SRC[nm].get(k, '')
    try: sql = repair(raw, db) if raw else ''
    except Exception: sql = raw
    return bool(ex_correct(sql, gold, db)) if sql else False
with ProcessPoolExecutor(max_workers=20) as ex:
    res = list(ex.map(work, [(k, r['db_id'], r['gold'], nm) for nm in ARMS for k, r in zip(KEY, R)],
                      chunksize=32))
V = {}; i = 0
for nm in ARMS:
    V[nm] = np.array(res[i:i+len(R)], int); i += len(R)
b = V['e017 基座(think 无检索)']
D = np.array([min(r['turn_id'], 3) for r in R])
print('=== 候选侧机制的单候选符号(同基座 e017,均为 transition_k=0,R1/R2 后)===')
print(f'  {"臂":26s} {"TS":>6s} {"Δ vs e017":>10s} {"赢/输":>9s} '
      f'{"turn0":>6s} {"turn1":>6s} {"turn2":>6s} {"turn3+":>6s}')
for nm in ARMS:
    v = V[nm]
    w = int(((v == 1) & (b == 0)).sum()); l = int(((v == 0) & (b == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    dep = ' '.join(f'{100*v[D==d].mean():6.2f}' for d in range(4))
    tail = '' if nm.startswith('e017') else \
        f'{100*(v.mean()-b.mean()):+10.2f} {w:4d}/{l:<4d}'
    print(f'  {nm:26s} {100*v.mean():6.2f} {tail if tail else "":21s} {dep}'
          + (f'  χ²={chi:.2f}{" SIG" if chi > 3.84 else ""}' if tail else ''))
print(f'\n  判据:单候选为正的机制才值得做成众数(R1/R2 单候选 +0.34 ⇒ 全池 +0.50;')
print(f'        plan 协议单候选 −0.37 ⇒ 全池 −1.58 SIG)')
