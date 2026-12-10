#!/usr/bin/env python3
"""e225 诊断(用户第 1 点:追问经验为什么失败):e218 追问注入在 dev / train 上的改对 / 改错轮,注入后 SQL 是否向检索到的经验里
他库"正确 SQL"的结构靠拢(结构模仿)。结构相似度 = 成分级一致(SEL 列数 / 表数 / WHERE 条件数 / GROUP / ORDER / LIMIT / NEST / SETOP / 聚合种类)。
对比:注入前 SQL 与经验 SQL 的相似度 vs 注入后;以及注入后 SQL 相对本链上一轮 SQL 的结构改动量(改动是否被经验带大)。"""
import json, os, re, sys
import numpy as np
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, turns, labels, retrieve, label_bank
import sqlglot
from sqlglot import exp

def shape(sql):
    c = comps(sql)
    if not c: return None
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    aggs = tuple(sorted({f.key for f in a.find_all(exp.AggFunc)}))
    return dict(nsel=len(c['SEL']), ntab=len(c['FROM']), nwh=len(c['WHERE']), grp=bool(c['GROUP']), ordr=c['ORDER'] is not None,
                lim=c['LIMIT'] is not None, nest=c['NEST'], setop=c['SETOP'], aggs=aggs, hav=c['HAVING'] is not None)

def sim(a, b):
    if not a or not b: return None
    return np.mean([a[k] == b[k] for k in a])

B = label_bank('src/experiments/e216_first_bank/bank_follow.jsonl')
RUNS = {'train': ('e216_e055fp_firstA', 'e218_e055fp_followbank'), 'dev': ('e215d_e055fp_lessonfirst', 'e218d_e055fp_followbank')}
for split, (ra, rb) in RUNS.items():
    S = {}
    for r in (ra, rb):
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); S[(r, str(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    la, lb = labels(split)
    for kind in ('改对', '改错', 'SQL 变但对错不变'):
        d_before, d_after, d_chg_a, d_chg_b, n = [], [], [], [], 0
        for row in turns(split):
            k, db, pq, q = row[:4]
            if k[1] == 0: continue
            a, b = la(k), lb(k)
            if a is None or b is None: continue
            sa, sb = S[(ra, *k)], S[(rb, *k)]
            if sa == sb: continue
            if kind == '改对' and not (b and not a): continue
            if kind == '改错' and not (a and not b): continue
            if kind.startswith('SQL') and a != b: continue
            L = [shape(x['gold']) for x in retrieve(B, db, pq, q)]
            A, Bs = shape(sa), shape(sb)
            pa, pb = shape(S[(ra, k[0], k[1] - 1)]), shape(S[(rb, k[0], k[1] - 1)])
            if not (A and Bs): continue
            n += 1
            d_before.append(max(sim(A, x) or 0 for x in L)); d_after.append(max(sim(Bs, x) or 0 for x in L))
            if pa and pb: d_chg_a.append(1 - sim(A, pa)); d_chg_b.append(1 - sim(Bs, pb))
        print(f'## {split} {kind} {n} 轮:与经验 SQL 最大结构相似度 注入前 {np.mean(d_before):.3f} → 注入后 {np.mean(d_after):.3f};'
              f'相对本链上一轮的结构改动量 {np.mean(d_chg_a):.3f} → {np.mean(d_chg_b):.3f}')
