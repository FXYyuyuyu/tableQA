#!/usr/bin/env python3
"""e252 取值挂列(J5,train 设计)。e154:EX 对 TS 错的首因是"取值挂错列"(原库里同一取值出现在多个列,原库结果相同、测试库区分)。
对池答案 WHERE 中的 列 = '字符串' 条件:在原库查询所涉表里找出含该取值的全部列(候选列);若 ≥2 个候选列 = 有歧义。
比较预测列与 gold 列(gold 用同一取值时):一致 / 不一致;并测几条确定性消歧规则选 gold 列的准确率:
 Q 列名词与问句重叠最多;T 优先问句里点到的表;F 当前预测(基线)。用法:vcol_j5.py train|dev"""
import json, os, re, sys, sqlite3
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
import sqlglot
from sqlglot import exp

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
_V = {}


def cols_with(db, tables, val):
    key = (db, tuple(sorted(tables)), val.lower())
    if key in _V: return _V[key]
    con = sqlite3.connect(db_path('sparc', db)); out = []
    try:
        for t in tables:
            try: info = con.execute(f'PRAGMA table_info("{t}")').fetchall()
            except Exception: continue
            for _, c, ty, *_ in info:
                try:
                    if con.execute(f'SELECT 1 FROM "{t}" WHERE lower(CAST("{c}" AS TEXT)) = ? LIMIT 1', (val.lower(),)).fetchone(): out.append((t.lower(), c.lower()))
                except Exception: pass
    finally: con.close()
    _V[key] = out; return out


def eqs(sql):
    try: t = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None, []
    tabs = {tb.name.lower() for tb in t.find_all(exp.Table)}
    al = {(tb.alias_or_name or tb.name).lower(): tb.name.lower() for tb in t.find_all(exp.Table)}
    out = []
    for e in t.find_all(exp.EQ):
        l, r = e.left, e.right
        if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string:
            tb = al.get(l.table.lower()) if l.table else None
            out.append((tb, l.name.lower(), r.this))
    return tabs, out


def toks(s): return {w[:-1] if w.endswith('s') and len(w) > 3 else w for w in re.findall(r'[a-z]+', (s or '').lower().replace('_', ' '))}


def main():
    if SPLIT == 'train':
        rows = [json.loads(l) for l in open('src/experiments/e248_ops_check/train_pool_vote.jsonl')]
        tr = sorted(map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl')), key=lambda t: (int(t['dialog_id']), t['turn_id']))
        Q = [t['question'] for t in tr]
        rows = [dict(r, question=q) for r, q in zip(rows, Q)]
    else:
        import collections
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        by = collections.defaultdict(dict)
        for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
        lines = [l.rstrip('\n') for l in open('src/experiments/e242_first_em/pred_e241_em6.sql')]; it = iter(lines); dep = []
        for i in range(max(by) + 1):
            if i > 0: next(it)
            for j in sorted(by.get(i, {})): dep.append(next(it))
        rows = [dict(pred_sql=s, gold=r['gold'], db_id=r['db_id'], question=r['question']) for s, r in zip(dep, R)]
    C = Counter(); ex = []
    for r in rows:
        tabs, pe = eqs(r['pred_sql']); gt, ge = eqs(r['gold'])
        if not pe or tabs is None: continue
        gmap = {v.lower(): c for _, c, v in ge}
        for tb, c, v in pe:
            cand = cols_with(r['db_id'], tabs, v)
            if len(cand) < 2: continue
            C['歧义取值'] += 1
            if v.lower() not in gmap: C['gold 未用该取值'] += 1; continue
            g = gmap[v.lower()]; C['可比'] += 1; C['预测=gold'] += c == g
            qt = toks(r['question'])
            q_pick = max(cand, key=lambda x: (len(toks(x[1]) & qt), x[1] == c))[1]
            C['Q 规则=gold'] += q_pick == g
            if c != g and len(ex) < 12: ex.append((r['question'], v, c, g, [x[1] for x in cand]))
    print(f'== {SPLIT}:WHERE 字符串取值在原库多列出现(歧义){C["歧义取值"]} 处;gold 用同一取值可比 {C["可比"]} 处')
    print(f'   预测列 = gold 列 {C["预测=gold"]}({100*C["预测=gold"]/max(C["可比"],1):.1f}%);Q 规则(列名词∩问句最多)= gold {C["Q 规则=gold"]}')
    for q, v, c, g, cs in ex: print(f'   {q} | {v!r}:预测 {c} / gold {g} / 候选 {cs}')


if __name__ == '__main__':
    main()
