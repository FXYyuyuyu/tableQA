#!/usr/bin/env python3
"""复现 e100_diag.py 的正则列数判定,逐条对照 AST 判定与实际执行状态。"""
import json, os, re, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
import sqlglot
from sqlglot import exp
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.common import bootstrap_paths
bootstrap_paths()


def setop_parts(s):                       # 逐字照搬 e100_diag.py 第 110-119 行
    t = re.sub(r'\s+', ' ', (s or '').lower())
    for op in ('except', 'intersect', 'union'):
        if f' {op} ' in t:
            L, Rr = t.split(f' {op} ', 1)
            def ncol(x):
                m = re.search(r'select\s+(?:distinct\s+)?(.*?)\s+from\s', x + ' ')
                return len([y for y in m.group(1).split(',') if y.strip()]) if m else -1
            return op, ncol(L), ncol(Rr), L, Rr
    return None, -1, -1, '', ''


def depth_at_split(s, op):
    t = re.sub(r'\s+', ' ', (s or '').lower()); i = t.find(f' {op} ')
    return t[:i].count('(') - t[:i].count(')')


def ast_counts(sql):
    try: ast = sqlglot.parse_one(sql, read='sqlite')
    except Exception as e: return f'解析失败:{e}'[:60]
    out = []
    for node in ast.find_all(exp.Union, exp.Except, exp.Intersect):
        def n(x):
            while isinstance(x, (exp.Union, exp.Except, exp.Intersect, exp.Subquery)): x = x.this
            return len(x.selects) if isinstance(x, exp.Select) else '?'
        out.append(f'{type(node).__name__}:{n(node.this)}|{n(node.expression)}')
    return ', '.join(out) or '无集合算子'


tot = flagged = 0
for d in ('e100_cond', 'e100_cond_e054', 'e100_cond_e057'):
    T = [json.loads(l) for l in open(f'src/runs/{d}/traces.jsonl', encoding='utf-8')]
    for tr in T:
        s = tr.get('pred_sql') or ''
        op, l_, r_, L, Rr = setop_parts(s)
        if op is None: continue
        tot += 1
        if l_ > 0 and r_ > 0 and l_ != r_:
            flagged += 1
            e = executor.run(s, tr['db_id'])
            ts = bool(ex_correct(s, tr['gold'], tr['db_id']))
            print(f'\n[{flagged}] {d}  轮 {tr["dialog_id"]}-{tr["turn_id"]}')
            print(f'  正则判定:{op} 左 {l_} 列 / 右 {r_} 列;切分点括号深度 {depth_at_split(s, op)}')
            print(f'  AST 判定:{ast_counts(s)}')
            print(f'  执行 {e.status}   TS {"对" if ts else "错"}')
            print(f'  SQL:{s[:260]}')
print(f'\n合计:正则识别到集合算子 {tot} 条,判为列数不一致 {flagged} 条')
