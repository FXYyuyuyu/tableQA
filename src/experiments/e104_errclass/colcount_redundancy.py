#!/usr/bin/env python3
"""集合算子/IN 子查询列数校验:是否与"执行报错即排除"冗余?"""
import json, os, sys
from collections import Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
import sqlglot
from sqlglot import exp
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.common import bootstrap_paths
bootstrap_paths()


def outer_select(node):
    while isinstance(node, (exp.Union, exp.Except, exp.Intersect)):
        node = node.this
    if isinstance(node, exp.Subquery):
        node = node.this
        while isinstance(node, (exp.Union, exp.Except, exp.Intersect)):
            node = node.this
    return node if isinstance(node, exp.Select) else None


def ncols(sel):
    if sel is None: return None
    if any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))
           for e in sel.selects):
        return None
    return len(sel.selects)


def mismatch(sql):
    try: ast = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: return None
    if ast is None: return None
    for op in ast.find_all(exp.Union, exp.Except, exp.Intersect):
        l = ncols(outer_select(op.this)); r = ncols(outer_select(op.expression))
        if l and r and l != r: return '集合算子两侧列数不等'
    for inn in ast.find_all(exp.In):
        q = inn.args.get('query')
        if q is not None:
            n = ncols(outer_select(q))
            if n and n > 1: return 'IN 子查询返回多列'
    return None


def has_setop(sql):
    try: ast = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: return False
    return ast is not None and ast.find(exp.Union, exp.Except, exp.Intersect) is not None


def err_text(e):
    for a in ('error', 'err', 'message', 'msg', 'exc'):
        v = getattr(e, a, None)
        if v: return str(v)
    return ''


def audit(name, items):
    """items: [(sql, gold, db, ts_or_None)]"""
    tab = Counter(); nset = 0; examples = []
    for sql, gold, db, ts in items:
        if has_setop(sql): nset += 1
        m = mismatch(sql)
        if not m: continue
        e = executor.run(sql or '', db)
        ok = e.status == 'ok'
        if ts is None: ts = bool(ex_correct(sql, gold, db))
        tab[(m, ok, ts)] += 1
        if ok and len(examples) < 3: examples.append(sql)
    tot = sum(tab.values())
    exec_ok = sum(v for (m, ok, ts), v in tab.items() if ok)
    ts_ok = sum(v for (m, ok, ts), v in tab.items() if ts)
    print(f'\n=== {name}:候选 {len(items)},含集合算子 {nset} ===')
    print(f'  列数不一致(sqlglot 判定)共 {tot}:其中**能执行成功** {exec_ok},TS 正确 {ts_ok}')
    for (m, ok, ts), v in sorted(tab.items()):
        print(f'    {m:<16} 执行{"成功" if ok else "报错"}  TS{"对" if ts else "错"}  {v}')
    for s in examples: print('    [能执行的样例]', s[:160])
    return dict(name=name, n=len(items), setop=nset, mismatch=tot, exec_ok=exec_ok, ts_ok=ts_ok)


out = []
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
out.append(audit('本地部署池 8 候选(1203 轮)',
                 [(c['sql'], r['gold'], r['db_id'], bool(c['ts'])) for r in R for c in r['cands']]))
for d in ('e100_cond', 'e100_cond_e054', 'e100_cond_e057', 'e101_cond1'):
    p = f'src/runs/{d}/traces.jsonl'
    if not os.path.exists(p): continue
    T = [json.loads(l) for l in open(p, encoding='utf-8')]
    out.append(audit(f'{d}(API 生成)', [(t.get('pred_sql'), t['gold'], t['db_id'], None) for t in T]))

# 直接用执行报错文本再核一次:本地池里所有执行报错的候选,报错原因分布
print('\n=== 本地池执行报错候选的报错原因(按关键词)===')
why = Counter(); nerr = 0
for r in R:
    for c in r['cands']:
        e = executor.run(c['sql'] or '', r['db_id'])
        if e.status == 'ok': continue
        nerr += 1; t = err_text(e).lower()
        if 'same number of result columns' in t: why['集合算子列数不等'] += 1
        elif 'sub-select returns' in t: why['子查询返回列数不符'] += 1
        elif 'no such column' in t: why['列不存在'] += 1
        elif 'no such table' in t: why['表不存在'] += 1
        elif 'syntax' in t: why['语法错误'] += 1
        elif not t: why['(无报错文本字段)'] += 1
        else: why['其他'] += 1
print(f'  执行报错候选共 {nerr}')
for k, v in why.most_common(): print(f'    {k:<18}{v}')
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'colcount_redundancy.json'), 'w'),
          ensure_ascii=False, indent=1)
