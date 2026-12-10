#!/usr/bin/env python3
"""e143-c:评测器兼容的等价改写(只动写法,不动语义)。
仅当原 SQL 官方解析器解析失败时尝试;改写后须 ① 能被解析 ② 在**原库**上与原 SQL 执行结果完全一致,才采用。
改写规则:表别名补 AS;IN (值列表) → OR 链;未被引用的列别名去掉;<> → !=。"""
import json, os, re, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
import sqlglot
from sqlglot import exp
from eval.process_sql import get_schema, Schema, get_sql
from t2sql import executor
DD = dataset_dir('sparc'); _SC = {}
def schema(db):
    if db not in _SC: _SC[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    return _SC[db]
def parses(sql, db):
    try: get_sql(schema(db), sql); return True
    except Exception: return False
def _in_to_or(node):
    if isinstance(node, exp.In) and node.args.get('expressions') and not node.args.get('query'):
        vals = node.args['expressions']
        ors = [exp.EQ(this=node.this.copy(), expression=v.copy()) for v in vals]
        out = ors[0]
        for o in ors[1:]: out = exp.Or(this=out, expression=o)
        return exp.Paren(this=out)
    return node
def rewrite(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    t = t.transform(_in_to_or)
    for sel in t.find_all(exp.Select):                       # 去掉未被引用的列别名
        names = {a.alias.lower() for a in sel.expressions if isinstance(a, exp.Alias)}
        rest = ' '.join(x.sql().lower() for k, x in sel.args.items() if k != 'expressions' and isinstance(x, exp.Expression))
        new = []
        for a in sel.expressions:
            if isinstance(a, exp.Alias) and not re.search(r'\b' + re.escape(a.alias.lower()) + r'\b', rest):
                new.append(a.this)
            else: new.append(a)
        sel.set('expressions', new)
    out = t.sql(dialect='sqlite')                              # sqlglot 输出会给表别名补 AS
    return out.replace('<>', '!=')
def same_result(a, b, db):
    e1, e2 = executor.run(a, db), executor.run(b, db)
    return (e1.status == 'ok' and e2.status == 'ok' and len(e1.columns) == len(e2.columns)
            and sorted(map(tuple, e1.rows), key=repr) == sorted(map(tuple, e2.rows), key=repr))
def normalize(sql, db):
    """返回 (新 SQL, 是否改写)。解析得了就原样返回。"""
    if not sql or parses(sql, db): return sql, False
    new = rewrite(sql)
    if new and parses(new, db) and same_result(sql, new, db): return new, True
    return sql, False
if __name__ == '__main__':
    from t2sql.genutil import ex_correct
    S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    pred = [l.strip() for blk in open(f'{S}/pred_e141p_X.sql', encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
    bad = json.load(open('src/experiments/e143_em_diagnosis/unparsable_turns.json'))
    fixed = 0; ts_changed = 0
    for t in bad:
        new, ch = normalize(pred[t], R[t]['db_id'])
        if ch:
            fixed += 1
            if bool(ex_correct(new, R[t]['gold'], R[t]['db_id'])) != bool(ex_correct(pred[t], R[t]['gold'], R[t]['db_id'])): ts_changed += 1
    print(f'无法解析 {len(bad)} 轮 → 等价改写后可解析 {fixed} 轮;其中 TS 判定改变 {ts_changed} 轮(应为 0)')
