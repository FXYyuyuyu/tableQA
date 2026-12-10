#!/usr/bin/env python3
"""e268 取值审计(零 GPU,dev 现役部署 = e241 em6 + H1b):TS 答错轮中,"只差取值"的轮(结构 / 列 / 运算符相同,只有字面值不同)占多少,
差异按类型分:大小写 / 空格标点 / 拼写近似 / 截断或包含 / 不同实体 / 数值;以及提交字面值是否在库列值域里。用法:audit.py [pred.sql fail.txt]"""
import json, re, sys, os, difflib
from collections import Counter
sys.path[:0] = ['src', 'src/experiments/e022_constraint_audit']; _a = sys.argv; sys.argv = ['repair.py']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from repair import col_domains
sys.argv = _a
import sqlglot
from sqlglot import exp
P = sys.argv[1] if len(sys.argv) > 1 else 'src/experiments/e160_shape_values/out/pred_e263_A.sql'
FL = sys.argv[2] if len(sys.argv) > 2 else 'src/experiments/e160_shape_values/out/dev_ts_e263_A.txt'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
pred = [l.rstrip('\n') for l in open(P) if l.strip()]
fails = {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(FL).read())}


def lits(sql):
    try: a = sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception: return None, None
    L = []
    for l in a.find_all(exp.Literal):
        par = l.parent; col = None
        if isinstance(par, (exp.EQ, exp.NEQ, exp.Like, exp.GT, exp.LT, exp.GTE, exp.LTE)):
            c = par.left if isinstance(par.left, exp.Column) else par.right if isinstance(par.right, exp.Column) else None
            col = c.name.lower() if c is not None else None
        L.append((l.this, l.is_string, col))
    b = a.copy()
    for l in b.find_all(exp.Literal): l.set('this', 'V'); l.set('is_string', True)
    for c in b.find_all(exp.Column): c.set('table', None)
    for t in b.find_all(exp.Table): t.set('alias', None)
    return L, b.sql(dialect='sqlite').lower()


def kind(p, g):
    if p == g: return '相同'
    if p.lower() == g.lower(): return '大小写'
    n = lambda s: re.sub(r'[\s\W_]+', '', s.lower())
    if n(p) == n(g): return '空格/标点'
    if p.lower() in g.lower() or g.lower() in p.lower(): return '截断/包含'
    if difflib.SequenceMatcher(None, p.lower(), g.lower()).ratio() >= 0.75: return '拼写近似'
    try: float(p); float(g); return '数值不同'
    except ValueError: pass
    return '不同实体'


DOM = {}
c = Counter(); ex = []
wrong = [q for q, r in enumerate(R) if (int(r['dialog_id']), r['turn_id']) in fails]
for q in wrong:
    r = R[q]; lp, sp = lits(pred[q]); lg, sg = lits(r['gold'])
    if lp is None or lg is None: c['解析失败'] += 1; continue
    if sp != sg or len(lp) != len(lg): continue
    diffs = [(a[0], b[0], a[2]) for a, b in zip(sorted(lp, key=str), sorted(lg, key=str)) if a[0] != b[0]]
    if not diffs: c['骨架与取值都同(别名/写法差)'] += 1; continue
    db = r['db_id']
    if db not in DOM: DOM[db] = col_domains(f'data/sparc/database/{db}/{db}.sqlite')
    ks = [kind(p, g) for p, g, _ in diffs]
    ind = [bool(col and DOM[db].get(col) and p.lower() in DOM[db][col]) for p, g, col in diffs]
    c['只差取值'] += 1
    for k, i in zip(ks, ind): c[f'  {k}|{"提交值在库" if i else "提交值不在库"}'] += 1
    ex.append(f'[{q} {db}] {r["question"]}\n   提交: {pred[q]}\n   gold: {r["gold"]}\n   差: {diffs}')
print(f'dev 现役部署:TS 答错 {len(wrong)} 轮')
for k, v in sorted(c.items()): print(f'  {k}: {v}')
open('src/experiments/e268_value_audit/value_only_cases.txt', 'w').write('\n'.join(ex))
