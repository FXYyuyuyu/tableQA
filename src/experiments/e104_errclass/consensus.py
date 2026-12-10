#!/usr/bin/env python3
"""能力层里的"一致误读":8 个候选给出同一个错答案的 77 轮,到底把什么读错了?
先判定误读发生在哪一层(表/连接 -> 分组 -> 聚合 -> 投影),再细看聚合与分组。
口径同 e103。"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from analyze_error_types import build_schema, split_elements
import sqlglot
from sqlglot import exp
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
SCHEMA = build_schema('data/sparc/tables.json')
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def ex_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else \
            (tuple(sorted(e.rows)), len(e.columns), tuple(c.lower() for c in e.columns))
    return _EX[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


SIG, COL, FRM, TS = [], [], [], []
for r in R:
    db = r['db_id']; ss, cc, ff, tt = [], [], [], []
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        ss.append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
        cc.append(None if e is None else e[2]); ff.append(float(SIGN @ form(c['sql'])))
        tt.append(bool(c['ts']))
    SIG.append(ss); COL.append(cc); FRM.append(ff); TS.append(tt)
TSA = np.array(TS)
ORC = TSA.any(1)

cap = [t for t in range(len(R)) if not ORC[t]]
cons = [t for t in cap if len({SIG[t][i] for i in range(8) if SIG[t][i] is not None}) == 1]
print(f'能力层 {len(cap)} 轮,其中一致误读 {len(cons)} 轮\n')


def feats(sql):
    """结构成分抽取;失败返回 None。"""
    try: ast = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if ast is None: return None
    aggs = Counter()
    for cls, nm in ((exp.Count, 'COUNT'), (exp.Sum, 'SUM'), (exp.Avg, 'AVG'),
                    (exp.Max, 'MAX'), (exp.Min, 'MIN')):
        n = len(list(ast.find_all(cls)))
        if n: aggs[nm] = n
    gb = set()
    for g in ast.find_all(exp.Group):
        gb |= {c.name.lower() for c in g.find_all(exp.Column)}
    cnt_star = any(isinstance(c.this, exp.Star) for c in ast.find_all(exp.Count) if c.this is not None)
    cnt_dist = any(c.args.get('distinct') for c in ast.find_all(exp.Count))
    tabs = {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
    return dict(aggs=aggs, agg_kinds=frozenset(aggs), gb=gb, has_gb=bool(gb),
                cnt_star=cnt_star, cnt_dist=cnt_dist, tabs=tabs,
                has_having=ast.find(exp.Having) is not None,
                has_where=ast.find(exp.Where) is not None,
                has_order=ast.find(exp.Order) is not None,
                has_limit=ast.find(exp.Limit) is not None,
                nested=len(list(ast.find_all(exp.Select))) > 1)


# ---------- 1. 误读发生在哪一层 ----------
print('=' * 88)
print('1. 一致误读发生在哪一层(自底向上,取第一处不同)')
print('=' * 88)
layer = Counter(); detail = defaultdict(list)
for t in cons:
    g = feats(R[t]['gold']); p = feats(R[t]['cands'][0]['sql'])
    if g is None or p is None: layer['解析失败'] += 1; continue
    if g['tabs'] != p['tabs']: L = '表集合'
    elif g['nested'] != p['nested']: L = '是否用嵌套子查询'
    elif g['has_gb'] != p['has_gb']: L = '是否分组'
    elif g['gb'] != p['gb']: L = '分组键选错'
    elif g['agg_kinds'] != p['agg_kinds']: L = '聚合函数种类'
    elif g['cnt_star'] != p['cnt_star'] or g['cnt_dist'] != p['cnt_dist']: L = 'COUNT 粒度'
    elif g['has_having'] != p['has_having']: L = 'HAVING 有无'
    elif g['has_where'] != p['has_where']: L = 'WHERE 有无'
    elif g['has_order'] != p['has_order'] or g['has_limit'] != p['has_limit']: L = '排序/截断'
    else: L = '仅投影或字面量'
    layer[L] += 1; detail[L].append(t)
for k, v in layer.most_common():
    print(f'  {k:<22}{v:>4}  {100*v/len(cons):>5.1f}%')

# ---------- 2. 聚合与分组的具体读法 ----------
print('\n' + '=' * 88)
print('2. 聚合 / 分组的具体误读方向')
print('=' * 88)
gb_miss = gb_extra = 0; agg_pairs = Counter(); cnt_gran = Counter()
for t in cons:
    g = feats(R[t]['gold']); p = feats(R[t]['cands'][0]['sql'])
    if g is None or p is None: continue
    if g['has_gb'] and not p['has_gb']: gb_miss += 1
    if p['has_gb'] and not g['has_gb']: gb_extra += 1
    if g['agg_kinds'] != p['agg_kinds']:
        agg_pairs[(','.join(sorted(g['agg_kinds'])) or '无',
                   ','.join(sorted(p['agg_kinds'])) or '无')] += 1
    if 'COUNT' in g['agg_kinds'] and 'COUNT' in p['agg_kinds']:
        if g['cnt_star'] != p['cnt_star'] or g['cnt_dist'] != p['cnt_dist']:
            cnt_gran[(f"gold:{'*' if g['cnt_star'] else ('DISTINCT' if g['cnt_dist'] else '列')}",
                      f"pred:{'*' if p['cnt_star'] else ('DISTINCT' if p['cnt_dist'] else '列')}")] += 1
print(f'  gold 分组而模型没分组:{gb_miss}    模型分组而 gold 没分组:{gb_extra}')
print('\n  聚合函数种类错配(gold -> pred),前 8:')
for (a, b), n in agg_pairs.most_common(8):
    print(f'    {a:<12} -> {b:<12} {n:>3}')
print('\n  COUNT 粒度错配:')
for (a, b), n in cnt_gran.most_common():
    print(f'    {a:<16} {b:<16} {n:>3}')

# ---------- 3. 这些轮的问句长什么样 ----------
print('\n' + '=' * 88)
print('3. 主要误读层的实例(各 3 条)')
print('=' * 88)
for L in ('是否分组', '分组键选错', '聚合函数种类', 'COUNT 粒度'):
    if not detail[L]: continue
    print(f'\n--- {L}({len(detail[L])} 轮)')
    for t in detail[L][:3]:
        print(f'  Q : {R[t]["question"]}')
        print(f'  金: {R[t]["gold"]}')
        print(f'  预: {R[t]["cands"][0]["sql"]}')
json.dump({k: [int(x) for x in v] for k, v in detail.items()},
          open('src/experiments/e104_errclass/consensus.json', 'w'))
print('\n写出 consensus.json')

# ---------- 4. 关键核查:这 77 轮里有多少是"原库上与 gold 同结果、只被扰动库判负" ----------
print('\n' + '=' * 88)
print('4. 核查:一致误读是真误读,还是评测口径的严格性?')
print('=' * 88)
same_orig = []; diff_orig = []
for t in cons:
    db = R[t]['db_id']
    ge = ex_of(R[t]['gold'], db); pe = ex_of(R[t]['cands'][0]['sql'], db)
    if ge is not None and pe is not None and ge[0] == pe[0] and ge[1] == pe[1]:
        same_orig.append(t)
    else:
        diff_orig.append(t)
print(f'  原库(dev 单库)上执行结果与 gold **完全相同**,但 test-suite 判负:'
      f'{len(same_orig)} / {len(cons)} = {100*len(same_orig)/len(cons):.1f}%'
      f'  = 全量 {100*len(same_orig)/len(R):.2f}pp')
print(f'  原库上结果就与 gold 不同(真误读):{len(diff_orig)} = '
      f'{100*len(diff_orig)/len(cons):.1f}%  = 全量 {100*len(diff_orig)/len(R):.2f}pp')

lay = Counter()
for t in diff_orig:
    g = feats(R[t]['gold']); p = feats(R[t]['cands'][0]['sql'])
    if g is None or p is None: lay['解析失败'] += 1; continue
    if g['tabs'] != p['tabs']: L = '表集合'
    elif g['nested'] != p['nested']: L = '是否用嵌套子查询'
    elif g['has_gb'] != p['has_gb']: L = '是否分组'
    elif g['gb'] != p['gb']: L = '分组键选错'
    elif g['agg_kinds'] != p['agg_kinds']: L = '聚合函数种类'
    elif g['cnt_star'] != p['cnt_star'] or g['cnt_dist'] != p['cnt_dist']: L = 'COUNT 粒度'
    elif g['has_having'] != p['has_having']: L = 'HAVING 有无'
    elif g['has_where'] != p['has_where']: L = 'WHERE 有无'
    elif g['has_order'] != p['has_order'] or g['has_limit'] != p['has_limit']: L = '排序/截断'
    else: L = '仅投影或字面量'
    lay[L] += 1
print(f'\n  只看**真误读**的 {len(diff_orig)} 轮,误读层分布:')
for k, v in lay.most_common():
    print(f'    {k:<22}{v:>4}  {100*v/max(len(diff_orig),1):>5.1f}%')

print('\n  "原库同结果却判负"的例子(前 3):')
for t in same_orig[:3]:
    print(f'    Q : {R[t]["question"]}')
    print(f'    金: {R[t]["gold"]}')
    print(f'    预: {R[t]["cands"][0]["sql"]}')
