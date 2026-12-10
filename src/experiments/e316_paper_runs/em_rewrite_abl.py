#!/usr/bin/env python3
"""e316 评测协议消融用:e242 em_rewrite.py 的副本,只多两个开关(其余逐字相同,无开关时输出与原脚本一致):
NO_BASE=1 不做 W1 / W2(COUNT(主键) / 单表 COUNT(DISTINCT 主键) → COUNT(*));NO_H1B=1 不做 H1b(删只用于排序的聚合列);
CACHE=<候选缓存> 换数据集(CoSQL dev 20 库与 SParC dev 逐字节相同,tables.json 主键定义通用)。
用法同原脚本:INPRED=… [W4=1 …] em_rewrite_abl.py dev <输出>"""
import json, os, sys
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e158_calibration_hints', 'src/experiments/e143_em_diagnosis']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp
import anatomy as A
from eval.evaluation import Evaluator
TB = {t['db_id']: t for t in json.load(open('data/sparc/tables.json'))}
def pks(db):
    t = TB[db]; tabs = [x.lower() for x in t['table_names_original']]; out = set()
    for p in t['primary_keys']:
        for j in (p if isinstance(p, list) else [p]):
            ti, c = t['column_names_original'][j]
            if not isinstance(p, list): out.add((tabs[ti], c.lower()))
    return out
def _fix_not(q):
    """sqlglot 把 x NOT IN / x NOT LIKE 写成 NOT x IN / NOT x LIKE,官方评测器解析成另一结构;还原成标准写法。"""
    import re as _re
    return _re.sub(r'(?i)\bNOT\s+([\w\.]+)\s+(IN|LIKE)\b', r'\1 NOT \2', q)


def _up(s):
    p = s.parent
    while isinstance(p, (exp.Subquery, exp.Paren)): p = p.parent
    return p


def rewrite(sql, db):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    P = pks(db); changed = False
    for s in (list(a.find_all(exp.Select)) if not os.environ.get('NO_BASE') else []):   # e316:NO_BASE 关掉 W1 / W2
        al = {}
        for tb in s.find_all(exp.Table):
            if tb.find_ancestor(exp.Select) is s: al[(tb.alias_or_name or tb.name).lower()] = tb.name.lower()
        tabs = set(al.values()); single = len(tabs) == 1 and not s.args.get('joins')
        if any((j.args.get('side') or '').upper() in ('LEFT', 'RIGHT', 'FULL') for j in (s.args.get('joins') or [])): continue   # 外连接下 COUNT(主键) ≠ COUNT(*)
        for c in list(s.find_all(exp.Count)):
            if c.find_ancestor(exp.Select) is not s: continue
            arg = c.this; dist = isinstance(arg, exp.Distinct)
            col = arg.expressions[0] if dist and arg.expressions else arg
            if not isinstance(col, exp.Column) or isinstance(col.this, exp.Star): continue
            t = al.get(col.table.lower()) if col.table else (next(iter(tabs)) if len(tabs) == 1 else None)
            if t is None or (t, col.name.lower()) not in P: continue
            if dist and not single: continue
            c.set('this', exp.Star()); changed = True
    if os.environ.get('W3'):                              # W3:单表、投影含该表主键 ⇒ 行不重复,去掉 DISTINCT 结果恒等
        for s in list(a.find_all(exp.Select)):
            if not s.args.get('distinct') or s.args.get('joins') or s.args.get('group'): continue
            tbs = [tb for tb in s.find_all(exp.Table) if tb.find_ancestor(exp.Select) is s]
            if len(tbs) != 1: continue
            t = tbs[0].name.lower()
            cols = {(e.name.lower()) for e in s.expressions if isinstance(e, exp.Column)}
            if any((t, c) in P for c in cols): s.set('distinct', None); changed = True
    if os.environ.get('W6'):                              # W6:GROUP BY 含某表主键时,同表其余分组列由主键函数决定,删去结果恒等
        for s_ in list(a.find_all(exp.Select)):
            g = s_.args.get('group')
            if not g: continue
            al = {}
            for tb in s_.find_all(exp.Table):
                if tb.find_ancestor(exp.Select) is s_: al[(tb.alias_or_name or tb.name).lower()] = tb.name.lower()
            tabs = set(al.values())
            def tab_of(col):
                return al.get(col.table.lower()) if col.table else (next(iter(tabs)) if len(tabs) == 1 else None)
            cols = [e for e in g.expressions if isinstance(e, exp.Column)]
            if len(cols) != len(g.expressions): continue
            keyt = {tab_of(c) for c in cols if tab_of(c) and (tab_of(c), c.name.lower()) in P}
            keep = [c for c in cols if tab_of(c) not in keyt or (tab_of(c), c.name.lower()) in P]
            if 0 < len(keep) < len(cols): g.set('expressions', keep); changed = True
    import re as _re
    out = _fix_not(a.sql(dialect='sqlite')) if changed else None
    if os.environ.get('W4'):                              # W4:IN / NOT IN / EXISTS 子查询内的 DISTINCT 不影响成员判断,去掉结果恒等(AST 确认后在原文上改)
        cur = out or sql
        has = any(isinstance(p, (exp.In, exp.Exists)) for s_ in a.find_all(exp.Select) if s_.args.get('distinct')
                  for p in [_up(s_)])
        if has:
            new = _re.sub(r'(?i)(\b(?:IN|EXISTS)\s*\(\s*SELECT\s+)DISTINCT\s+', r'\1', cur)
            if new != cur: out = new
    if os.environ.get('W5'):                              # W5:官方解析器解析不了时套 e143 等价改写(补 AS、IN 值列表 → OR 等;原库结果须一致)
        cur = out or sql
        try:
            import normalize as _N
            n2 = _N.normalize(cur, db)
            if n2 and n2[0] and n2[0] != cur: out = n2[0]
            elif os.environ.get('W5B') and not _N.parses(cur, db):     # W5b:WHERE 整体是一组 OR 时去掉外层括号(官方解析器不支持条件括号)
                r = _N.rewrite(cur)
                if r:
                    t2 = sqlglot.parse_one(r, read='sqlite'); w = t2.find(exp.Where)
                    if w is not None and isinstance(w.this, exp.Paren) and isinstance(w.this.this, exp.Or):
                        w.set('this', w.this.this); r = _fix_not(t2.sql(dialect='sqlite'))
                    if _N.parses(r, db) and _N.same_result(cur, r, db): out = r
        except Exception: pass
    if os.environ.get('W7'):                              # W7(e248):非 DISTINCT 的 COUNT(列) → COUNT(*)(train gold 95.7% 用 COUNT(*));只在无外连接、且原库执行结果不变时改
        cur = out or sql
        try:
            t7 = sqlglot.parse_one((cur or '').replace('"', "'"), read='sqlite'); hit7 = False
            for s7 in t7.find_all(exp.Select):
                if any((j.args.get('side') or '').upper() in ('LEFT', 'RIGHT', 'FULL') for j in (s7.args.get('joins') or [])): continue
                for c7 in s7.find_all(exp.Count):
                    if c7.find_ancestor(exp.Select) is s7 and isinstance(c7.this, exp.Column) and not isinstance(c7.this.this, exp.Star):
                        c7.set('this', exp.Star()); hit7 = True
            if hit7:
                import normalize as _N
                r7 = _fix_not(t7.sql(dialect='sqlite'))
                if _N.same_result(cur, r7, db): out = r7
        except Exception: pass
    if os.environ.get('W8'):                              # W8(e275 J1):多余连接消除 —— 被删表以单列主键连接、保留侧外键指向它(有向)、其列在本层未被使用、原库结果不变
        cur = out or sql
        try:
            if 'src/experiments/e275_em_canon' not in sys.path: sys.path.insert(0, 'src/experiments/e275_em_canon')
            import rules as _RU
            r8 = _RU.j1(cur, db)
            if r8: out = _fix_not(r8)
        except Exception: pass
    if os.environ.get('W9'):                              # W9(e305):反连接 NOT EXISTS / LEFT JOIN … IS NULL → gold 惯用的 NOT IN(官方 EM 解析器解析不了前两者;原库结果不变才改)
        cur = out or sql
        try:
            if 'src/experiments/e305_im_em' not in sys.path: sys.path.insert(0, 'src/experiments/e305_im_em')
            import w9 as _W9
            r9 = _W9.antijoin(cur, db)
            if r9: out = r9
        except Exception: pass
    for _flag, _fn in (('W11', 'w11'), ('W12', 'w12'), ('W13', 'w13'), ('W15', 'w15')):   # e305:W11 单表主键 NOT IN → EXCEPT;W12 去掉未引用的派生表别名(官方解析器不支持);W13 = (SELECT MAX|MIN) → ORDER BY … LIMIT 1(改变并列结果)
        if os.environ.get(_flag):
            cur = out or sql
            try:
                if 'src/experiments/e305_im_em' not in sys.path: sys.path.insert(0, 'src/experiments/e305_im_em')
                import w_more as _WM
                r = getattr(_WM, _fn)(cur, db)
                if r: out = r
            except Exception: pass
    return out
EV = Evaluator()
def em(sql, gold, db):
    try: return bool(EV.eval_exact_match(A.parsed(sql, db), A.parsed(gold, db)))
    except Exception: return False
split = sys.argv[1]
if split == 'train':
    T = [json.loads(l) for l in open(os.environ.get('TRAIN_ROWS', 'src/runs/e216_e055fp_firstA/traces.jsonl'))]   # e248:TRAIN_ROWS = train 池投票输出
    rows = [(t['pred_sql'], t['gold'], t['db_id']) for t in T]
else:
    from collections import defaultdict
    from h1_rule import rewrite as h1b
    R = [json.loads(l) for l in open(os.environ.get('CACHE', 'src/experiments/e081_contrastive/cache.jsonl'))]   # e316:CoSQL 用 CACHE = e220 cache_cosql.jsonl(同格式)
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open(os.environ.get('INPRED', 'src/experiments/e236_pool_prev_hint/out/pred_e241_X.sql'))]; it = iter(lines); fin = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): fin.append(next(it))
    rows = [((None if os.environ.get('NO_H1B') else h1b(s, r['question'], True)) or s, r['gold'], r['db_id']) for s, r in zip(fin, R)]   # e316:NO_H1B 关掉 H1b
hit = w = l = 0; ex = []
for s, g, db in rows:
    s2 = rewrite(s, db)
    if not s2: continue
    hit += 1; a, b = em(s, g, db), em(s2, g, db); w += (b and not a); l += (a and not b)
    if len(ex) < 4 and b != a: ex.append((s, s2, g))
print(f'{split}:{len(rows)} 轮,改写命中 {hit};EM 改对 {w} / 改错 {l}')
if split == 'dev' and len(sys.argv) > 2:                  # 写出改写后的部署预测(格式同 pred.sql)
    out = [rewrite(s, db) or s for s, g, db in rows]; it = iter(out)
    with open(sys.argv[2], 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(next(it) + '\n')
for s, s2, g in ex: print(f'   原:{s[:120]}\n   新:{s2[:120]}\n   gold:{g[:120]}')
