#!/usr/bin/env python3
"""e149-C:确定性变换候选的 oracle 探针(零模型调用,gold 只用于打分)。

对池中每条候选 SQL 施加 gold-free 的确定性变换,得到新候选;量:
  - oracle 增益:原池全错、变换后有变体答对的轮(pp);
  - 代价:每轮新增的"与池内所有答案执行结果都不同"的变体数;
  - 精度:这些"新答案"里答对的比例(可选性的代理——精度太低的变换只是往池里塞噪声)。
变换族:
  T1 列裁剪   :投影 ≥2 项时,逐一去掉一项
  T2 整行投影 :非聚合查询把投影换成 *
  T3 计数去重 :COUNT(x) → COUNT(DISTINCT x);COUNT(DISTINCT x) → COUNT(x)
  T4 DISTINCT :顶层 SELECT 加 / 去 DISTINCT
  T5 取值落地 :字符串常量与列比较、且该值不在该列中 → 换成该列里最相近的值(子串或相似度 ≥0.6)
  T6 去冗余表 :某个 JOIN 进来的表,其列只出现在 ON 条件里 → 删掉该表及其 ON
判对:在原库上用官方 result_eq(列置换不变 / 双空相等 / gold 有 ORDER BY 时行序须一致)。
"""
import difflib, json, os, re, sqlite3, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anatomy as A
import sqlglot
from sqlglot import exp

ORIG = lambda db: os.path.join(A.DD, 'database', db, db + '.sqlite')
_VALS = {}


def col_values(db, table, col):
    key = (db, table.lower(), col.lower())
    if key in _VALS: return _VALS[key]
    try:
        con = sqlite3.connect(f'file:{ORIG(db)}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        real_t = {r[0].lower(): r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        t = real_t.get(table.lower())
        vals = [] if t is None else [r[0] for r in con.execute(f'SELECT DISTINCT "{col}" FROM "{t}" LIMIT 5000') if isinstance(r[0], str)]
        con.close()
    except Exception: vals = []
    _VALS[key] = vals
    return vals


def _top(t):
    return t if isinstance(t, exp.Select) else t.find(exp.Select)


def t1_trim(t):
    s = _top(t)
    if s is None or len(s.expressions) < 2: return []
    out = []
    for i in range(len(s.expressions)):
        c = t.copy(); cs = _top(c)
        cs.set('expressions', [e for j, e in enumerate(cs.expressions) if j != i]); out.append(c)
    return out


def t2_star(t):
    s = _top(t)
    if s is None or s.args.get('group') or any(isinstance(x, exp.AggFunc) for e in s.expressions for x in e.find_all(exp.AggFunc)):
        return []
    if any(isinstance(e, exp.Star) for e in s.expressions): return []
    c = t.copy(); _top(c).set('expressions', [exp.Star()]); return [c]


def t3_count(t):
    out = []
    for i, node in enumerate(list(t.find_all(exp.Count))):
        c = t.copy(); n = list(c.find_all(exp.Count))[i]
        arg = n.this
        if isinstance(arg, exp.Distinct):
            n.set('this', arg.expressions[0].copy() if arg.expressions else exp.Star())
        elif arg is not None and not isinstance(arg, exp.Star):
            n.set('this', exp.Distinct(expressions=[arg.copy()]))
        else: continue
        out.append(c)
    return out


def t4_distinct(t):
    c = t.copy(); s = _top(c)
    if s is None: return []
    s.set('distinct', None if s.args.get('distinct') else exp.Distinct()); return [c]


def t5_value(t, db):
    alias = {}
    for tb in t.find_all(exp.Table):
        alias[(tb.alias or tb.name).lower()] = tb.name
    tabs = [tb.name for tb in t.find_all(exp.Table)]
    out = []
    for i, eq in enumerate(list(t.find_all(exp.EQ))):
        col, lit = eq.this, eq.expression
        if isinstance(lit, exp.Column) and isinstance(col, exp.Literal): col, lit = lit, col
        if not (isinstance(col, exp.Column) and isinstance(lit, exp.Literal) and lit.is_string): continue
        cands = [alias.get(col.table.lower(), col.table)] if col.table else tabs
        vals = []
        for tn in cands: vals += col_values(db, tn, col.name)
        if not vals or lit.this in vals: continue
        v = lit.this.lower().strip()
        sub = [x for x in vals if v and (v in x.lower() or x.lower() in v)]
        best = sub[0] if len(sub) == 1 else (difflib.get_close_matches(lit.this, vals, n=1, cutoff=0.6) or [None])[0]
        if best is None: continue
        c = t.copy(); e2 = list(c.find_all(exp.EQ))[i]
        tgt = e2.expression if isinstance(e2.expression, exp.Literal) else e2.this
        tgt.replace(exp.Literal.string(best)); out.append(c)
    return out


def t6_dropjoin(t):
    s = _top(t)
    if s is None: return []
    joins = s.args.get('joins') or []
    out = []
    for i, j in enumerate(joins):
        tb = j.this
        if not isinstance(tb, exp.Table): continue
        names = {(tb.alias or tb.name).lower(), tb.name.lower()}
        on = j.args.get('on')
        used = [c for c in s.find_all(exp.Column) if c.table and c.table.lower() in names
                and not (on is not None and any(c is x for x in on.find_all(exp.Column)))]
        if used: continue
        c = t.copy(); cs = _top(c); cj = list(cs.args.get('joins') or [])
        del cj[i]; cs.set('joins', cj); out.append(c)
    return out


FAMS = {'T1 列裁剪': lambda t, db: t1_trim(t), 'T2 整行投影': lambda t, db: t2_star(t),
        'T3 计数去重': lambda t, db: t3_count(t), 'T4 DISTINCT': lambda t, db: t4_distinct(t),
        'T5 取值落地': t5_value, 'T6 去冗余表': lambda t, db: t6_dropjoin(t)}


def variants(args):
    sqls, db = args
    out = defaultdict(set)
    for s in sqls:
        try: t = sqlglot.parse_one(s, read='sqlite')
        except Exception: continue
        if t is None: continue
        for f, fn in FAMS.items():
            try:
                for v in fn(t, db): out[f].add(v.sql(dialect='sqlite'))
            except Exception: pass
    return {f: sorted(v) for f, v in out.items()}


def run(a):
    s, db = a
    e = A.E.executor.run(s or '', db)
    return a, (None if e.status != 'ok' else [tuple(r) for r in e.rows])


def canon(rows, ordered=False):
    """执行结果的规范形:列按取值多重集排序(列置换不变);ordered=False 时再对行排序(行序不变)。
    用于判"新答案"是否与池内已有答案不同,以及代替官方 result_eq 判对(后者在多列同值集时置换枚举会爆炸)。
    已知极小漏判:两列取值多重集完全相同时列排列可能不唯一。"""
    if rows is None: return None
    if not rows: return ()
    cols = sorted(zip(*rows), key=lambda c: sorted(map(repr, c)))
    rs = list(map(repr, zip(*cols)))
    return tuple(rs if ordered else sorted(rs))


def main():
    for split in ('train', 'dev'):
        keys, META, SQL, TSL = A.load(split)
        jobs = [(tuple(dict.fromkeys(SQL[(n, k)] for n in A.NM)), META[k]['db']) for k in keys]
        with ProcessPoolExecutor(max_workers=20) as ex: VAR = list(ex.map(variants, jobs, chunksize=8))
        ex_jobs = {(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys}
        for (sqls, db), vv in zip(jobs, VAR):
            for f, lst in vv.items(): ex_jobs |= {(v, db) for v in lst}
        with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(run, sorted(ex_jobs), chunksize=64))
        gold = {k: EXE[(META[k]['gold'], META[k]['db'])] for k in keys}
        CAN = {a: canon(r) for a, r in EXE.items()}                 # 规范形只算一次
        gcan = {k: CAN[(META[k]['gold'], META[k]['db'])] for k in keys}

        def okf(s, k):
            # 与官方口径一致:列置换不变、双空相等;gold 有 ORDER BY 时再比有序规范形(行序须一致)
            c = CAN[(s, META[k]['db'])]
            if c is None or c != gcan[k]: return False
            if 'order by' in META[k]['gold'].lower():
                return canon(EXE[(s, META[k]['db'])], True) == canon(gold[k], True)
            return True
        pool_ok = {k: any(okf(SQL[(n, k)], k) for n in A.NM) for k in keys}
        pool_ans = {k: {CAN[(SQL[(n, k)], META[k]['db'])] for n in A.NM} for k in keys}
        N = len(keys); AW = [k for k in keys if not pool_ok[k]]
        print(f'\n=========== {split}:{N} 轮,原池 pass@8(原库官方口径) {100*sum(pool_ok.values())/N:.2f},全错 {len(AW)} ===========')
        print(f'  {"变换族":<12}{"救回全错轮":>10}{"oracle+pp":>10}{"每轮新答案数":>12}{"新答案精度":>11}{"开火轮占比":>11}')
        allfix = set()
        for f in FAMS:
            fixed = 0; new_n = 0; new_ok = 0; fired = 0
            for k, vv in zip(keys, VAR):
                lst = vv.get(f, [])
                news = {}
                for v in lst:
                    c = CAN[(v, META[k]['db'])]
                    if c is None or c in pool_ans[k]: continue
                    news[c] = v
                if news: fired += 1
                new_n += len(news); new_ok += sum(okf(v, k) for v in news.values())
                if not pool_ok[k] and any(okf(v, k) for v in news.values()): fixed += 1; allfix.add(k)
            print(f'  {f:<12}{fixed:>10}{100*fixed/N:>+10.2f}{new_n/N:>12.2f}{100*new_ok/max(new_n,1):>10.1f}%{100*fired/N:>10.1f}%')
        print(f'  六族合计救回 {len(allfix)} 轮(oracle {100*sum(pool_ok.values())/N:.2f} → {100*(sum(pool_ok.values())+len(allfix))/N:.2f})')


if __name__ == '__main__':
    main()
