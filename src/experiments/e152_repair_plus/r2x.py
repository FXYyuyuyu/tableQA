#!/usr/bin/env python3
"""e152 R2x:R2 取值修复的两个漏洞补丁(在现有 R1/R2 之后施加,gold-free)。

漏洞 1:R2 的取值域是小写化的,`'lewis'` 与库中 `'Lewis'` 小写后相同 → 被当成"已在域内"跳过;
        但 SQLite 字符串 = 区分大小写,查询返回 0 行。补丁:字面量不在该列**原样**取值中、
        但小写后唯一匹配一个原样取值 → 换成原样取值。
漏洞 2:R2 只处理 = / !=,不处理 IN (…) 列表里的字符串。补丁:IN 列表中的每个字符串按 R2 同样规则修
        (大小写原样化;否则包含/相似度唯一匹配,阈值与 R2 相同)。

测量:train 镜像(repaired.json,已 R1+R2)与 dev(chan_eval,已 R1+R2)上 8 条候选的全部 SQL:
触发 / 改写 / 修好 / 改坏,单链与池 pass@8 的变化。判对:train 原库官方口径(规范形),dev 官方 test-suite。
"""
import json, os, re, sqlite3, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e022_constraint_audit', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths
bootstrap_paths()
_sv = sys.argv; sys.argv = ['repair.py']
from repair import fuzzy_candidates  # noqa
sys.argv = _sv
import sqlglot
from sqlglot import exp

ORIG = lambda db: os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
NUM_RE = re.compile(r'^-?\d+(\.\d+)?$')
_DOM = {}


def domains(db):
    """{列名小写: {原样取值(去首尾空白)}},跨表合并(与 R2 同粒度)。"""
    if db in _DOM: return _DOM[db]
    d = defaultdict(set)
    try:
        con = sqlite3.connect(f'file:{ORIG(db)}?mode=ro', uri=True); con.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        for (tab,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for c in [r[1] for r in con.execute(f'PRAGMA table_info("{tab}")').fetchall()]:
                for (v,) in con.execute(f'SELECT DISTINCT "{c}" FROM "{tab}" LIMIT 3000').fetchall():
                    if isinstance(v, str): d[c.lower()].add(v.strip())
        con.close()
    except Exception: pass
    _DOM[db] = d
    return d


def fix_literal(lit, vals):
    """返回修复后的取值或 None。vals = 该列原样取值集合。"""
    s = lit.strip()
    if not vals or s in vals or NUM_RE.match(s): return None
    low = {}
    for v in vals: low.setdefault(v.lower(), []).append(v)
    if s.lower() in low:                                    # 漏洞 1:仅大小写不同
        c = low[s.lower()]
        return c[0] if len(c) == 1 else None
    hit = fuzzy_candidates(s.lower(), set(low))             # 与 R2 相同的包含 / 相似度唯一匹配
    return low[hit][0] if hit and len(low[hit]) == 1 else None


def r2x(sql, db):
    """返回 (新 SQL 或 None, 改写处数, 类型列表)。"""
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None, 0, []
    if t is None: return None, 0, []
    dom = domains(db); kinds = []
    for node in list(t.find_all(exp.EQ)) + list(t.find_all(exp.NEQ)):
        l, r = node.left, node.right
        col, lit = (l, r) if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string else \
                   ((r, l) if isinstance(r, exp.Column) and isinstance(l, exp.Literal) and l.is_string else (None, None))
        if col is None: continue
        v = fix_literal(lit.this, dom.get((col.name or '').lower()))
        if v is not None and v.lower() == lit.this.strip().lower():
            lit.set('this', v); kinds.append('大小写')
    for node in t.find_all(exp.In):
        col = node.this
        if not isinstance(col, exp.Column) or node.args.get('query'): continue
        vals = dom.get((col.name or '').lower())
        for lit in node.expressions:
            if isinstance(lit, exp.Literal) and lit.is_string:
                v = fix_literal(lit.this, vals)
                if v is not None:
                    kinds.append('IN·大小写' if v.lower() == lit.this.strip().lower() else 'IN·近似'); lit.set('this', v)
    if not kinds: return None, 0, []
    try: return t.sql(dialect='sqlite'), len(kinds), kinds
    except Exception: return None, 0, []


def job(a):
    key, sql, db = a
    new, n, kinds = r2x(sql, db) if sql else (None, 0, [])
    return key, new, kinds


def main():
    import anatomy as A
    from transform_probe import canon, run
    from t2sql.genutil import ex_correct
    out = {}
    for split in ('train', 'dev'):
        keys, META, SQL, TSL = A.load(split)
        jobs = [((n, k), SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys]
        with ProcessPoolExecutor(max_workers=16) as ex: RES = {k: (s, kd) for k, s, kd in ex.map(job, jobs, chunksize=32)}
        chg = {nk: s for nk, (s, kd) in RES.items() if s}
        kinds = defaultdict(int)
        for nk, (s, kd) in RES.items():
            for x in kd: kinds[x] += 1
        if split == 'train':
            ej = sorted({(s, META[k]['db']) for (n, k), s in chg.items()} | {(SQL[nk], META[nk[1]]['db']) for nk in chg}
                        | {(META[k]['gold'], META[k]['db']) for k in keys})
            with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, ej, chunksize=32))
            def ok(s, k):
                g = (META[k]['gold'], META[k]['db']); c = canon(RAW.get((s, META[k]['db'])))
                if c is None or c != canon(RAW[g]): return False
                return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
            before = {nk: ok(SQL[nk], nk[1]) for nk in chg}
            after = {nk: ok(s, nk[1]) for nk, s in chg.items()}
        else:
            before = {nk: TSL[nk] for nk in chg}
            with ProcessPoolExecutor(max_workers=16) as ex:
                res = list(ex.map(_ts, [(s, META[nk[1]]['gold'], META[nk[1]]['db']) for nk, s in chg.items()], chunksize=4))
            after = dict(zip(chg, res))
        fixed = [nk for nk in chg if after[nk] and not before[nk]]; broke = [nk for nk in chg if before[nk] and not after[nk]]
        print(f'\n===== {split}:{len(keys)} 轮 × 8 候选 = {len(jobs)} 条 SQL =====')
        print(f'  改写 {len(chg)} 条(按处:' + ' / '.join(f'{k} {v}' for k, v in kinds.items()) + f');修好 {len(fixed)},改坏 {len(broke)}')
        for n in A.NM:
            f = sum(1 for nk in fixed if nk[0] == n); b = sum(1 for nk in broke if nk[0] == n)
            if f or b: print(f'    {n:<10} 修好 {f} 改坏 {b}(单链 {100*(f-b)/len(keys):+.2f}pp)')
        if split == 'dev':
            base = {k: any(TSL[(n, k)] for n in A.NM) for k in keys}
        else:
            base = None
        for nk in broke[:3] + fixed[:3]:
            print(f'    {"修好" if nk in fixed else "改坏"} {nk[1]} | {SQL[nk][:110]}\n         → {chg[nk][:110]}\n         gold {META[nk[1]]["gold"][:110]}')
        out[split] = {f'{n}|{k[0]}|{k[1]}': s for (n, k), s in chg.items()}
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r2x_rewrites.json'), 'w'), ensure_ascii=False)


def _ts(a):
    from t2sql.genutil import ex_correct
    s, g, db = a
    try: return bool(ex_correct(s, g, db))
    except Exception: return False


if __name__ == '__main__':
    main()
