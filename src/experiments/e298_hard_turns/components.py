#!/usr/bin/env python3
"""e298 用户第 5 点:池内无正解的难轮错在哪。对每个无解轮取池中与 gold 成分差最少的候选(平手取提交),报差在哪些成分:
P 投影 / T 表与连接 / WC 条件列 / WV 条件取值 / G 分组 / O 排序与 LIMIT / S 结构(集合运算、嵌套层数)/ A 聚合。
追问另报 gold 本轮相对上一轮 gold 改了几类成分(多处改动 = ≥2),以及最近候选是否"漏改"(gold 改了、候选仍等于上一轮 gold 的该成分)。
WV 错时再查 gold 取值是否在库中、是否出现在提示示例行(每表前 3 行)里。train 自造测试库 / dev 官方口径。"""
import json, os, re, sqlite3, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e286_em_select')]
import sqlglot
from sqlglot import exp
_C = {}


def comp(sql):
    if sql in _C: return _C[sql]
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: _C[sql] = None; return None
    low = lambda x: x.lower() if isinstance(x, str) else x
    top = a if isinstance(a, exp.Select) else (a.find(exp.Select) or a)
    sel = []
    for e in (top.expressions if isinstance(top, exp.Select) else []):
        e2 = e.this if isinstance(e, exp.Alias) else e
        ag = e2.key if isinstance(e2, exp.AggFunc) else ''
        cs = sorted(c.name.lower() for c in e2.find_all(exp.Column)) or (['*'] if e2.find(exp.Star) or isinstance(e2, exp.Star) else [])
        sel.append((ag, tuple(cs)))
    wc, wv = set(), set()
    for w in list(a.find_all(exp.Where)) + list(a.find_all(exp.Having)):
        for c in w.find_all(exp.Column): wc.add(c.name.lower())
        for l in w.find_all(exp.Literal): wv.add(str(l.this).strip('%').lower())
    out = dict(P=tuple(sorted(sel)), T=frozenset(t.name.lower() for t in a.find_all(exp.Table)), WC=frozenset(wc), WV=frozenset(wv),
               G=frozenset(c.name.lower() for g in a.find_all(exp.Group) for c in g.find_all(exp.Column)),
               O=(tuple(sorted((c.name.lower(), bool(o.args.get('desc'))) for o in a.find_all(exp.Ordered) for c in o.find_all(exp.Column))), bool(a.find(exp.Limit))),
               S=(type(a).__name__, len(list(a.find_all(exp.Subquery)))),
               A=tuple(sorted(f.key for f in a.find_all(exp.AggFunc))))
    _C[sql] = out; return out


def diff(x, y): return [k for k in x if x[k] != y[k]]


def sample_has(db, val):
    p = f'{REPO}/data/sparc/database/{db}/{db}.sqlite'; con = sqlite3.connect(f'file:{p}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
    indb = insample = False
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        try: rows = con.execute(f'SELECT * FROM "{t}"').fetchall()
        except Exception: continue
        for i, r in enumerate(rows):
            if any(str(v).strip().lower() == val for v in r if v is not None):
                indb = True
                if i < 3: insample = True
    con.close(); return indb, insample


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        by = {(t['did'], t['tid']): t for t in T}
        cat = Counter(); miss = Counter(); wv = Counter(); n = 0; pos = Counter()
        for t in T:
            cands = [dict(x) for x in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            if any(x['ok'] for x in cands): continue
            g = comp(t['gold']); ch = S.select(t)
            if g is None: continue
            best = None
            for x in [ch] + cands:
                cx = comp(x['sql'])
                if cx is None: continue
                d = diff(cx, g)
                if best is None or len(d) < len(best[1]): best = (x, d, cx)
            if best is None: continue
            n += 1; d = best[1]
            prev = by.get((t['did'], t['tid'] - 1))
            if t['tid'] == 0: kind = '首轮'
            else:
                pg = comp(prev['gold']) if prev else None
                ch_k = diff(g, pg) if pg else []
                kind = '追问·多处改动' if len(ch_k) >= 2 else '追问·单处改动'
                for k in ch_k:
                    if k in d: miss['gold 改了且最近候选也错在该处'] += 1
                    if k in d and pg and best[2][k] == pg[k]: miss['其中最近候选仍是上一轮 gold 的写法(漏改)'] += 1
                miss['gold 改动成分总数'] += len(ch_k)
            pos[kind] += 1
            key = '+'.join(d) if d else '成分全同(写法 / 测试库差)'
            cat[(kind, key if len(d) <= 2 else '≥3 处')] += 1
            if 'WV' in d:
                for v in g['WV'] - best[2]['WV']:
                    if re.fullmatch(r'-?\d+(\.\d+)?', v): wv['数值'] += 1; continue
                    indb, ins = sample_has(t['db'], v)
                    wv['在库且在示例行' if ins else ('在库不在示例行' if indb else '不在库中')] += 1
        print(f'== {sp}:池内无正解 {n} 轮', dict(pos))
        for kind in ('首轮', '追问·单处改动', '追问·多处改动'):
            items = sorted(((k[1], v) for k, v in cat.items() if k[0] == kind), key=lambda kv: -kv[1])
            print(f'   {kind}:' + ';'.join(f'{k} {v}' for k, v in items[:9]))
        print('   追问漏改:', dict(miss))
        print('   最近候选取值错时 gold 取值:', dict(wv))


if __name__ == '__main__':
    main()
