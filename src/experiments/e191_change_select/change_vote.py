#!/usr/bin/env python3
"""e191-1 增量共识投票(用户机制 1,零 GPU,J5)。
每条链的"变化签名" = 本链上一轮 SQL → 本轮 SQL 的结构差异(AST;去表限定 / 别名,标识符小写):
  投影 / 表 / WHERE 合取项 / GROUP / HAVING 合取项 各自的增删,ORDER / LIMIT / DISTINCT 是否改及改成什么,是否新增子查询。
所有链对签名投票(不管历史是否相同)。按对话逐轮顺序模拟(上一轮选中答案 = 本方法自己上一轮的选择):
  A  在"已选历史"上的候选(本链上一轮执行结果 = 已选上一轮结果)里,取变化签名 = 获胜签名者;找不到 → 退回执行共识;
  A' 同 A,但获胜签名只在"变化签名票数 > 执行胜出组成员的变化签名票数"时才改选;
  B  执行组分数 = 组票数 + λ × 组内(已选历史上)成员的最大变化签名票数。
首轮不变(无上一轮)。报:QM / IM(简化数票口径)、改选赢 / 输、诊断(签名分散度、少数派正解的签名名次、不同历史同签名)。
用法:python change_vote.py train|dev"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
from upper import load
import sqlglot
from sqlglot import exp

_C = {}


def _norm(e):
    e = e.copy()
    e = e.transform(lambda n: exp.column(n.name.lower()) if isinstance(n, exp.Column) and not isinstance(n.this, exp.Star) else n)
    e = e.transform(lambda n: n.this if isinstance(n, exp.Alias) else n)
    return e.sql(dialect='sqlite').lower() if not isinstance(e, exp.Literal) else e.sql(dialect='sqlite')


def _conj(e):
    if e is None: return frozenset()
    out = []
    def walk(x):
        if isinstance(x, exp.And): walk(x.left); walk(x.right)
        elif isinstance(x, exp.Paren) and isinstance(x.this, exp.And): walk(x.this)
        else: out.append(_norm(x))
    walk(e.this if isinstance(e, (exp.Where, exp.Having)) else e)
    return frozenset(out)


def comps(sql):
    if sql in _C: return _C[sql]
    try: t = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: t = None
    if t is None or not isinstance(t, (exp.Select, exp.Union, exp.Intersect, exp.Except)): _C[sql] = None; return None
    if not isinstance(t, exp.Select):
        v = dict(setop=type(t).__name__.lower() + ':' + _norm(t))
        _C[sql] = v; return v
    try:
        lim = t.args.get('limit')
        v = dict(
            sel=frozenset(_norm(e) for e in t.expressions),
            tab=frozenset(x.name.lower() for x in t.find_all(exp.Table)),
            where=_conj(t.args.get('where')),
            group=frozenset(_norm(e) for e in (t.args['group'].expressions if t.args.get('group') else [])),
            having=_conj(t.args.get('having')),
            order=tuple((_norm(o.this), bool(o.args.get('desc'))) for o in (t.args['order'].expressions if t.args.get('order') else [])),
            limit=lim.expression.sql() if lim is not None and lim.expression is not None else None,
            distinct=bool(t.args.get('distinct')),
            nsub=sum(1 for _ in t.find_all(exp.Subquery)) + sum(1 for x in t.find_all(exp.In) if x.args.get('query')))
    except Exception:
        v = None
    _C[sql] = v
    return v


COARSE = os.environ.get('COARSE', '') == '1'


def _fp(x):
    """粗粒度指纹:表达式中引用的列名 + 运算 / 聚合类型 + 字面值(不看表、别名、连接写法)。"""
    try: e = sqlglot.parse_one(x, read='sqlite')
    except Exception: return x
    cols = sorted({c.name.lower() for c in e.find_all(exp.Column)})
    ops = sorted({type(n).__name__ for n in e.walk() if isinstance(n, (exp.Binary, exp.AggFunc, exp.In, exp.Like, exp.Between, exp.Not, exp.Is))
                  and not isinstance(n, (exp.And, exp.Or))})
    lits = sorted({l.sql() for l in e.find_all(exp.Literal)})
    return '|'.join(cols) + '#' + ','.join(ops) + '#' + ','.join(lits)


def change_sig(prev, cur):
    a, b = comps(prev), comps(cur)
    if COARSE and a is not None and b is not None and 'setop' not in a and 'setop' not in b:
        a = dict(a, **{k: frozenset(_fp(x) for x in a[k]) for k in ('sel', 'where', 'group', 'having')}, tab=frozenset(),
                 order=tuple((_fp(o), d) for o, d in a['order']))
        b = dict(b, **{k: frozenset(_fp(x) for x in b[k]) for k in ('sel', 'where', 'group', 'having')}, tab=frozenset(),
                 order=tuple((_fp(o), d) for o, d in b['order']))
    if b is None: return None
    if a is None or 'setop' in a or 'setop' in b:
        return ('abs', tuple(sorted((k, str(v)) for k, v in b.items())))
    d = []
    for k in ('sel', 'tab', 'where', 'group', 'having'):
        d.append((k + '+', tuple(sorted(b[k] - a[k])))); d.append((k + '-', tuple(sorted(a[k] - b[k]))))
    d.append(('order', '=' if a['order'] == b['order'] else b['order']))
    d.append(('limit', '=' if a['limit'] == b['limit'] else b['limit']))
    d.append(('distinct', '=' if a['distinct'] == b['distinct'] else b['distinct']))
    d.append(('nest', b['nsub'] > a['nsub']))
    return tuple(d)


def main():
    split = sys.argv[1]
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    n_all = len(keys)
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    for d in D: D[d].sort(key=lambda k: k[1])
    rep = lambda mem, k: max(mem, key=lambda n: (FORM[(n, k)], -pool.index(n)))
    CS = {(n, k): (change_sig(SQ[(n, (k[0], k[1] - 1))], SQ[(n, k)]) if k[1] > 0 else None) for n in pool for k in keys}

    def groups(k):
        g = defaultdict(list)
        for n in pool:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        return g

    def exec_pick(k):
        g = groups(k)
        if not g: return pool[0]
        w = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s])))
        return rep(g[w], k)

    def run(method, lam=0.0):
        sel = {}; ch = Counter()
        for d, ks in D.items():
            prev_sig = None
            for k in ks:
                base = exec_pick(k)
                if k[1] == 0 or prev_sig is None:
                    pick = base
                else:
                    H = [n for n in pool if SIG[(n, (k[0], k[1] - 1))] == prev_sig]
                    cv = Counter(CS[(n, k)] for n in pool if CS[(n, k)] is not None)
                    pick = base
                    if method in ('A', "A'") and cv:
                        W, wn = max(cv.items(), key=lambda x: (x[1], -min(pool.index(n) for n in pool if CS[(n, k)] == x[0])))
                        cand = [n for n in H if CS[(n, k)] == W and SIG[(n, k)] is not None]
                        if cand:
                            g = groups(k)
                            best = max({SIG[(n, k)] for n in cand}, key=lambda s: len(g[s]))
                            p = rep([n for n in g[best]], k)
                            if method == 'A' or wn > max((cv.get(CS[(n, k)], 0) for n in groups(k)[SIG[(base, k)]] if SIG[(base, k)] is not None), default=0):
                                pick = p
                    elif method == 'B':
                        g = groups(k)
                        if g:
                            sc = {s: len(m) + lam * max([cv.get(CS[(n, k)], 0) for n in m if n in H] or [0]) for s, m in g.items()}
                            w = max(g, key=lambda s: (sc[s], len(g[s]), -min(pool.index(n) for n in g[s])))
                            pick = rep(g[w], k)
                    if SIG[(pick, k)] != SIG[(base, k)]:
                        ch['改选'] += 1; ch['对'] += OK[(pick, k)] and not OK[(base, k)]; ch['错'] += OK[(base, k)] and not OK[(pick, k)]
                sel[k] = pick; prev_sig = SIG[(pick, k)]
        qm = 100 * np.mean([OK[(sel[k], k)] for k in keys])
        im = 100 * np.mean([all(OK[(sel[k], k)] for k in ks) for ks in D.values()])
        return qm, im, ch

    q0, i0, _ = run('none')
    print(f'## {split}:执行共识(顺序模拟)QM {q0:.2f} / IM {i0:.2f}')
    GRID = (('B', [float(os.environ['LAM'])]),) if os.environ.get('LAM') else (('A', [0]), ("A'", [0]), ('B', [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]))
    for m, lams in GRID:
        for lam in lams:
            q, i, ch = run(m, lam)
            print(f'   {m:<3}{"λ=" + str(lam) if m == "B" else "":<7} QM {q:.2f}({q - q0:+.2f}) IM {i:.2f}({i - i0:+.2f});改选 {ch["改选"]} 对 {ch["对"]} / 错 {ch["错"]}')
    # 诊断(以执行共识选择为已选历史)
    c = Counter()
    sel = {}
    for d, ks in D.items():
        for k in ks: sel[k] = exec_pick(k)
    for k in keys:
        if k[1] == 0: continue
        sigs = [CS[(n, k)] for n in pool if CS[(n, k)] is not None]
        c['追问'] += 1; c['签名数'] += len(set(sigs)); c['执行簇数'] += len(groups(k))
        c['不可解析'] += sum(CS[(n, k)] is None for n in pool)
        cv = Counter(sigs)
        # 不同历史同签名
        hist = defaultdict(set)
        for n in pool:
            if CS[(n, k)] is not None: hist[CS[(n, k)]].add(SIG[(n, (k[0], k[1] - 1))])
        c['签名跨不同历史'] += sum(len(h) > 1 for h in hist.values()); c['签名总数'] += len(hist)
        # 少数派正解
        b = sel[k]
        if not OK[(b, k)] and any(OK[(n, k)] for n in pool):
            c['数票错池有解'] += 1
            right = [n for n in pool if OK[(n, k)] and CS[(n, k)] is not None]
            if right:
                top = max(cv.values())
                c['正解签名=最多票'] += any(cv[CS[(n, k)]] == top for n in right)
                c['正解签名票>胜出组签名票'] += max(cv[CS[(n, k)]] for n in right) > max([cv.get(CS[(n, k)], 0) for n in groups(k).get(SIG[(b, k)], []) if CS[(n, k)] is not None] or [0])
        if OK[(b, k)]:
            c['数票对'] += 1
            wr = [n for n in pool if not OK[(n, k)] and CS[(n, k)] is not None]
            if wr:
                top = max(cv.values())
                c['数票对但错签名=最多票'] += any(cv[CS[(n, k)]] == top for n in wr) and not any(cv[CS[(n, k)]] == top for n in pool if OK[(n, k)] and CS[(n, k)] is not None)
    n = c['追问']
    print(f'   诊断(追问 {n} 轮):平均执行簇 {c["执行簇数"]/n:.2f} / 平均变化签名 {c["签名数"]/n:.2f};不可解析链·轮 {c["不可解析"]};'
          f'签名跨不同历史 {c["签名跨不同历史"]}/{c["签名总数"]}')
    print(f'   数票错且池有解 {c["数票错池有解"]} 轮:正解的变化签名是最多票 {c["正解签名=最多票"]},正解签名票 > 胜出组签名票 {c["正解签名票>胜出组签名票"]};'
          f'数票对 {c["数票对"]} 轮中 错签名独占最多票 {c["数票对但错签名=最多票"]}')


if __name__ == '__main__':
    main()
