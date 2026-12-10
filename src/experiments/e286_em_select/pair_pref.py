#!/usr/bin/env python3
"""e290 稳健子簇内按"写法差异类型"的 gold 偏好表(train 统计 / 按库留一)选写法类,不强时回落 e286 写法多数。
差异类型 = 两个 EM 等价类代表在 (连接数, 查询层数, 是否用 COUNT(*), 是否含 DISTINCT, 是否集合运算, 是否 ORDER+LIMIT, 是否 MAX/MIN) 上的差别(取第一个不同的特征及方向)。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy'),
                os.path.join(REPO, 'src/experiments/e280_subcluster'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e286_em_select')]
FN = ['连接数', '查询层数', 'COUNT(*)', 'DISTINCT', '集合运算', 'ORDER+LIMIT', 'MAX/MIN']


def feats(s):
    l = ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
    return (l.count(' join '), l.count('select'), 'count(*)' in l.replace(' ', ''), 'distinct' in l, bool(re.search(r'\b(intersect|except|union)\b', l)),
            bool(re.search(r'\border by\b', l)) and ' limit ' in l, bool(re.search(r'\b(max|min)\s*\(', l)))


def dtype(a, b):
    fa, fb = feats(a), feats(b)
    for n, x, y in zip(FN, fa, fb):
        if x != y: return (n, x > y if isinstance(x, int) and not isinstance(x, bool) else x)   # (特征, a 侧是否"更多 / 为真")
    return None


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s1, s2, db = a
    try: return a, bool(Evaluator().eval_exact_match(A.parsed(s1, db), A.parsed(s2, db)))
    except Exception: return a, False


def build(sp):
    import em_class as EC
    import j5 as SUB
    S, T = EC.load(sp)
    plan = []
    for qi, t in enumerate(T):
        info = {}; ch = S.select(t, info=info); mem = None
        if 'win' in info:
            cands = [dict(c) for c in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            mem = [cands[j] for j in info['groups'][info['win']]]
            if len({m['sql'] for m in mem}) < 2: mem = None
        plan.append((ch, mem))
    jobs = [(qi, T[qi]['db'], sorted({m['sql'] for m in mem}), [c['sql'] for c in T[qi]['cands'] if c['sql']]) for qi, (ch, mem) in enumerate(plan) if mem]
    with ProcessPoolExecutor(20) as ex: SIG = dict(ex.map(SUB.work, jobs, chunksize=2))
    rob = [(ch, [m for m in mem if SIG[qi].get(m['sql']) == SIG[qi].get(ch['sql'])] if mem else None) for qi, (ch, mem) in enumerate(plan)]
    pairs = sorted({(min(a['sql'], b['sql']), max(a['sql'], b['sql']), T[qi]['db']) for qi, (ch, mem) in enumerate(rob) if mem for a in mem for b in mem if a['sql'] != b['sql']})
    gj = sorted({(m['sql'], T[qi]['gold'], T[qi]['db']) for qi, (ch, mem) in enumerate(rob) if mem for m in mem} | {(ch['sql'] or '', T[qi]['gold'], T[qi]['db']) for qi, (ch, mem) in enumerate(rob)})
    with ProcessPoolExecutor(20) as ex: PE = dict(ex.map(emj, pairs, chunksize=16)); GE = dict(ex.map(emj, gj, chunksize=16))
    out = []
    for qi, (ch, mem) in enumerate(rob):
        t = T[qi]; cls = []
        if mem and len({m['sql'] for m in mem}) >= 2:
            for m in mem:
                for C in cls:
                    if C[0]['sql'] == m['sql'] or PE.get((min(C[0]['sql'], m['sql']), max(C[0]['sql'], m['sql']), t['db'])): C.append(m); break
                else: cls.append([m])
        out.append(dict(t=t, ch=ch, cls=cls, em=lambda s, t=t: GE.get((s or '', t['gold'], t['db']), False)))
    return S, out


ORDER = ['table_first']


def pick(S, r, table, thr, nmin):
    if ORDER[0] == 'majority_first':
        ch, cls, t = r['ch'], r['cls'], r['t']
        if len(cls) < 2: return ch
        cur = next((C for C in cls if any(x['sql'] == ch['sql'] for x in C)), None)
        if cur is None: return ch
        mx = max(cls, key=lambda C: (len(C), C is cur))
        if len(mx) > len(cur): return S.stage2(mx, t['db'])
        for C in cls:
            if C is cur or len(C) < len(cur): continue          # 只在不比现役所在类小的类里按偏好补一步(平票破平)
            d = dtype(C[0]['sql'], cur[0]['sql']); st = table.get(d) if d else None
            if st and sum(st) >= nmin and st[0] / sum(st) >= thr: return S.stage2(C, t['db'])
        return ch
    ch, cls, t = r['ch'], r['cls'], r['t']
    if len(cls) < 2: return ch
    cur = next((C for C in cls if any(x['sql'] == ch['sql'] for x in C)), None)
    if cur is None: return ch
    best = cur
    for C in cls:                                           # 与现役所在类两两比较
        if C is cur: continue
        d = dtype(C[0]['sql'], cur[0]['sql'])
        st = table.get(d) if d else None                    # st = [C 侧对次数, cur 侧对次数](train 统计,d 以 C 为 a 侧)
        if st and sum(st) >= nmin and st[0] / sum(st) >= thr: best = C; break
    if best is cur:
        mx = max(cls, key=lambda C: (len(C), C is cur))
        if len(mx) > len(cur): best = mx
    return S.stage2(best, t['db']) if best is not cur else ch


def table_of(rows, excl_db=None):
    tb = defaultdict(lambda: [0, 0])
    for r in rows:
        if excl_db and r['t']['db'] == excl_db: continue
        cls = r['cls']
        for i in range(len(cls)):
            for j in range(len(cls)):
                if i == j: continue
                a, b = cls[i][0]['sql'], cls[j][0]['sql']; ea, eb = r['em'](a), r['em'](b)
                if ea == eb: continue
                d = dtype(a, b)
                if d: tb[d][0 if ea else 1] += 1
    return tb


def evaluate(S, rows, tabfn, thr, nmin):
    c = Counter(); D = defaultdict(lambda: [[], []])
    for r in rows:
        t = r['t']; new = pick(S, r, tabfn(t['db']), thr, nmin); ch = r['ch']
        e0, e1 = r['em'](ch['sql']), r['em'](new['sql'])
        c['开火'] += new['sql'] != ch['sql']; c['EM 改对'] += e1 and not e0; c['EM 改错'] += e0 and not e1
        c['TS 改对'] += new['ok'] and not ch['ok']; c['TS 改错'] += ch['ok'] and not new['ok']
        D[t['did']][0].append(e0); D[t['did']][1].append(e1)
    return c, sum(all(v[0]) for v in D.values()), sum(all(v[1]) for v in D.values())


def main():
    S, TR = build('train'); _, DV = build('dev')
    full = table_of(TR)
    print('train 差异类型偏好(a 侧 = 该特征更多 / 为真 的一侧;[a 侧 EM 对, 另一侧 EM 对]):')
    for d, v in sorted(full.items(), key=lambda kv: -sum(kv[1])):
        if sum(v) >= 5: print(f'   {d}: {v}  a 侧对 {100*v[0]/sum(v):.0f}%')
    LO = {}
    def lodo(db):
        if db not in LO: LO[db] = table_of(TR, db)
        return LO[db]
    for thr, nmin in ((0.7, 10), (0.75, 15), (0.8, 10)):
        c, a, b = evaluate(S, TR, lodo, thr, nmin); c2, a2, b2 = evaluate(S, DV, lambda db: full, thr, nmin)
        print(f'阈 {thr}/≥{nmin}:train(留一){dict(c)} 整段 EM {a}→{b} | dev {dict(c2)} 整段 EM {a2}→{b2}', flush=True)
    ORDER[0] = 'majority_first'
    for thr, nmin in ((0.75, 15), (0.8, 10)):
        c, a, b = evaluate(S, TR, lodo, thr, nmin); c2, a2, b2 = evaluate(S, DV, lambda db: full, thr, nmin)
        print(f'多数优先 + 平票按偏好 {thr}/≥{nmin}:train(留一){dict(c)} 整段 EM {a}→{b} | dev {dict(c2)} 整段 EM {a2}→{b2}', flush=True)
    ORDER[0] = 'table_first'
    c, a, b = evaluate(S, TR, lambda db: {}, 1.1, 10**9); c2, a2, b2 = evaluate(S, DV, lambda db: {}, 1.1, 10**9)
    print(f'对照 e286(只写法多数):train {dict(c)} 整段 EM {a}→{b} | dev {dict(c2)} 整段 EM {a2}→{b2}')


if __name__ == '__main__':
    main()
