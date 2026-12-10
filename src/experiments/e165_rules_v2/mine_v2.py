#!/usr/bin/env python3
"""e165 规则挖掘 v2:在部署式最终答案上挖"改对且不改错"的单向改写规则(train 镜像设计;dev 一次检验)。零 GPU。

对象:train 镜像 = 8 链简化数票的最终 SQL,再叠加 H1b(与部署一致);上下文 = 上一轮最终 SQL(预测历史,不用 gold)。
规则 = 改写算子 × 至多两个原子条件的合取(条件可取反)。原子条件:
  问句线索(计数词 / 最高级 / 方向词 / 降序词 / 升序词 / each·per / names / ids / 信息类词 / 承接词 / 否定词 / 并列 also·both)、
  轮次(首轮)、上一轮最终 SQL 的性质(有排序 / 降序 / SELECT 含聚合 / 有分组 / SELECT *)、当前 SQL 与上一轮用表相同。
入选:train 最终答案上 改错 = 0 且 改对 ≥ 3;并在 8 条链各自答案上复核 改错率 ≤ 10%、改对 ≥ 改错 × 3。
同一算子只保留改对最多的一条。输出 rules_v2.json。
"""
import itertools, json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e159_rule_mining', 'src/experiments/e158_calibration_hints']
import anatomy as A
from transform_probe import canon, run
from mine import (op_drop_orderagg, op_drop_groupkey, op_add_groupkey, op_star, op_drop_id, op_countstar,
                  op_count_distinct, op_drop_limit, P)
from h1_rule import rewrite as h1b
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues


def op_to_asc(t):
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('order') or not any(o.args.get('desc') for o in s.args['order'].expressions): return None
    for o in s.args['order'].expressions: o.set('desc', False)
    return t


def op_to_desc(t):
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('order') or all(o.args.get('desc') for o in s.args['order'].expressions): return None
    for o in s.args['order'].expressions: o.set('desc', True)
    return t


OPS = {'删排序专用聚合': op_drop_orderagg, '删分组键': op_drop_groupkey, '补分组键': op_add_groupkey, '改SELECT *': op_star,
       '删id列': op_drop_id, 'COUNT→COUNT(*)': op_countstar, 'COUNT→COUNT(DISTINCT)': op_count_distinct,
       '删LIMIT': op_drop_limit, '去降序': op_to_asc, '改降序': op_to_desc}
RX = lambda p: re.compile(p, re.I)
QC = {
    '计数词': RX(r'\b(number|numbers|how many|count|counts|total|amount|sum|average|avg|mean)\b'),
    '最高级': RX(r'\b(most|least|highest|lowest|largest|smallest|oldest|youngest|greatest|fewest|top|maximum|minimum|max|min|best|worst|earliest|latest|richest)\b'),
    '方向词': RX(r'\b(desc|descending|decreasing|reverse|asc|ascending|increasing|highest|lowest|largest|smallest|most|least|greatest|fewest|biggest|richest|latest|newest|recent|earliest|oldest|youngest|old|young|alphabetical|alphabetically|first|top|high|low)\b'),
    '降序词': RX(r'\b(desc|descending|decreasing|reverse|highest|largest|most|greatest|biggest|richest|latest|newest|recent|top|old to young|high to low)\b'),
    '升序词': RX(r'\b(asc|ascending|increasing|lowest|smallest|least|fewest|earliest|young to old|low to high|alphabetical|alphabetically)\b'),
    'each/per': RX(r'\b(each|per|every)\b'), 'names': RX(r'\bnames?\b'), 'ids': RX(r'\bids?\b'),
    '信息类词': RX(r'\b(information|info|details?|about|records?|everything)\b'),
    '承接词': RX(r'\b(those|them|these|they|their|it|its|of those|of these|also|instead|same|that one|this one)\b'),
    '否定词': RX(r"\b(not|never|without|except|no|n't|other than)\b"),
    '并列also/both': RX(r'\b(also|both|as well)\b'),
}


def sql_props(sql):
    t = P(sql)
    s = t if isinstance(t, exp.Select) else None
    if s is None: return dict(order=False, desc=False, agg=False, group=False, star=False, tabs=frozenset())
    return dict(order=bool(s.args.get('order')), desc=bool(s.args.get('order') and any(o.args.get('desc') for o in s.args['order'].expressions)),
                agg=any(e.find(exp.AggFunc) for e in s.expressions), group=bool(s.args.get('group')),
                star=any(isinstance(e, exp.Star) for e in s.expressions), tabs=frozenset(x.name.lower() for x in t.find_all(exp.Table)))


def atoms(q, turn, cur, prev):
    a = {f'问句:{k}': bool(r.search(q)) for k, r in QC.items()}
    a['首轮'] = turn == 0
    pp = sql_props(prev) if prev else None; cp = sql_props(cur)
    for k in ('order', 'desc', 'agg', 'group', 'star'):
        a[f'上轮:{k}'] = bool(pp and pp[k])
    a['与上轮同表'] = bool(pp and pp['tabs'] and pp['tabs'] == cp['tabs'])
    return a


def rw(args):
    sql, = args
    t0 = P(sql); out = {}
    if t0 is None: return args, out
    for name, f in OPS.items():
        try:
            r = f(t0.copy())
            if r is not None: out[name] = r.sql(dialect='sqlite')
        except Exception: pass
    return args, out


def main():
    keys, META, SQL, _ = A.load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    D = load_dialogues('sparc', 'train')
    Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    # 最终答案 = 简化数票 + H1b
    FIN = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: FIN[k] = SQL[(A.NM[0], k)]; continue
        best = max(g, key=lambda c: (len(g[c]), -min(A.NM.index(n) for n in g[c])))
        r = max(g[best], key=lambda n: (float(A.E.SIGN @ A.E.form(SQL[(n, k)])), -A.NM.index(n)))
        FIN[k] = h1b(SQL[(r, k)], Q[k], True) or SQL[(r, k)]
    samples = [('最终', k, FIN[k]) for k in keys] + [(n, k, SQL[(n, k)]) for n in A.NM for k in keys]
    with ProcessPoolExecutor(max_workers=20) as ex:
        RW = dict(ex.map(rw, sorted({(s,) for _, _, s in samples}), chunksize=64))
    ej = {(v, META[k]['db']) for src, k, s in samples for v in RW.get((s,), {}).values()} | {(s, META[k]['db']) for src, k, s in samples}
    ej -= set(RAW)
    with ProcessPoolExecutor(max_workers=20) as ex: RAW.update(dict(ex.map(run, sorted(ej), chunksize=64)))
    for a in ej: CAN[a] = canon(RAW[a])

    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    prevfin = {k: FIN.get((k[0], k[1] - 1)) for k in keys}
    # 逐样本:原子条件 + 各算子的 修好/改坏
    rows = defaultdict(list)       # (op, src_kind) -> list of (atom dict, delta)
    for src, k, s in samples:
        prev = prevfin[k] if src == '最终' else (SQL.get((src, (k[0], k[1] - 1))) if k[1] > 0 else None)
        at = atoms(Q[k], k[1], s, prev); b = ok(s, k)
        for op, s2 in RW.get((s,), {}).items():
            a2 = ok(s2, k)
            if a2 == b: continue
            rows[(op, 'fin' if src == '最终' else 'chain')].append((at, 1 if a2 else -1))
        for op in RW.get((s,), {}):
            rows[(op, 'fin_fire' if src == '最终' else 'chain_fire')].append(at)
    names = sorted(atoms('', 1, 'SELECT 1', 'SELECT 1'))
    lits = [(n, True) for n in names] + [(n, False) for n in names]
    conds = [()] + [(l,) for l in lits] + [c for c in itertools.combinations(lits, 2) if c[0][0] != c[1][0]]
    res = []
    global DIAGROWS; DIAGROWS = []
    global seen_list; seen_list = []
    for op in OPS:
        F = rows.get((op, 'fin'), []); C = rows.get((op, 'chain'), [])
        for cond in conds:
            m = lambda at: all(at[n] == v for n, v in cond)
            g = sum(1 for at, d in F if m(at) and d > 0); h = sum(1 for at, d in F if m(at) and d < 0)
            if os.environ.get('DIAG'):
                cg = sum(1 for at, d in C if m(at) and d > 0); ch = sum(1 for at, d in C if m(at) and d < 0)
                if g >= 3: DIAGROWS.append((g - 2 * h, op, cond, g, h, cg, ch))
                continue
            if g < 3 or h > 0: continue
            cg = sum(1 for at, d in C if m(at) and d > 0); ch = sum(1 for at, d in C if m(at) and d < 0)
            if cg + ch == 0 or ch / (cg + ch) > 0.10 or cg < 3 * max(ch, 1): continue
            res.append(dict(op=op, cond=[[n, v] for n, v in cond], gain=g, hurt=h, chain_gain=cg, chain_hurt=ch))
    if os.environ.get('DIAG'):
        seen = set()
        print('诊断:最终答案上 改对−2×改错 最高的规则(每算子前 3)')
        for sc, op, cond, g, h, cg, ch in sorted(DIAGROWS, key=lambda x: -x[0]):
            if sum(1 for o in seen if o == op) >= 3: continue
            seen.add(op) if False else None
            c = ' 且 '.join(f'{"" if v else "非"}{n}' for n, v in cond) or '无条件'
            print(f'  {op:<22}[{c}] 最终 {g}/{h}  8链 {cg}/{ch}')
            seen_list.append(op)
            if len(seen_list) > 30: break
        return
    best = {}
    for r in sorted(res, key=lambda r: (-r['gain'], -r['chain_gain'], len(r['cond']))):
        if r['op'] not in best: best[r['op']] = r
    print(f'train 镜像最终答案(数票 + H1b)QM {100*np.mean([ok(FIN[k], k) for k in keys]):.2f}')
    print(f'满足门槛的规则 {len(res)} 条;每个算子取改对最多的:')
    for r in best.values():
        c = ' 且 '.join(f'{"" if v else "非"}{n}' for n, v in r['cond']) or '无条件'
        print(f'  {r["op"]:<22} 条件[{c}]  最终答案 改对 {r["gain"]} / 改错 {r["hurt"]};8 链复核 改对 {r["chain_gain"]} / 改错 {r["chain_hurt"]}')
    json.dump(list(best.values()), open('src/experiments/e165_rules_v2/rules_v2.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
