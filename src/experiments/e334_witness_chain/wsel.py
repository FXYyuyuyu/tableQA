#!/usr/bin/env python3
"""e334 步骤 8(零 GPU,用户 11-01:见证作选择依据;先测判准 / 开火率 / 盈亏线再谈部署)。
证据 = 见证链本轮 POSITIVE / NEGATIVE 行级查询的执行结果(全部行)。候选结果对证据的确定性判定(空结果 = 无证据，绝不按非空判胜):
  非聚合列:单元值全部出现在正见证记录 ⇒ S(支撑);< 一半出现，或含只在反见证出现的值 ⇒ C(反驳);其余 U。
  1×1 聚合:值 ∈ {正见证行数、各列去重数、数值列 sum/avg/min/max} ⇒ S,否则 C。集合运算 / 解析失败 / 空 / 报错 ⇒ U。
报：争议轮(胜簇票数 ≤ 阈值)上各簇 S/C/U × TS 对错;改选规则(胜簇 C 且另有 ≥2 票的 S 簇 ⇒ 改选票最多的 S 簇)开火 / 改对 / 改错、QM / IM。
用法:wsel.py <见证运行名> [...]"""
import os, sys, json, re
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attrib import S, BASE, labeled
from repr_rule import metr
import sqlglot
from sqlglot import exp

runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0)
W = [S.select(t, prune=False, use_route=False) for t in A]; q0, i0, D0 = metr(A, [w['ok'] for w in W])


def norm(v):
    try: return repr(round(float(v), 4))
    except Exception: return str(v).strip().lower()


def rows(sql, db):
    e = S.exq(sql, db) if sql else None
    if not e or not e['sig'] or not e['sig'][0] and e['n'] == 0: return None
    return list(e['sig'][0])


def aggcols(sql):
    try: r = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if not isinstance(r, exp.Select): return None
    return [bool(list(x.find_all(exp.AggFunc))) for x in r.expressions]


def evidence(P, N, db):
    rp = rows(P, db) if P else None
    if not rp: return None
    VP = {norm(v) for r in rp for v in r}; num = {len(rp)}
    for j in range(len(rp[0])):
        col = [r[j] for r in rp]; num.add(len(set(col)))
        f = [x for x in col if isinstance(x, (int, float))]
        if f: num |= {sum(f), sum(f) / len(f), min(f), max(f)}
    rn = rows(N, db) if N else None
    VN = {norm(v) for r in rn for v in r} - VP if rn else set()
    return VP, VN, {norm(x) for x in num}


def judge(sql, db, ev):
    if ev is None or not sql: return 'U'
    VP, VN, NUM = ev; rc = rows(sql, db); ag = aggcols(sql)
    if not rc or ag is None or len(ag) != len(rc[0]): return 'U'
    if all(ag) and len(rc) == 1 and len(rc[0]) == 1: return 'S' if norm(rc[0][0]) in NUM else 'C'
    cells = {norm(r[j]) for r in rc for j in range(len(ag)) if not ag[j]}
    if not cells: return 'U'
    inn = sum(c in VP for c in cells) / len(cells)
    if inn == 1: return 'S'
    return 'C' if inn < .5 or cells & VN else 'U'


def clusters(t):
    g = defaultdict(list)
    for c in t['cands']:
        s = (S.exq(c['sql'], t['db']) or {}).get('sig') if c['sql'] else None
        if s is not None: g[s].append(c)
    return g


for rn in sys.argv[1:]:
    tr = {(str(x['dialog_id']), x['turn_id']): x['response'] or '' for x in map(json.loads, open(f'src/runs/{rn}/traces.jsonl'))}
    g = lambda lab, r: (re.search(rf'(?m)^{lab}:\s*(.+)$', r) or [None, ''])[1].strip()
    for th in (4, 5):
        C = Counter(); new = [w['ok'] for w in W]; fire = fx = br = 0
        for i, t in enumerate(A):
            G = clusters(t)
            if not G: continue
            wsig = (S.exq(W[i]['sql'], t['db']) or {}).get('sig') if W[i]['sql'] else None
            wv = len(G.get(wsig, []))
            if wv == 0 or wv > th or len(G) < 2: continue
            r = tr.get((t['did'], t['tid']), ''); ev = evidence(g('POSITIVE', r), g('NEGATIVE', r), t['db'])
            J = {s: judge(cs[0]['sql'], t['db'], ev) for s, cs in G.items()}
            for s, cs in G.items(): C[(J[s], 'win' if s == wsig else 'alt', cs[0]['ok'])] += 1
            if J.get(wsig) == 'C':
                alt = [s for s in G if s != wsig and J[s] == 'S' and len(G[s]) >= 2]
                if alt:
                    s = max(alt, key=lambda s: len(G[s])); ok = G[s][0]['ok']; fire += 1
                    fx += ok and not W[i]['ok']; br += W[i]['ok'] and not ok; new[i] = ok
        q, im, D = metr(A, new)
        dw = sum(all(D[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D[d]) for d in D0)
        acc = lambda st, wa: f'{C[(st, wa, True)]}/{C[(st, wa, True)] + C[(st, wa, False)]}'
        print(f'{rn} 争议轮(胜簇 ≤{th} 票)簇判定 对/总:胜簇 S {acc("S","win")} C {acc("C","win")} U {acc("U","win")} | '
              f'他簇 S {acc("S","alt")} C {acc("C","alt")} U {acc("U","alt")}')
        print(f'   改选规则：开火 {fire} 改对 {fx} 改错 {br} | QM/IM {q0:.2f}/{i0:.2f} → {q:.2f}/{im:.2f}(段 {dw}/{dl})', flush=True)
