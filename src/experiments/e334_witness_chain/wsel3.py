#!/usr/bin/env python3
"""e334 步骤 10(零 GPU,CoSQL train;用户 11-01:增强见证信号 / 替代现有规则 / 剪枝 / 簇内代表)。
(a) 信号拆分：争议轮胜簇的 见证结果判定(S/C/U) × 见证链自身 SQL 是否与胜簇同结果 → TS 对率(证据是否多于"见证投一票")。
(b) 剪枝：先剪掉被反驳(C)的簇(全被反驳则不剪)再按票选，只在胜簇 ≤ th 票时生效。
(c) 簇内代表：胜簇成员 TS 对错不一的轮，结构相似度(表集合 + WHERE 谓词集合 与见证 POSITIVE / 见证最终 SQL 的 Jaccard)
    R0 现役(U → IX → 写法先验);R1 见证相似度最先;R2 只用见证(去 U / IX);R3 现役后接见证、再写法先验。"""
import os, sys, json, re
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wsel import A, W, q0, i0, D0, metr, clusters, evidence, judge, S
import sqlglot
from sqlglot import exp
import ground_core as GC


def feat(sql):
    try: r = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    tb = frozenset(t.name.lower() for t in r.find_all(exp.Table))
    ps = set()
    for w in r.find_all(exp.Where):
        for p in (w.this.flatten() if isinstance(w.this, exp.And) else [w.this]):
            ps.add(re.sub(r'\s+', ' ', re.sub(r'\b\w+\.', '', p.sql(dialect='sqlite').lower().replace('"', "'"))))
    return tb, frozenset(ps)


def sim(a, b):
    if a is None or b is None: return 0.0
    j = lambda x, y: 1.0 if not x and not y else len(x & y) / len(x | y)
    return j(a[0], b[0]) + j(a[1], b[1])


def rep_key(mode, ref):
    def rep(cands, db, ctx):
        un = [c for c in cands if not c['r4']] if os.environ.get('NOR4PREF') != '1' else []
        if un: cands = un
        cc = Counter(S.exq(c['sql'], db)['cols'] for c in cands if S.exq(c['sql'], db))
        if cc:
            tc = max(cc.items(), key=lambda kv: kv[1])[0]; cands = [c for c in cands if S.exq(c['sql'], db) and S.exq(c['sql'], db)['cols'] == tc] or cands
        u = lambda c: -GC.UG(c['sql'], ctx)[0]; ix = lambda c: S.IXP * GC.ix(c['sql']); fm = lambda c: float(S.SIGN @ S.form(c['sql']))
        w = lambda c: sim(feat(c['sql']), ref)
        k = {'R0': lambda c: (u(c), ix(c), fm(c), -c['slot']), 'R1': lambda c: (w(c), u(c), ix(c), fm(c), -c['slot']),
             'R2': lambda c: (w(c), fm(c), -c['slot']), 'R3': lambda c: (u(c), ix(c), w(c), fm(c), -c['slot'])}[mode]
        return max(cands, key=k)
    return rep


for rn in sys.argv[1:]:
    TR = {(str(x['dialog_id']), x['turn_id']): x for x in map(json.loads, open(f'src/runs/{rn}/traces.jsonl'))}
    g = lambda lab, r: (re.search(rf'(?m)^{lab}:\s*(.+)$', r) or [None, ''])[1].strip()
    EV, WS = {}, {}
    for i, t in enumerate(A):
        x = TR[(t['did'], t['tid'])]; r = x['response'] or ''
        EV[i] = (evidence(g('POSITIVE', r), g('NEGATIVE', r), t['db']), g('POSITIVE', r), x['pred_sql'] or '')
        WS[i] = (S.exq(x['pred_sql'], t['db']) or {}).get('sig') if x['pred_sql'] else None
    # (a)
    C = Counter()
    for i, t in enumerate(A):
        G = clusters(t); wsig = (S.exq(W[i]['sql'], t['db']) or {}).get('sig') if W[i]['sql'] else None
        if not G or len(G.get(wsig, [])) == 0 or len(G.get(wsig, [])) > 4 or len(G) < 2: continue
        C[(judge(W[i]['sql'], t['db'], EV[i][0]), WS[i] == wsig, W[i]['ok'])] += 1
    print(f'== {rn}\n(a) 争议轮胜簇 对/总:' + ' '.join(f'{j}·{"同" if a else "异"} {C[(j, a, True)]}/{C[(j, a, True)] + C[(j, a, False)]}' for j in 'SCU' for a in (True, False)))
    # (b)
    for th in (3, 4, 5, 8):
        new = []
        for i, t in enumerate(A):
            G = clusters(t); wsig = (S.exq(W[i]['sql'], t['db']) or {}).get('sig') if W[i]['sql'] else None
            if not G or len(G.get(wsig, [])) > th or len(G) < 2: new.append(W[i]['ok']); continue
            keep = {s for s in G if judge(G[s][0]['sql'], t['db'], EV[i][0]) != 'C'}
            if not keep or wsig in keep: new.append(W[i]['ok']); continue
            ck = lambda tt, gg, cands, s: (s in keep, len(gg[s]), -min(cands[j]['slot'] for j in gg[s]))
            new.append(S.select(t, prune=False, use_route=False, cluster_key=ck)['ok'])
        q, im, D = metr(A, new); dw = sum(all(D[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D[d]) for d in D0)
        w_ = sum(a and not b for a, b in zip(new, [x['ok'] for x in W])); l_ = sum(b and not a for a, b in zip(new, [x['ok'] for x in W]))
        print(f'(b) 剪被反驳簇(胜簇 ≤{th} 票):轮 {w_}/{l_} → {q:.2f}/{im:.2f}(Δ {q-q0:+.2f}/{im-i0:+.2f},段 {dw}/{dl})', flush=True)
    # (c)
    mixed = []
    for i, t in enumerate(A):
        info = {}; S.select(t, prune=False, use_route=False, info=info)
        G = clusters(t); wsig = (S.exq(W[i]['sql'], t['db']) or {}).get('sig') if W[i]['sql'] else None
        mem = G.get(wsig, [])
        if len({c['ok'] for c in mem}) == 2: mixed.append(i)
    print(f'(c) 胜簇内对错不一 {len(mixed)} 轮;现役代表对 {sum(W[i]["ok"] for i in mixed)}')
    for src, idx in (('POSITIVE', 1), ('最终SQL', 2)):
        for mode in ('R1', 'R2', 'R3'):
            new = [w['ok'] for w in W]
            for i, t in enumerate(A):
                ref = feat(EV[i][idx]) if EV[i][idx] else None
                if ref is None: continue
                rp = rep_key(mode, ref)
                new[i] = S.select(t, prune=False, use_route=False, rep_mode=lambda cands, db, _t=t, _rp=rp: _rp(cands, db, _t.get('ctx')))['ok']
            q, im, D = metr(A, new); dw = sum(all(D[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D[d]) for d in D0)
            print(f'   {src} {mode}:对错不一轮中对 {sum(new[i] for i in mixed)} | 全局 {q:.2f}/{im:.2f}(Δ {q-q0:+.2f}/{im-i0:+.2f},段 {dw}/{dl})', flush=True)
