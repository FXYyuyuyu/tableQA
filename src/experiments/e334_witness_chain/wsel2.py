#!/usr/bin/env python3
"""e334 步骤 8b:胜簇被见证反驳(C)时的备选头寸。变体(预先设定):V1 改选票最多的非 C 簇(≥2 票);V2 另要求票数 ≥ 胜簇 − 1。
另报：胜簇 C 的轮里，任一他簇对的比例(改选的上界)。"""
import os, sys, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wsel import A, W, q0, i0, D0, metr, clusters, evidence, judge, S
for rn in sys.argv[1:]:
    tr = {(str(x['dialog_id']), x['turn_id']): x['response'] or '' for x in map(json.loads, open(f'src/runs/{rn}/traces.jsonl'))}
    g = lambda lab, r: (re.search(rf'(?m)^{lab}:\s*(.+)$', r) or [None, ''])[1].strip()
    for th in (4, 5):
        res = {v: [[w['ok'] for w in W], 0, 0, 0] for v in ('V1', 'V2')}; nc = anyok = 0
        for i, t in enumerate(A):
            G = clusters(t); wsig = (S.exq(W[i]['sql'], t['db']) or {}).get('sig') if W[i]['sql'] else None
            wv = len(G.get(wsig, []))
            if wv == 0 or wv > th or len(G) < 2: continue
            r = tr.get((t['did'], t['tid']), ''); ev = evidence(g('POSITIVE', r), g('NEGATIVE', r), t['db'])
            if judge(W[i]['sql'], t['db'], ev) != 'C': continue
            nc += 1; anyok += any(cs[0]['ok'] for s, cs in G.items() if s != wsig)
            J = {s: judge(cs[0]['sql'], t['db'], ev) for s, cs in G.items() if s != wsig}
            for v, mn in (('V1', 2), ('V2', max(2, wv - 1))):
                alt = [s for s in J if J[s] != 'C' and len(G[s]) >= mn]
                if not alt: continue
                s = max(alt, key=lambda s: (len(G[s]), J[s] == 'S')); ok = G[s][0]['ok']; R = res[v]
                R[0][i] = ok; R[1] += 1; R[2] += ok and not W[i]['ok']; R[3] += W[i]['ok'] and not ok
        print(f'{rn} ≤{th} 票：胜簇被反驳 {nc} 轮(胜簇对 {sum(W[i]["ok"] for i in range(0))}),其中他簇有对 {anyok}')
        for v, R in res.items():
            q, im, D = metr(A, R[0]); dw = sum(all(D[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D[d]) for d in D0)
            print(f'   {v} 开火 {R[1]} 改对 {R[2]} 改错 {R[3]} → {q:.2f}/{im:.2f}(Δ {q-q0:+.2f}/{im-i0:+.2f},段 {dw}/{dl})', flush=True)
