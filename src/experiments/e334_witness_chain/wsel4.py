#!/usr/bin/env python3
"""e334 步骤 12(零 GPU,CoSQL train;用户 11-01):见证剪候选(先剪候选再分簇)。被反驳(C)的候选移出池，再按现役复刻栈分簇投票;
全被反驳则不剪。胜簇 ≤ th 票时生效(th=8 即全部轮)。另报：同簇成员判定不一的簇数(剪候选与剪簇的唯一差别)。"""
import os, sys, json, re
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wsel import A, W, q0, i0, D0, metr, clusters, evidence, judge, S

for rn in sys.argv[1:]:
    TR = {(str(x['dialog_id']), x['turn_id']): x['response'] or '' for x in map(json.loads, open(f'src/runs/{rn}/traces.jsonl'))}
    g = lambda lab, r: (re.search(rf'(?m)^{lab}:\s*(.+)$', r) or [None, ''])[1].strip()
    J, mix = {}, 0
    for i, t in enumerate(A):
        r = TR[(t['did'], t['tid'])]; ev = evidence(g('POSITIVE', r), g('NEGATIVE', r), t['db'])
        J[i] = [judge(c['sql'], t['db'], ev) for c in t['cands']]
        G = defaultdict(set)
        for c, j in zip(t['cands'], J[i]):
            s = (S.exq(c['sql'], t['db']) or {}).get('sig') if c['sql'] else None
            if s is not None: G[s].add(j)
        mix += sum(len(v) > 1 for v in G.values())
    print(f'== {rn}:同簇成员判定不一的簇 {mix}')
    for th in (3, 4, 5, 8):
        new = []
        for i, t in enumerate(A):
            G = clusters(t); wsig = (S.exq(W[i]['sql'], t['db']) or {}).get('sig') if W[i]['sql'] else None
            if not G or len(G.get(wsig, [])) > th or 'C' not in J[i] or all(j == 'C' for c, j in zip(t['cands'], J[i]) if c['sql']):
                new.append(W[i]['ok']); continue
            t2 = dict(t, cands=[c if j != 'C' else dict(c, sql='') for c, j in zip(t['cands'], J[i])])
            new.append(S.select(t2, prune=False, use_route=False)['ok'])
        q, im, D = metr(A, new); dw = sum(all(D[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D[d]) for d in D0)
        w_ = sum(a and not b['ok'] for a, b in zip(new, W)); l_ = sum(b['ok'] and not a for a, b in zip(new, W))
        print(f'  剪候选(胜簇 ≤{th} 票):轮 {w_}/{l_} → {q:.2f}/{im:.2f}(Δ {q-q0:+.2f}/{im-i0:+.2f},段 {dw}/{dl})', flush=True)
