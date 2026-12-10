#!/usr/bin/env python3
"""e259 dev 一次:首轮按 train 首轮可靠度加权数票(W)/ 平票按可靠度破平(T)。用法:first_weight_dev.py W|T <out.sql>"""
import json, math, os, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
MODE, OUTP = sys.argv[1], sys.argv[2]
ACC = [0.843, 0.821, 0.771, 0.821, 0.743, 0.857, 0.840, 0.829]     # train e247t5 首轮(e055fp plan2 edit e170 e005 A7 chainrw compedit),见 first_chain.log
W = [math.log(a / (1 - a)) for a in ACC]; RANK = sorted(range(8), key=lambda c: -ACC[c])
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/e241_{c}/traces.jsonl'))} for c in CH]
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open('src/experiments/e242_first_em/pred_e241_em6.sql')]; it = iter(lines); dep = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): dep.append(next(it))
new = list(dep); ch = 0
for q, r in enumerate(R):
    if r['turn_id'] != 0: continue
    k = (str(r['dialog_id']), 0); db = r['db_id']; grp = defaultdict(list)
    for c in range(8):
        s = SR.sig(T[c][k]['pred_sql'] or '', db, 'sparc')
        if s is not None: grp[s].append(c)
    if not grp: continue
    if MODE == 'W': win = max(grp, key=lambda s: (sum(W[c] for c in grp[s]), -min(grp[s])))
    else:
        mx = max(len(g) for g in grp.values()); tied = [s for s, g in grp.items() if len(g) == mx]
        if len(tied) < 2: continue
        win = min(tied, key=lambda s: min(RANK.index(c) for c in grp[s]))
    if SR.sig(dep[q], db, 'sparc') == win: continue
    c = min(grp[win], key=lambda c: RANK.index(c)); new[q] = T[c][k]['pred_sql']; ch += 1
it = iter(new)
with open(OUTP, 'w', encoding='utf-8') as f:
    for i in range(max(by) + 1):
        if i > 0: f.write('\n')
        for j in sorted(by.get(i, {})): f.write(next(it) + '\n')
print(f'{MODE}:首轮改选 {ch} 轮')
