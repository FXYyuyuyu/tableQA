#!/usr/bin/env python3
"""核对 e321 同步投票是否按规则生效:由各链上一轮输出(经同一 repair_fix 写回)重算 多数票数 / 替换 / 撤 SQL,与轨迹记录逐项比对。"""
import json, os, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e237_sync_consensus']
sys.argv = ['x', 'dev']
import sync_consensus as SC
SR = SC.SR
tag, ds = sys.argv[1] if len(sys.argv) > 2 else 'e321ds', 'sparc'
RUNS = ['e316r_e215d_e055fp_lessonfirst', 'e316r_e139_plan2', 'e316r_e139_edit', 'e316r_e224d_e170_fix', 'e316r_e139_e005', 'e313d_p5', 'e316r_e142_chainrw_bankv2', 'e312d_p7']
T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/e321ds_{r}/traces.jsonl', encoding='utf-8'))} for r in RUNS]
c = Counter(); bad = []
for k in sorted(T[0], key=lambda k: (int(k[0]), k[1])):
    did, j = k
    if j == 0: continue
    db = T[0][k]['db_id']
    prev = [SC.repair_fix(T[m][(did, j - 1)]['pred_sql'], db, ds) for m in range(8)]
    wsig, _, votes, sigs = SC.majority(prev, db, ds)
    rep = [wsig is not None and votes >= 5 and sigs[m] != wsig for m in range(8)]
    wh = [(not rep[m]) and sum(sigs[x] is not None and sigs[x] == sigs[m] for x in range(8) if x != m) < 2 for m in range(8)]
    c['轮'] += 1; c['报错链'] += sum(s is None for s in sigs)
    for m in range(8):
        t = T[m][k]
        c['票数一致'] += (t.get('pool_votes') or 0) == votes
        c['替换一致'] += bool(t.get('consensus_replaced')) == rep[m]
        if not t.get('replayed'):
            c['撤SQL(生成链)'] += 1; c['撤SQL一致'] += bool(t.get('withheld')) == wh[m]
        c['链-轮'] += 1
        if (t.get('pool_votes') or 0) != votes or bool(t.get('consensus_replaced')) != rep[m]: bad.append((did, j, m, t.get('pool_votes'), votes))
print(dict(c)); print('不一致样例', bad[:10])
