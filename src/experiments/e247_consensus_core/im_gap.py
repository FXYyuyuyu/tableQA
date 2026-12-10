#!/usr/bin/env python3
"""e247 收尾诊断(零 GPU):现部署(e241 + EM W1–W6 + H1b)IM-TS 失败的对话按"错几轮 / 错轮池里是否有正确候选 / 正确候选票数"分层,
定位与 Rose IM-TS 剩余差距(−0.71 ≈ 3 段)最近的可及面。用法:im_gap.py"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
from first_error import ts
from h1_rule import rewrite as h1b

POOL = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open('src/experiments/e242_first_em/pred_e241_em6.sql', encoding='utf-8')]; it = iter(lines); dep = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): dep.append(next(it))
dep = [h1b(s, r['question'], True) or s for s, r in zip(dep, R)]
T = [{(str(t['dialog_id']), t['turn_id']): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/e241_{p}/traces.jsonl'))} for p in POOL]
keys = [(str(r['dialog_id']), r['turn_id']) for r in R]
jobs = [(s, r['gold'], r['db_id']) for s, r in zip(dep, R)] + [(t[k], r['gold'], r['db_id']) for t in T for k, r in zip(keys, R)]
CF = 'src/experiments/e247_consensus_core/im_gap_ok.json'
if os.path.exists(CF): OK = json.load(open(CF))
else:
    with ProcessPoolExecutor(16) as ex: OK = list(ex.map(ts, jobs, chunksize=8))
    json.dump(OK, open(CF, 'w'))
n = len(R); dok = OK[:n]; cok = [OK[n + c * n: n + (c + 1) * n] for c in range(8)]
D = defaultdict(list)
for q, r in enumerate(R): D[r['dialog_id']].append(q)
fail = {d: [q for q in ix if not dok[q]] for d, ix in D.items() if not all(dok[q] for q in ix)}
print(f'对话 {len(D)},IM-TS 失败 {len(fail)}({100*(1-len(fail)/len(D)):.2f}% 通过);按错轮数:', dict(sorted(Counter(min(len(v), 4) for v in fail.values()).items())))
one = {d: v[0] for d, v in fail.items() if len(v) == 1}
st = Counter()
for d, q in one.items():
    r = R[q]; nc = sum(cok[c][q] for c in range(8))
    sigs = [SR.sig(T[c][keys[q]], r['db_id'], 'sparc') for c in range(8)]
    grp = Counter(s for s in sigs if s is not None); top = grp.most_common(1)[0][1] if grp else 0
    csig = {sigs[c] for c in range(8) if cok[c][q] and sigs[c] is not None}
    cv = max((grp[s] for s in csig), default=0)
    pos = '首轮' if r['turn_id'] == 0 else '追问'
    band = '池无正解' if nc == 0 else ('正解与胜者同票' if cv == top else ('正解差1票' if cv == top - 1 else '正解差≥2票'))
    dsig = SR.sig(dep[q], r['db_id'], 'sparc')
    if nc > 0 and dsig in csig: band = '同簇选错代表(原库同结果)'
    elif nc > 0 and cv == top: band = '正解与胜者平票'
    st[pos, band] += 1
print(f'只错一轮的失败对话 {len(one)} 段:')
for (pos, band), m in sorted(st.items()): print(f'   {pos} · {band:<20} {m}')
