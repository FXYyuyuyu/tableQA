#!/usr/bin/env python3
"""e265 诊断(dev 首轮,零 GPU,不调参):PET-SQL 式跨模型一致性 —— 不同基座的链合并投票,首轮数票 / pass@k / 两两一致率。
仅用于判断"单模型池首轮冗余"是否是首轮选择差的来源;多模型池总参数超 20B,不作为 SLM 部署候选。"""
import json, os, sys, itertools
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
PRE = {'4B': 'q4bs5_q4b_', '8B': 'e241_', '14B': 'q14bs5_q14b_', 'oss': 'oss3s5_oss3_'}
BN = {'4B': '4B', '8B': '8B', '14B': '14B', 'oss': 'gpt-oss'}
OK = {k: set(v) for k, v in json.load(open('src/experiments/e265_first_gap/ok_first.json')).items()}
F = lambda r: {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
T = {(b, c): F(p + c) for b, p in PRE.items() for c in CH}
keys = sorted(T['8B', CH[0]], key=int); db = {k: T['8B', CH[0]][k]['db_id'] for k in keys}
S = {(b, c, k): SR.sig(T[b, c][k]['pred_sql'] or '', db[k], 'sparc') for (b, c) in T for k in keys}
ok = lambda b, c, k: k in OK[f'{BN[b]}|{c}']


def evalpool(members):
    v = p = a = 0
    for k in keys:
        grp = defaultdict(list)
        for i, (b, c) in enumerate(members):
            if S[b, c, k] is not None: grp[S[b, c, k]].append(i)
        if grp:
            w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); v += ok(*members[min(grp[w])], k)
        else: v += ok(*members[0], k)
        p += any(ok(b, c, k) for b, c in members)
    pairs = list(itertools.combinations(members, 2))
    a = sum(S[x + (k,)] is not None and S[x + (k,)] == S[y + (k,)] for x, y in pairs for k in keys) / (len(pairs) * len(keys))
    return 100 * v / len(keys), 100 * p / len(keys), 100 * a


for name, mem in [('8B 8 链', [('8B', c) for c in CH]), ('gpt-oss 8 链', [('oss', c) for c in CH]), ('14B 8 链', [('14B', c) for c in CH]),
                  ('8B 4 链 + oss 4 链(e055fp/e170/A7/chainrw)', [(b, c) for b in ('8B', 'oss') for c in (CH[0], CH[3], CH[5], CH[6])]),
                  ('4 基座 × 2 链(e055fp/A7)', [(b, c) for b in PRE for c in (CH[0], CH[5])]),
                  ('8B+14B+oss 16 链(8B/14B 各 8 → 合 24)', [(b, c) for b in ('8B', '14B', 'oss') for c in CH]),
                  ('全 32 链', [(b, c) for b in PRE for c in CH])]:
    v, p, a = evalpool(mem)
    print(f'{name:<44} 首轮数票 {v:.2f} | pass@k {p:.2f} | 两两一致 {a:.1f}%')
