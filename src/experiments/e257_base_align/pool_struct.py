#!/usr/bin/env python3
"""e257 诊断:8B(e241)与 gpt-oss(oss2s5)共识池的结构对比(dev,TS):单链、pass@8、两两结果一致率、简化数票 QM/IM、首轮/追问。"""
import json, os, sys, itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
from first_error import ts
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
POOLS = {k: v for k, v in {'8B e241': [f'e241_{c}' for c in CH], 'gpt-oss oss2': [f'oss2s5_oss2_{c}' for c in CH], 'gpt-oss oss3': [f'oss3s5_oss3_{c}' for c in CH], '4B q4b': [f'q4bs5_q4b_{c}' for c in CH]}.items() if k in (sys.argv[1:] or ['8B e241', 'gpt-oss oss2', '4B q4b'])}
for nm, runs in POOLS.items():
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in runs]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))
    jobs = [(T[c][k]['pred_sql'] or '', T[c][k]['gold'], T[c][k]['db_id']) for c in range(8) for k in keys]
    with ProcessPoolExecutor(16) as ex: R = list(ex.map(ts, jobs, chunksize=16))
    n = len(keys); ok = [dict(zip(keys, map(bool, R[c * n:(c + 1) * n]))) for c in range(8)]
    S = [{k: SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc') for k in keys} for c in range(8)]
    vote = {}
    for k in keys:
        grp = {}
        for c in range(8):
            if S[c][k] is not None: grp.setdefault(S[c][k], []).append(c)
        vote[k] = ok[min(grp[max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))])][k] if grp else False
    D = defaultdict(list)
    for k in keys: D[k[0]].append(vote[k])
    agree = sum(S[a][k] == S[b][k] and S[a][k] is not None for a, b in itertools.combinations(range(8), 2) for k in keys) / (28 * n)
    co_err = sum((not ok[a][k]) and (not ok[b][k]) and S[a][k] == S[b][k] for a, b in itertools.combinations(range(8), 2) for k in keys) / max(sum((not ok[a][k]) and (not ok[b][k]) for a, b in itertools.combinations(range(8), 2) for k in keys), 1)
    f0 = [k for k in keys if k[1] == 0]; fo = [k for k in keys if k[1] > 0]
    single = [100 * sum(o.values()) / n for o in ok]
    print(f'== {nm}:单链 均 {sum(single)/8:.2f} 最高 {max(single):.2f};pass@8 {100*sum(any(o[k] for o in ok) for k in keys)/n:.2f};'
          f'两两结果一致 {100*agree:.1f}%;同错时错成同一答案 {100*co_err:.1f}%')
    print(f'   简化数票 QM {100*sum(vote.values())/n:.2f}  IM {100*sum(all(v) for v in D.values())/len(D):.2f}  首轮 {100*sum(vote[k] for k in f0)/len(f0):.2f}  追问 {100*sum(vote[k] for k in fo)/len(fo):.2f}'
          f'  | 单链均 首轮 {sum(100*sum(o[k] for k in f0)/len(f0) for o in ok)/8:.2f} 追问 {sum(100*sum(o[k] for k in fo)/len(fo) for o in ok)/8:.2f}')
