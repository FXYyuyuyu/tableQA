#!/usr/bin/env python3
"""e259 用户第 1 点:首轮 8 链是否退化为同一条链。分首轮 / 追问报:两两执行结果一致率、同错时错成同一答案的比例、
最大簇平均票数、全票一致比例、pass@8 − 数票(选择头寸)、数票 − 单链均(集成增益)。用法:redundancy.py <名=运行前缀:判对口径> ..."""
import itertools, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e163_first_error', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
DEV = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
TRN = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']


def judge(a):
    s, g, db, mode = a
    if mode == 'ts':
        from first_error import ts
        return bool(ts((s, g, db)))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


for arg in sys.argv[1:]:
    name, rest = arg.split('='); pre, mode = rest.split(':')
    runs = [f'{pre}_{c}' for c in (TRN if mode == 'nd' else DEV)]
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in runs]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); n = len(keys)
    with ProcessPoolExecutor(16) as ex:
        R = list(ex.map(judge, [(T[c][k]['pred_sql'] or '', T[c][k]['gold'], T[c][k]['db_id'], mode) for c in range(8) for k in keys], chunksize=16))
    ok = [dict(zip(keys, R[c * n:(c + 1) * n])) for c in range(8)]
    S = [{k: SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc') for k in keys} for c in range(8)]
    for part, ks in (('首轮', [k for k in keys if k[1] == 0]), ('追问', [k for k in keys if k[1] > 0])):
        agree = co = coall = 0; top = full = vote_ok = pass8 = single = 0
        for k in ks:
            for a, b in itertools.combinations(range(8), 2):
                same = S[a][k] is not None and S[a][k] == S[b][k]; agree += same
                if not ok[a][k] and not ok[b][k]: coall += 1; co += same
            grp = defaultdict(list)
            for c in range(8):
                if S[c][k] is not None: grp[S[c][k]].append(c)
            w = max(grp, key=lambda x: (len(grp[x]), -min(grp[x]))) if grp else None
            top += len(grp[w]) if w else 0; full += bool(w) and len(grp[w]) == 8
            vote_ok += ok[min(grp[w])][k] if w else ok[0][k]; pass8 += any(o[k] for o in ok); single += sum(o[k] for o in ok) / 8
        m = len(ks)
        print(f'{name:<14}{part}  两两一致 {100*agree/(28*m):5.1f}%  同错错成同一答案 {100*co/max(coall,1):5.1f}%  最大簇均票 {top/m:.2f}  全票一致 {100*full/m:5.1f}%'
              f'  | 单链均 {100*single/m:5.2f} → 数票 {100*vote_ok/m:5.2f}(集成 +{100*(vote_ok-single)/m:.2f})  pass@8 {100*pass8/m:5.2f}(选择头寸 {100*(pass8-vote_ok)/m:.2f})')
