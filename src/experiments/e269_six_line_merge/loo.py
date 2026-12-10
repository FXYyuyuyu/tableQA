#!/usr/bin/env python3
"""e269 用户第 1 点:四条六行程式链(e055fp / e170 / e005 / 编辑词表)能否缩到 3 或 2 条 —— 离线去链(只从投票里去掉,历史不变 = 乐观近似)。
两划分:train 镜像(e247t5 池,官方语义)/ dev(e241 池,TS)。报 简化数票、首轮 / 追问、pass@k、该链"独有正解"轮数、与其余六行链的两两一致率。"""
import itertools, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
NM = ['e055fp', 'plan2', 'edit', 'e170', 'e005', 'A7', 'chainrw', 'compedit']
SIX = [0, 3, 4, 7]
POOL = {'train': ('e247t5_', ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']),
        'dev': ('e241_', ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix'])}


def jtrain(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def jdev(a):
    from first_error import ts
    return bool(ts(a))


for sp, (pre, ch) in POOL.items():
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{pre}{c}/traces.jsonl'))} for c in ch]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); G = {k: (T[0][k]['gold'], T[0][k]['db_id']) for k in keys}
    allq = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in T for k in keys})
    with ProcessPoolExecutor(20) as ex: R = dict(zip(allq, ex.map(jtrain if sp == 'train' else jdev, allq, chunksize=16)))
    ok = [{k: R[(t[k]['pred_sql'] or '', *G[k])] for k in keys} for t in T]
    S = [{k: SR.sig(t[k]['pred_sql'] or '', G[k][1], 'sparc') for k in keys} for t in T]

    def vote(mem, k):
        grp = defaultdict(list)
        for i in mem:
            if S[i][k] is not None: grp[S[i][k]].append(i)
        if not grp: return ok[mem[0]][k]
        w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); return ok[min(grp[w])][k]

    def ev(mem):
        v = [vote(mem, k) for k in keys]
        f0 = [i for i, k in enumerate(keys) if k[1] == 0]; fu = [i for i, k in enumerate(keys) if k[1] > 0]
        p = sum(any(ok[i][k] for i in mem) for k in keys)
        return 100 * sum(v) / len(keys), 100 * sum(v[i] for i in f0) / len(f0), 100 * sum(v[i] for i in fu) / len(fu), 100 * p / len(keys), v
    full = ev(list(range(8)))
    print(f'== {sp}({len(keys)} 轮):8 链 数票 {full[0]:.2f}(首轮 {full[1]:.2f} / 追问 {full[2]:.2f})pass@8 {full[3]:.2f}')
    for i in SIX:
        others = [j for j in range(8) if j != i]
        sole = sum(ok[i][k] and not any(ok[j][k] for j in others) for k in keys)
        agr = sum(S[i][k] is not None and S[i][k] == S[j][k] for j in SIX if j != i for k in keys) / (3 * len(keys))
        print(f'   {NM[i]:<9} 单链 {100*sum(ok[i].values())/len(keys):.2f} | 独有正解 {sole} 轮 | 与其余三条六行链一致 {100*agr:.1f}%')
    for drop in [(i,) for i in SIX] + list(itertools.combinations(SIX, 2)):
        mem = [j for j in range(8) if j not in drop]; r = ev(mem)
        w = sum(b and not a for a, b in zip(full[4], r[4])); l = sum(a and not b for a, b in zip(full[4], r[4]))
        print(f'   去 {"+".join(NM[d] for d in drop):<18} {len(mem)} 链 数票 {r[0]:.2f}({r[0]-full[0]:+.2f};首轮 {r[1]-full[1]:+.2f} 追问 {r[2]-full[2]:+.2f})pass@k {r[3]:.2f} 赢/输 {w}/{l}')
