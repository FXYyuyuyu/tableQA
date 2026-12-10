#!/usr/bin/env python3
"""e255 用户第 1 点(缩池)+ 第 5 点(写法分裂)J5,零 GPU、简化多数票(执行签名,平票取槽位靠前)。
第 1 点:train(共识纠偏池 e247t5 / e254t5)上逐步后向删链(每步删去"删后 train 池 QM 最高"的链),得到 8→3 条的嵌套组成;
        dev(e241 / e254d5)按同一组成评一次。另报:小池里 e005 换成 e005+形状 的增益是否比 8 链池大。
第 5 点:同一轮里 规范化 AST(e154 _norm2)相同 但 执行签名不同 的候选对数(写法分裂若存在才会稀释票数);以及同一结果组内有多种写法的轮数(不影响票数)。
用法:pool_reduce_j5.py"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e163_first_error', 'src/experiments/e250_form_consensus']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
from formmaj import _norm2

NAMES = ['e055fp', 'plan2', 'edit', 'e170', 'e005', 'opfirst', 'chainrw', 'compedit']
RUNS = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
        'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}
TAG = {'train': ('e247t5', 'e254t5', 'e253t_e005'), 'dev': ('e241', 'e254d5', 'e253d_e005')}


def judge(a):
    s, g, db, split = a
    if split == 'dev':
        from first_error import ts
        return bool(ts((s, g, db)))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def load(split, shape=False):
    t0, t1, e5 = TAG[split]
    runs = [f'{t0}_{r}' for r in RUNS[split]]
    if shape: runs[4] = f'{t1}_{e5}'
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in runs]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))
    jobs = [(T[c][k]['pred_sql'] or '', T[c][k]['gold'], T[c][k]['db_id'], split) for c in range(8) for k in keys]
    with ProcessPoolExecutor(16) as ex: R = list(ex.map(judge, jobs, chunksize=16))
    n = len(keys); ok = [dict(zip(keys, R[c * n:(c + 1) * n])) for c in range(8)]
    S = [{k: SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc') for k in keys} for c in range(8)]
    return T, keys, ok, S


def score(keys, ok, S, sub):
    good = {}
    for k in keys:
        grp = {}
        for c in sub:
            if S[c][k] is not None: grp.setdefault(S[c][k], []).append(c)
        v = min(grp[max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))]) if grp else sub[0]
        good[k] = ok[v][k]
    D = defaultdict(list)
    for k in keys: D[k[0]].append(good[k])
    return 100 * sum(good.values()) / len(keys), 100 * sum(all(x) for x in D.values()) / len(D)


def main():
    tr = {s: load('train', s) for s in (False, True)}; dv = {s: load('dev', s) for s in (False, True)}
    sub = list(range(8)); order = []
    print('== 第 1 点:train 后向删链(原 e005)→ 同组成在 dev 上;QM / IM;最后两列 = 槽 4 换成 e005+形状')
    while len(sub) >= 3:
        a = score(tr[False][1], tr[False][2], tr[False][3], sub); b = score(dv[False][1], dv[False][2], dv[False][3], sub)
        a2 = score(tr[True][1], tr[True][2], tr[True][3], sub) if 4 in sub else (None, None)
        b2 = score(dv[True][1], dv[True][2], dv[True][3], sub) if 4 in sub else (None, None)
        f = lambda x: '   —   ' if x[0] is None else f'{x[0]:.2f}/{x[1]:.2f}'
        print(f'  {len(sub)} 链 [{",".join(NAMES[c] for c in sub)}]  train {f(a)}  dev {f(b)}  | +形状 train {f(a2)}  dev {f(b2)}')
        if len(sub) == 3: break
        best = max(sub, key=lambda c: score(tr[False][1], tr[False][2], tr[False][3], [x for x in sub if x != c]))
        sub = [x for x in sub if x != best]; order.append(NAMES[best])
    print('  删除顺序:', ' → '.join(order))
    # 第 5 点
    for split, (T, keys, ok, S) in (('train', tr[False]), ('dev', dv[False])):
        split_pairs = multi = 0
        for k in keys:
            byn = defaultdict(set); bys = defaultdict(set)
            for c in range(8):
                if S[c][k] is None: continue
                f = _norm2(T[c][k]['pred_sql']); byn[f].add(S[c][k]); bys[S[c][k]].add(f)
            split_pairs += sum(len(v) > 1 for v in byn.values()); multi += any(len(v) > 1 for v in bys.values())
        print(f'== 第 5 点 {split}:规范化 AST 相同但执行结果不同的写法 {split_pairs} 处;同一结果组内含多种写法的轮 {multi} / {len(keys)}(只影响选代表,不影响票数)')


if __name__ == '__main__':
    main()
