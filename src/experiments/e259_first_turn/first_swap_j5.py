#!/usr/bin/env python3
"""e259 用户第 1 点对策的 J5(train,零 GPU):首轮换入"单轮层面不同"的生成器能否抬首轮数票。
池 = 共识池 e247t5 的首轮;替代者 = train 镜像集上已有完整运行的首轮输出(首轮与历史无关,可离线替换)。
(i) 原则性:被替换槽 = 首轮与其余 7 链平均一致率最高者;替代者 = 首轮单链 ≥ 被替换链、且"与池多数同错"率最低者 ⇒ 报 train 首轮数票。
(ii) 上界:按库 5 折,在训练折上搜索 (槽, 替代者) 使首轮数票最高,留出折上评估 ⇒ 报交叉验证首轮数票(对照原池)。
用法:first_swap_j5.py"""
import itertools, json, os, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR

POOL = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
NM = ['e055fp', 'plan2', 'edit', 'e170', 'e005', 'A7', 'chainrw', 'compedit']
EXCL = ('e247t', 'e254t', 'e253t5', 'e248_', 'e249_')


def judge(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def first_turns(run):
    return {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl')) if t['turn_id'] == 0}


def main():
    alts = []
    for d in sorted(os.listdir('src/runs')):
        f = f'src/runs/{d}/config.yaml'
        if d.startswith(EXCL) or d.endswith('_none') or not os.path.exists(f): continue
        c = open(f).read()
        if 'split: train' not in c or 'mirror_ids' not in c: continue
        try: n = sum(1 for _ in open(f'src/runs/{d}/traces.jsonl'))
        except Exception: continue
        if n >= 1233: alts.append(d)
    P = [first_turns(r) for r in POOL]; keys = sorted(P[0], key=int)
    A = {r: first_turns(r) for r in alts if r not in POOL}
    A = {r: v for r, v in A.items() if all(k in v for k in keys)}
    G = {k: (P[0][k]['gold'], P[0][k]['db_id']) for k in keys}
    allsql = sorted({(t[k]['pred_sql'] or '', *G[k]) for t in list(P) + list(A.values()) for k in keys})
    with ProcessPoolExecutor(16) as ex: R = dict(zip(allsql, ex.map(judge, allsql, chunksize=16)))
    sig = {}
    for s, g, db in allsql: sig[(s, db)] = SR.sig(s, db, 'sparc')
    ok = lambda t, k: R[(t[k]['pred_sql'] or '', *G[k])]
    sg = lambda t, k: sig[(t[k]['pred_sql'] or '', G[k][1])]

    def vote(cols, k):
        grp = defaultdict(list)
        for i, t in enumerate(cols):
            s = sg(t, k)
            if s is not None: grp[s].append(i)
        if not grp: return ok(cols[0], k)
        w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s])))
        return ok(cols[min(grp[w])], k)
    base = sum(vote(P, k) for k in keys) / len(keys)
    # 首轮冗余:各槽与其余链平均一致率
    agr = [sum(sg(P[a], k) is not None and sg(P[a], k) == sg(P[b], k) for b in range(8) if b != a for k in keys) / (7 * len(keys)) for a in range(8)]
    acc = [sum(ok(P[a], k) for k in keys) / len(keys) for a in range(8)]
    print(f'train 首轮 {len(keys)} 轮,原池数票 {100*base:.2f};替代候选 {len(A)} 个运行')
    print('  各槽 首轮单链 / 与其余链平均一致率:', ', '.join(f'{NM[a]} {100*acc[a]:.1f}/{100*agr[a]:.1f}' for a in range(8)))
    # (i) 原则性
    s0 = max(range(8), key=lambda a: agr[a])
    maj = {k: None for k in keys}
    for k in keys:
        grp = defaultdict(list)
        for i, t in enumerate(P):
            s = sg(t, k)
            if s is not None: grp[s].append(i)
        maj[k] = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))) if grp else None
    def coerr(t):
        wrong_maj = [k for k in keys if maj[k] is not None and not ok(P[0] if False else t, k)]
        return sum(sg(t, k) == maj[k] for k in wrong_maj) / max(len(wrong_maj), 1)
    elig = [r for r, t in A.items() if sum(ok(t, k) for k in keys) / len(keys) >= acc[s0]]
    if elig:
        pick = min(elig, key=lambda r: coerr(A[r]))
        cols = list(P); cols[s0] = A[pick]
        v = sum(vote(cols, k) for k in keys) / len(keys)
        print(f'  (i) 原则性:替换最冗余槽 {NM[s0]}(一致率 {100*agr[s0]:.1f}%)← {pick}(首轮单链 {100*sum(ok(A[pick], k) for k in keys)/len(keys):.1f},'
              f'答错时与池多数同错 {100*coerr(A[pick]):.1f}%)⇒ 首轮数票 {100*v:.2f}(对原 {100*base:.2f})')
    # (ii) 交叉验证上界
    dbs = sorted({G[k][1] for k in keys}); random.Random(0).shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
    cv = cv0 = 0
    for f in range(5):
        tr = [k for k in keys if fold[G[k][1]] != f]; te = [k for k in keys if fold[G[k][1]] == f]
        best, bv = None, sum(vote(P, k) for k in tr)
        for s in range(8):
            for r, t in A.items():
                cols = list(P); cols[s] = t
                v = sum(vote(cols, k) for k in tr)
                if v > bv: best, bv = (s, r), v
        cols = list(P)
        if best: cols[best[0]] = A[best[1]]
        cv += sum(vote(cols, k) for k in te); cv0 += sum(vote(P, k) for k in te)
        print(f'    折 {f}:训练折最优 {best if best is None else (NM[best[0]], best[1])}')
    print(f'  (ii) 按库 5 折交叉验证:替换后首轮数票 {100*cv/len(keys):.2f} vs 原 {100*cv0/len(keys):.2f}')


if __name__ == '__main__':
    main()
