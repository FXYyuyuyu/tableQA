#!/usr/bin/env python3
"""e161-B:更小更强的池 / 加权数票 / 锚定+否决 —— train 镜像上选,dev 一次检验(零 GPU)。

可用 11 条链 = 现役 8 条 + 3 条形状版(e055 / e057 / e005),train 与 dev 上都有。
规则(参数只在 train 上选):
  S1 子集数票:枚举全部 ≥3 条的子集(1981 种),最大执行簇 → 写法先验 → 位置;取 train 最优子集,及 train 前 10 名在 dev 上的均值(防挑中)。
  S2 加权数票:权重 = 该链 train 单链准确率的对数几率;在全部 11 条与现役 8 条上各算。
  S3 锚定+否决:锚 = train 单链最强的链;若其他链中有 ≥k 条落在同一个与锚不同的执行簇,则改选该簇;k 在 train 上选。
判对:train = 原库官方口径(规范形);dev = chan_eval 官方 test-suite 标签。聚类 = 原库执行规范形。
对照:现役 8 条的同一简化数票(dev 71.40)。H1b 等后处理与完整栈在选定后另行接入。
"""
import itertools, json, math, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror']
import anatomy as A
from transform_probe import canon, run
from repair_mirror import rep

# 链名 → (train 来源, dev chan_eval 通道)
CHAINS = {
    'e055': ('base:e055首轮池', 'e139_e055fp'), '规划': ('base:两步规划', 'e139_plan2'), '编辑': ('base:编辑式', 'e139_edit'),
    'e057': ('base:e057首轮池', 'e138a_full_hist'), 'e005': ('base:e005', 'e139_e005'), 'e007': ('base:e007', 'e139_e007'),
    '链改': ('base:链式改写v2', 'e142_chainrw_bankv2'), '词表': ('base:编辑词表', 'e137_bi_compedit'),
    'e055形': ('run:e160_shape_e055fp', 'e160d_shape_e055fp'), 'e057形': ('run:e160_shape', 'e160d_shape'),
    'e005形': ('run:e160_shape_e005', 'e160d_shape_e005')}
NAMES = list(CHAINS); BASE8 = NAMES[:8]


def load_train():
    keys, META, SQL, _ = A.load('train')
    S = {}
    for n, (src, _) in CHAINS.items():
        kind, name = src.split(':')
        if kind == 'base':
            for k in keys: S[(n, k)] = SQL[(name, k)]
        else:
            d = {}
            for l in open(f'src/runs/{name}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
            with ProcessPoolExecutor(max_workers=16) as ex:
                res = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
            for k in keys: S[(n, k)] = res[k]
    jobs = sorted({(S[(n, k)], META[k]['db']) for n in NAMES for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    OK = {(n, k): ok(S[(n, k)], k) for n in NAMES for k in keys}
    SIG = {(n, k): CAN.get((S[(n, k)], META[k]['db'])) for n in NAMES for k in keys}
    return keys, S, OK, SIG, [k[0] for k in keys]


def load_dev():
    CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    keys = list(range(len(R)))
    S = {(n, t): CH[dv]['sql'].get(str(t), '') or '' for n, (_, dv) in CHAINS.items() for t in keys}
    OK = {(n, t): bool(CH[dv]['ts'].get(str(t), False)) for n, (_, dv) in CHAINS.items() for t in keys}
    jobs = sorted({(S[(n, t)], R[t]['db_id']) for n in NAMES for t in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: CAN = {a: canon(r) for a, r in ex.map(run, jobs, chunksize=64)}
    SIG = {(n, t): CAN.get((S[(n, t)], R[t]['db_id'])) for n in NAMES for t in keys}
    return keys, S, OK, SIG, [str(R[t]['dialog_id']) for t in keys]


def make(S, OK, SIG):
    form = {}
    def f(n, k):
        if (n, k) not in form: form[(n, k)] = float(A.E.SIGN @ A.E.form(S[(n, k)]))
        return form[(n, k)]

    def vote(pool, k, w=None):
        g = defaultdict(list)
        for n in pool:
            s = SIG[(n, k)]
            if s is not None: g[s].append(n)
        if not g: return OK[(pool[0], k)]
        score = lambda s: (sum(w[n] for n in g[s]) if w else len(g[s]), -min(pool.index(n) for n in g[s]))
        best = max(g, key=score)
        r = max(g[best], key=lambda n: (f(n, k), -pool.index(n)))
        return OK[(r, k)]

    def anchor(pool, a, kk, k):
        sa = SIG[(a, k)]
        g = defaultdict(list)
        for n in pool:
            if n != a and SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        alt = [s for s in g if s != sa and len(g[s]) >= kk]
        if sa is None and not g: return OK[(a, k)]
        if sa is None or alt:
            cand = alt or list(g)
            best = max(cand, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s])))
            r = max(g[best], key=lambda n: (f(n, k), -pool.index(n)))
            return OK[(r, k)]
        return OK[(a, k)]
    return vote, anchor


def boot(v1, v0, dids):
    d = np.array(v1, float) - np.array(v0, float); byd = defaultdict(list)
    for x, di in zip(d, dids): byd[di].append(x)
    uq = sorted(byd); rng = np.random.RandomState(0); o = []
    for _ in range(2000):
        smp = rng.choice(len(uq), len(uq), replace=True)
        o.append(100 * sum(sum(byd[uq[i]]) for i in smp) / sum(len(byd[uq[i]]) for i in smp))
    o = np.array(o)
    return int(((np.array(v1) == 1) & (np.array(v0) == 0)).sum()), int(((np.array(v1) == 0) & (np.array(v0) == 1)).sum()), (o > 0).mean()


def main():
    tk, tS, tOK, tSIG, tD = load_train(); dk, dS, dOK, dSIG, dD = load_dev()
    tv, ta = make(tS, tOK, tSIG); dv, da = make(dS, dOK, dSIG)
    acc = lambda fn, keys: 100 * sum(fn(k) for k in keys) / len(keys)
    single = {n: sum(tOK[(n, k)] for k in tk) / len(tk) for n in NAMES}
    print('train 单链:' + ' / '.join(f'{n} {100*v:.2f}' for n, v in sorted(single.items(), key=lambda x: -x[1])))
    print('dev   单链:' + ' / '.join(f'{n} {100*sum(dOK[(n,t)] for t in dk)/len(dk):.2f}' for n in NAMES))
    tb = [tv(BASE8, k) for k in tk]; db = [dv(BASE8, t) for t in dk]
    print(f'\n对照 现役 8 条数票:train {100*np.mean(tb):.2f} / dev {100*np.mean(db):.2f}')
    # S1 子集
    res = []
    for r in range(3, len(NAMES) + 1):
        for sub in itertools.combinations(NAMES, r):
            res.append((acc(lambda k: tv(list(sub), k), tk), sub))
    res.sort(key=lambda x: -x[0])
    print(f'\nS1 子集数票(共 {len(res)} 种;train 前 10 → dev):')
    devs = []
    for tr, sub in res[:10]:
        v = [dv(list(sub), t) for t in dk]; devs.append(100 * np.mean(v))
        w, l, p = boot(v, db, dD)
        print(f'  {"、".join(sub):<48} train {tr:.2f}  dev {100*np.mean(v):.2f}({100*np.mean(v)-100*np.mean(db):+.2f},{w}/{l},P={100*p:.0f}%)')
    print(f'  train 前 10 名在 dev 上的均值 {np.mean(devs):.2f}(对照 {100*np.mean(db):.2f})')
    by_size = defaultdict(list)
    for tr, sub in res: by_size[len(sub)].append(tr)
    print('  各规模子集的 train 最优:' + ' / '.join(f'{s} 条 {max(v):.2f}' for s, v in sorted(by_size.items())))
    # S2 加权
    wt = {n: math.log(single[n] / (1 - single[n])) for n in NAMES}
    for lab, pool in (('11 条', NAMES), ('现役 8 条', BASE8)):
        t_ = [tv(pool, k, wt) for k in tk]; d_ = [dv(pool, t, wt) for t in dk]
        w, l, p = boot(d_, db, dD)
        print(f'\nS2 加权数票({lab}):train {100*np.mean(t_):.2f} / dev {100*np.mean(d_):.2f}({100*np.mean(d_)-100*np.mean(db):+.2f},{w}/{l},P={100*p:.0f}%)')
    # S3 锚定 + 否决
    a = max(NAMES, key=lambda n: single[n])
    print(f'\nS3 锚定+否决(锚 = train 最强单链 {a}):')
    best = None
    for pool_lab, pool in (('11 条', NAMES), ('现役 8 条+锚', BASE8 + ([a] if a not in BASE8 else []))):
        for kk in range(2, 7):
            tr = acc(lambda k: ta(pool, a, kk, k), tk)
            print(f'  {pool_lab} k={kk}: train {tr:.2f}')
            if best is None or tr > best[0]: best = (tr, pool_lab, pool, kk)
    tr, pl, pool, kk = best
    d_ = [da(pool, a, kk, t) for t in dk]; w, l, p = boot(d_, db, dD)
    print(f'  train 选定 {pl} k={kk}:dev {100*np.mean(d_):.2f}({100*np.mean(d_)-100*np.mean(db):+.2f},{w}/{l},P={100*p:.0f}%)')


if __name__ == '__main__':
    main()
