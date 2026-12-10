#!/usr/bin/env python3
"""e193 步骤 0:查 train / dev 近平票改选基率差(e191:票差 ≤1 决定对 W:L train 48:45 vs dev 35:99)。
W = 胜出组错、挑战组对;L = 胜出组对、挑战组错(挑战组 = 票差 ≤g 的其他组,e170 池简化数票)。
1 判对口径:官方口径(dev = test-suite TS,train = 原库 result_eq)vs 统一 EX 口径(原库执行结果 canon == gold canon,两划分同法)。
2 库级抽样方差:train 按库抽与 dev 同数量的库(1000 次),W/(W+L) 分布与 dev 的分位。
3 分层:首轮 / 追问、胜出票数、轮深。
4 生成条件:各链单链准确率、两两同错率、平均簇数、争议轮比例。
5 打印 train 近平票 W 对样例(人工看是否标注习惯 / 歧义)。"""
import os, random, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
from upper import load
from transform_probe import run, canon


def pairs(keys, OK, SIG, FORM, pool, gmax, lab):
    rep = lambda mem, k: max(mem, key=lambda n: (FORM[(n, k)], -pool.index(n)))
    out = []
    for k in keys:
        g = defaultdict(list)
        for n in pool:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if len(g) < 2: continue
        o = sorted(g, key=lambda s: (-len(g[s]), min(pool.index(n) for n in g[s])))
        w = o[0]; wl = lab(rep(g[w], k), k)
        for s in o[1:]:
            if len(g[w]) - len(g[s]) > gmax: continue
            sl = lab(rep(g[s], k), k)
            if wl != sl: out.append(dict(k=k, t='W' if sl else 'L', wv=len(g[w]), sv=len(g[s]), w=rep(g[w], k), s=rep(g[s], k)))
    return out


def wl(ps):
    c = Counter(p['t'] for p in ps); return c['W'], c['L']


def main():
    D = {}
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM, META, SQ, pool = load(split)
        jobs = sorted({(META[k]['gold'], META[k]['db']) for k in keys})
        with ProcessPoolExecutor(max_workers=20) as ex: G = {a: (canon(r) if r is not None else None) for a, r in ex.map(run, jobs, chunksize=32)}
        GS = {k: G[(META[k]['gold'], META[k]['db'])] for k in keys}
        EX = {(n, k): SIG[(n, k)] is not None and GS[k] is not None and SIG[(n, k)] == GS[k] for n in pool for k in keys}
        D[split] = dict(keys=keys, OK=OK, SIG=SIG, FORM=FORM, META=META, SQ=SQ, pool=pool, EX=EX)
    print('## 1 判对口径(票差 ≤1 / ≤2 的决定对 W:L,W 占比)')
    for split in ('train', 'dev'):
        d = D[split]
        for name, lab in (('官方口径', lambda n, k, d=d: d['OK'][(n, k)]), ('统一 EX', lambda n, k, d=d: d['EX'][(n, k)])):
            s = []
            for g in (1, 2):
                W, L = wl(pairs(d['keys'], d['OK'], d['SIG'], d['FORM'], d['pool'], g, lab)); s.append(f'≤{g}: {W}:{L}({100*W/max(W+L,1):.0f}%)')
            agree = np.mean([d['OK'][(n, k)] == d['EX'][(n, k)] for n in d['pool'] for k in d['keys']])
            print(f'   {split:<5} {name:<6} ' + '  '.join(s) + f'   官方 vs EX 标签一致 {100*agree:.1f}%')
    # 2 库级抽样
    print('## 2 库级抽样(统一 EX 口径,票差 ≤1)')
    dv = D['dev']; tr = D['train']
    pd = pairs(dv['keys'], dv['OK'], dv['SIG'], dv['FORM'], dv['pool'], 1, lambda n, k: dv['EX'][(n, k)])
    pt = pairs(tr['keys'], tr['OK'], tr['SIG'], tr['FORM'], tr['pool'], 1, lambda n, k: tr['EX'][(n, k)])
    ndb = len({dv['META'][k]['db'] for k in dv['keys']}); dbs = sorted({tr['META'][k]['db'] for k in tr['keys']})
    Wd, Ld = wl(pd); rd = Wd / max(Wd + Ld, 1)
    byd = defaultdict(list)
    for p in pt: byd[tr['META'][p['k']]['db']].append(p)
    rng = random.Random(0); rs = []
    for _ in range(1000):
        sub = rng.sample(dbs, min(ndb, len(dbs))); W, L = wl([p for db in sub for p in byd[db]])
        if W + L: rs.append(W / (W + L))
    rs = np.array(rs)
    print(f'   dev 库数 {ndb},train 库数 {len(dbs)};dev W 占比 {100*rd:.0f}%;train 抽 {ndb} 库:中位 {100*np.median(rs):.0f}%,'
          f'5–95% [{100*np.percentile(rs,5):.0f}%, {100*np.percentile(rs,95):.0f}%],≤dev 的比例 {100*np.mean(rs <= rd):.1f}%')
    # 3 分层
    print('## 3 分层(统一 EX,票差 ≤1;W:L)')
    for split in ('train', 'dev'):
        d = D[split]; ps = pairs(d['keys'], d['OK'], d['SIG'], d['FORM'], d['pool'], 1, lambda n, k, d=d: d['EX'][(n, k)])
        st = defaultdict(Counter)
        for p in ps:
            st['首轮' if p['k'][1] == 0 else '追问'][p['t']] += 1
            st[f'胜出 {p["wv"]} 票'][p['t']] += 1
            st[f'轮深 {min(p["k"][1], 3)}{"+" if p["k"][1] >= 3 else ""}'][p['t']] += 1
        print(f'   {split}: ' + ' | '.join(f'{a} {c["W"]}:{c["L"]}' for a, c in sorted(st.items())))
    # 4 生成条件
    print('## 4 生成条件(统一 EX)')
    for split in ('train', 'dev'):
        d = D[split]; ks = d['keys']; P = d['pool']
        acc = {n: 100 * np.mean([d['EX'][(n, k)] for k in ks]) for n in P}
        co = [np.mean([not d['EX'][(a, k)] and not d['EX'][(b, k)] for k in ks]) / max(np.mean([not d['EX'][(a, k)] for k in ks]), 1e-9)
              for i, a in enumerate(P) for b in P[i + 1:]]
        ncl = np.mean([len({d['SIG'][(n, k)] for n in P if d['SIG'][(n, k)] is not None}) for k in ks])
        cont = np.mean([len({d['SIG'][(n, k)] for n in P if d['SIG'][(n, k)] is not None}) >= 2 for k in ks])
        print(f'   {split}: 单链 ' + ' '.join(f'{n[:6]} {v:.1f}' for n, v in acc.items()) +
              f';平均同错率(条件) {100*np.mean(co):.1f}%;平均簇数 {ncl:.2f};争议轮 {100*cont:.1f}%;追问占比 {100*np.mean([k[1] > 0 for k in ks]):.1f}%')
    # 5 样例
    print('## 5 train 近平票 W 对样例(胜出错、挑战对)')
    rng = random.Random(1)
    for p in rng.sample([p for p in pt if p['t'] == 'W'], min(12, sum(p['t'] == 'W' for p in pt))):
        k = p['k']; print(f'   {k} 票 {p["wv"]}:{p["sv"]}\n      gold: {tr["META"][k]["gold"]}\n      胜出: {tr["SQ"][(p["w"], k)]}\n      挑战: {tr["SQ"][(p["s"], k)]}')


if __name__ == '__main__':
    main()
