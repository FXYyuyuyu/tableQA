#!/usr/bin/env python3
"""e337(零 GPU):用户 11-04 新思路"打破固定 7 链静态池"的离线检验。四划分,静态复刻选择(prune=False, use_route=False),
train 设计 → dev 确认。
  R1 路由子集(用户原方案):按可观察特征(轮次 / schema 表数 / 问句长度)分桶,每桶从 7 链中选 3–5 条子集(train 上选最优)。
  R2 一致即停(自适应算力):按 train 单链强度排序先跑 k 条,k 条执行结果一致即停,否则补满 7 条。
  R3 分歧扩池(难样本 → 更多推理策略):7 链胜簇票 ≤ τ 时加入储备链(e335 三范式)的票。
口径:QM/IM 为本地 TS 标签(dev 测试库;train 用 e278/e326 测试库标签),与正式栈数字有 ~0.2–1 的系统差,只比 Δ。
用法:sim.py <sparc|cosql> [R1|R2|R3|all]"""
import os, sys, json, pickle, itertools, random
from collections import Counter, defaultdict
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S
ds = sys.argv[1]; WHAT = sys.argv[2] if len(sys.argv) > 2 else 'all'
D = {sp: pickle.load(open(f'src/experiments/e337_dynamic_pool/pool_{ds}_{sp}.pkl', 'rb')) for sp in ('train', 'dev')}
RES = list(D['train'][0]['X'])
NT = {d['db_id']: len(d['table_names_original']) for d in json.load(open(f'data/{ds}/tables.json'))}


def pick(t, cands):
    return S.select(dict(t, cands=cands), prune=False, use_route=False)


def metr(T, ok):
    G = defaultdict(list)
    for t, o in zip(T, ok): G[t['did']].append(o)
    return 100 * sum(ok) / len(ok), 100 * sum(all(v) for v in G.values()) / len(G), G


def cmp(T, ok0, ok1):
    q0, i0, G0 = metr(T, ok0); q1, i1, G1 = metr(T, ok1)
    w = sum(b and not a for a, b in zip(ok0, ok1)); l = sum(a and not b for a, b in zip(ok0, ok1))
    dw = sum(all(G1[d]) and not all(G0[d]) for d in G0); dl = sum(all(G0[d]) and not all(G1[d]) for d in G0)
    return f'{q1:.2f}/{i1:.2f}(Δ {q1 - q0:+.2f}/{i1 - i0:+.2f};轮 {w}/{l},段 {dw}/{dl})'


def sig(c, db):
    e = S.exq(c['sql'], db) if c['sql'] else None
    return e['sig'] if e else None


BASE = {sp: [pick(t, t['cands'])['ok'] for t in T] for sp, T in D.items()}
for sp, T in D.items():
    q, im, _ = metr(T, BASE[sp])
    p7 = 100 * sum(any(c['ok'] for c in t['cands']) for t in T) / len(T)
    print(f'##### {ds} {sp} 7 链 QM/IM {q:.2f}/{im:.2f}  pass@7 {p7:.2f}  N={len(T)}', flush=True)

# ---------------- 特征(推理时可观察)
def feats(T):
    nt = [NT.get(t['db'], 0) for t in T]; ql = [len(t['q'].split()) for t in T]
    return nt, ql
ntr, qtr = feats(D['train'])
cut_nt = sorted(ntr)[len(ntr) // 3], sorted(ntr)[2 * len(ntr) // 3]
cut_ql = sorted(qtr)[len(qtr) // 3], sorted(qtr)[2 * len(qtr) // 3]
b3 = lambda x, c: 0 if x <= c[0] else (1 if x <= c[1] else 2)
FEAT = {
    '轮次': lambda t: min(int(t['tid']), 2),
    '轮次×表数': lambda t: (min(int(t['tid']), 2), b3(NT.get(t['db'], 0), cut_nt)),
    '轮次×表数×问长': lambda t: (min(int(t['tid']), 2), b3(NT.get(t['db'], 0), cut_nt), b3(len(t['q'].split()), cut_ql)),
}

if WHAT in ('R1', 'all'):
    print(f'\n=== R1 路由子集(每桶从 7 链选 3–5 条;表数切点 {cut_nt},问长切点 {cut_ql})', flush=True)
    SUBS = [s for k in (3, 4, 5) for s in itertools.combinations(range(7), k)]
    OK = {sp: {s: [pick(t, [t['cands'][j] for j in s])['ok'] for t in T] for s in SUBS} for sp, T in D.items()}
    for sp, T in D.items():
        best = max(SUBS, key=lambda s: sum(OK[sp][s]))
        avg = {k: sum(sum(OK[sp][s]) for s in SUBS if len(s) == k) / sum(1 for s in SUBS if len(s) == k) / len(T) * 100 for k in (3, 4, 5)}
        print(f'  {sp} 全局固定子集:最优 {best} {cmp(T, BASE[sp], OK[sp][best])};子集平均 QM 3/4/5 条 {avg[3]:.2f}/{avg[4]:.2f}/{avg[5]:.2f}', flush=True)
    for fn, f in FEAT.items():
        R = {}
        for sp in ('train', 'dev'):
            T = D[sp]; B = defaultdict(list)
            for i, t in enumerate(T): B[f(t)].append(i)
            R[sp] = {b: max(SUBS, key=lambda s: (sum(OK[sp][s][i] for i in I), len(s))) for b, I in B.items()}
        for sp in ('train', 'dev'):
            T = D[sp]
            use = {b: R['train'].get(b, tuple(range(7))) for b in set(map(f, T))}
            ok = [OK[sp][use[f(t)]][i] for i, t in enumerate(T)]
            calls = sum(len(use[f(t)]) for t in T) / len(T)
            cov = 100 * sum(any(t['cands'][j]['ok'] for j in use[f(t)]) for t in T) / len(T)
            line = f'  [{fn}] {len(use)} 桶 train 设计→{sp}:{cmp(T, BASE[sp], ok)} 平均链数 {calls:.2f} 覆盖 pass@ {cov:.2f}'
            if sp == 'dev':
                okc = [OK[sp][R['dev'][f(t)]][i] for i, t in enumerate(T)]
                line += f' | dev 作弊上界(dev 上选子集){cmp(T, BASE[sp], okc)}'
            print(line, flush=True)
        agree = sum(R['train'][b] == R['dev'].get(b) for b in R['train'])
        print(f'      两划分各桶最优子集相同 {agree}/{len(R["train"])};train 选择 ' + ' '.join(f'{b}:{"".join(map(str, s))}' for b, s in sorted(R['train'].items(), key=str)), flush=True)

if WHAT in ('R2', 'all'):
    print('\n=== R2 一致即停(先跑 k 条,执行结果全同即停,否则跑满 7 条)', flush=True)
    st = [sum(t['cands'][j]['ok'] for t in D['train']) for j in range(7)]
    order = sorted(range(7), key=lambda j: -st[j])
    print(f'  train 单链强度顺序 {order}', flush=True)
    for k in (2, 3, 4):
        for sp, T in D.items():
            ok = []; calls = 0; stop = 0; stop_ok = 0
            for i, t in enumerate(T):
                cs = [t['cands'][j] for j in order[:k]]; ss = [sig(c, t['db']) for c in cs]
                if ss[0] is not None and len(set(ss)) == 1:
                    o = pick(t, cs)['ok']; calls += k; stop += 1; stop_ok += o
                else:
                    o = BASE[sp][i]; calls += 7
                ok.append(o)
            print(f'  k={k} {sp}:{cmp(T, BASE[sp], ok)} 平均调用 {calls / len(T):.2f}/7(省 {100 * (1 - calls / 7 / len(T)):.0f}%);'
                  f'提前停 {100 * stop / len(T):.1f}% 轮,其正确率 {100 * stop_ok / max(1, stop):.1f}%', flush=True)

if WHAT in ('R3', 'all'):
    print(f'\n=== R3 分歧扩池(7 链胜簇票 ≤ τ 时加入储备链 {RES})', flush=True)
    def top(t):
        c = Counter(s for s in (sig(x, t['db']) for x in t['cands']) if s is not None)
        return max(c.values()) if c else 0
    TOP = {sp: [top(t) for t in T] for sp, T in D.items()}
    for sp, T in D.items():
        dist = Counter(TOP[sp]); acc = defaultdict(lambda: [0, 0, 0])
        for i, t in enumerate(T):
            a = acc[TOP[sp][i]]; a[0] += 1; a[1] += BASE[sp][i]; a[2] += any(c['ok'] for c in t['cands'])
        print(f'  {sp} 胜簇票分布(票: 轮数 数票对% pass@7%):' + ' | '.join(f'{v}: {a[0]} {100 * a[1] / a[0]:.0f} {100 * a[2] / a[0]:.0f}' for v, a in sorted(acc.items())), flush=True)
    SETS = [s for k in range(1, len(RES) + 1) for s in itertools.combinations(RES, k)]
    res = {}
    for sp, T in D.items():
        for tau in (2, 3, 4, 5, 7):
            for s in SETS:
                ok = [pick(t, t['cands'] + [dict(t['X'][m], slot=7 + j) for j, m in enumerate(s)])['ok'] if TOP[sp][i] <= tau else BASE[sp][i]
                      for i, t in enumerate(T)]
                q, im, _ = metr(T, ok); res[(sp, tau, s)] = (q, im, ok)
    q0 = {sp: metr(D[sp], BASE[sp])[:2] for sp in D}
    score = lambda sp, tau, s: (res[(sp, tau, s)][0] - q0[sp][0]) + (res[(sp, tau, s)][1] - q0[sp][1])
    for tau in (2, 3, 4, 5, 7):
        bs = max(SETS, key=lambda s: score('train', tau, s))
        fire = {sp: 100 * sum(v <= tau for v in TOP[sp]) / len(TOP[sp]) for sp in D}
        print(f'  τ={tau}(开火 train {fire["train"]:.0f}% / dev {fire["dev"]:.0f}%)train 最优 {"+".join(bs)}:'
              f'train {cmp(D["train"], BASE["train"], res[("train", tau, bs)][2])} → dev {cmp(D["dev"], BASE["dev"], res[("dev", tau, bs)][2])}', flush=True)
        allr = tuple(RES)
        print(f'        全部 5 条储备:train {cmp(D["train"], BASE["train"], res[("train", tau, allr)][2])} → dev {cmp(D["dev"], BASE["dev"], res[("dev", tau, allr)][2])}', flush=True)
        pos = sum(score('train', tau, s) > 0 and score('dev', tau, s) > 0 for s in SETS)
        print(f'        {len(SETS)} 个储备组合中 train 与 dev 都正(QM+IM)的:{pos}', flush=True)
    best_all = max(((tau, s) for tau in (2, 3, 4, 5, 7) for s in SETS), key=lambda k: score('train', *k))
    print(f'  全网格 train 最优 τ={best_all[0]} {"+".join(best_all[1])}:dev {cmp(D["dev"], BASE["dev"], res[("dev",) + best_all][2])}', flush=True)
