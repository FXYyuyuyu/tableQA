#!/usr/bin/env python3
"""M1 小池 PASS 的稳健性检查(不改预注册门、不改判定,只检查结论是否依赖那一次折划分)。

预注册门用的是"按对话 id 奇偶"的一次二折划分,且要从 14756 个子集里挑。这里:
  1. 20 次随机二折 + 10 次随机五折(均按对话划分),看交叉验证提升的分布
  2. 从候选里去掉 r8b(它是在 e103 看到结果后才加入的)再做一遍
  3. 入选路线的频率与推理模式构成(展开 / 不展开),解释挑出来的组合为什么有效
  4. 描述性:几个稳定组合在全量 dev 上的成绩(dev 上挑选,乐观)
"""
import itertools, json, os, sys
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vote_refine as V
from common import NT, DLG, LABEL, HERE, ok_of, compare, im_of

U = V.U
THINK = {'r1', 'r2', 'r3', 'r4', 'r5', 'e057', 'e020', 'e043', 'r7', 'r8b', 'r9'}   # 生成步展开推理
BASE_OK = V.BASE_OK[V.BASE]


def sub_ok(sub):
    """与 vote_refine.sub_counts 同一逻辑,但返回逐轮正确性(打包成位)。"""
    ok = np.zeros(NT, bool)
    for t in range(NT):
        sid = V.SIDL[t]; g = {}
        for u in sub:
            s = sid[u]
            if s >= 0:
                g.setdefault(s, []).append(u)
        if not g:
            k = sub[0]
        else:
            best = max(g, key=lambda s: (len(g[s]), -g[s][0]))
            mem = g[best]
            if len(mem) < 2:
                k = mem[0]
            else:
                cid = V.CIDL[t]
                lv = [u for u in mem if cid[u] >= 0]
                if len(lv) >= 2:
                    cc = Counter(cid[u] for u in lv)
                    top = max(cc.items(), key=lambda kv: kv[1])[0]
                    lv = [u for u in lv if cid[u] == top] or mem
                else:
                    lv = mem
                fr = V.FRL[t]
                k = max(lv, key=lambda u: (fr[u], -u))
        ok[t] = V.TSL[t][k]
    return np.packbits(ok)


UD = np.unique(DLG)
DPOS = {d: i for i, d in enumerate(UD)}
DIDX = np.array([DPOS[d] for d in DLG])


def fast_boot(a, b, B=2000, seed=0):
    diff = a.astype(int) - b.astype(int)
    dsum = np.bincount(DIDX, weights=diff, minlength=len(UD)); dn = np.bincount(DIDX, minlength=len(UD))
    idx = np.random.RandomState(seed).randint(0, len(UD), (B, len(UD)))
    o = 100 * dsum[idx].sum(1) / dn[idx].sum(1)
    return float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5)), float(100 * (o > 0).mean())


def cv_once(M, cand_idx, fold):
    cv = np.zeros(NT, bool); picks = []
    sub_M = M[cand_idx]
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        b = cand_idx[int(np.argmax(sub_M[:, tr].sum(1)))]
        cv[te] = M[b, te]; picks.append(b)
    return cv, picks


if __name__ == '__main__':
    subs = [s for k in (3, 4, 5, 6) for s in itertools.combinations(range(len(U)), k)]
    print(f'计算 {len(subs)} 个子集的逐轮正确性 …', flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        M = np.stack([np.unpackbits(b)[:NT].astype(bool) for b in ex.map(sub_ok, subs, chunksize=64)])
    klen = np.array([len(s) for s in subs])
    r8b = U.index('r8b')
    has8b = np.array([r8b in s for s in subs])

    # 复现预注册那次划分(对话 id 奇偶)
    cv, _ = cv_once(M, np.where(klen == 6)[0], V.FOLD)
    print(f'复现:奇偶二折·k=6 交叉验证 {100*cv.mean():.2f}(vote_refine 记录 77.64)')

    OUT = {}
    rng = np.random.RandomState(2026)
    for tag, cand in (('k=5', klen == 5), ('k=6', klen == 6), ('k=3~6', klen >= 3),
                      ('k=6·不含 r8b', (klen == 6) & ~has8b), ('k=3~6·不含 r8b', ~has8b)):
        ci_ = np.where(cand)[0]
        for scheme, nfold, reps in (('随机二折', 2, 20), ('随机五折', 5, 10)):
            ds, ps, picks = [], [], Counter()
            for r in range(reps):
                perm = rng.permutation(len(UD))
                fold = (perm % nfold)[DIDX]
                cvv, pk = cv_once(M, ci_, fold)
                ds.append(100 * (cvv.mean() - BASE_OK.mean()))
                ps.append(fast_boot(cvv, BASE_OK, seed=r)[2])
                for b in pk:
                    for u in subs[b]:
                        picks[U[u]] += 1
            ds = np.array(ds); ps = np.array(ps); npk = reps * nfold
            print(f'  {tag:<16}{scheme} ×{reps}:Δ 均值 {ds.mean():+.2f}(标准差 {ds.std():.2f},最小 {ds.min():+.2f},最大 {ds.max():+.2f})'
                  f' | Δ>0 {100*(ds > 0).mean():.0f}% | Δ≥+0.5 {100*(ds >= .5).mean():.0f}% | 自助 P≥90% {100*(ps >= 90).mean():.0f}%')
            top = picks.most_common(8)
            print('      入选频率:' + ' / '.join(f'{LABEL[r]} {100*c/npk:.0f}%' for r, c in top))
            OUT[f'{tag}·{scheme}'] = dict(delta_mean=float(ds.mean()), delta_std=float(ds.std()),
                                          delta_min=float(ds.min()), pos=float((ds > 0).mean()),
                                          ge05=float((ds >= .5).mean()), p90=float((ps >= 90).mean()),
                                          freq={r: c / npk for r, c in picks.items()})

    # 全量 dev 最优前 50 个 6 条子集的推理模式构成
    top50 = np.argsort(-M[klen == 6].sum(1))[:50]
    idx6 = np.where(klen == 6)[0][top50]
    comp = Counter(sum(U[u] in THINK for u in subs[b]) for b in idx6)
    print('\n全量最优前 50 个 6 条池中"展开推理路线条数"分布:' + ' / '.join(f'{k} 条展开:{v}' for k, v in sorted(comp.items())))
    allc = Counter(sum(U[u] in THINK for u in subs[b]) for b in np.where(klen == 6)[0])
    print('全部 8008 个 6 条池的分布(对照):' + ' / '.join(f'{k}:{v}' for k, v in sorted(allc.items())))
    mean_by = {k: 100 * float(M[[b for b in np.where(klen == 6)[0] if sum(U[u] in THINK for u in subs[b]) == k]].mean())
               for k in sorted(allc)}
    print('按展开推理条数分组的 6 条池平均成绩:' + ' / '.join(f'{k} 条:{v:.2f}' for k, v in mean_by.items()))

    print('\n描述性(全量 dev,组合是在 dev 上挑的,乐观):')
    for name, pool in (('稳定核心 5 条', ['r6', 'e057', 'e007', 'r8b', 'r11']),
                       ('核心 + 展开·仅问句', ['r6', 'e057', 'e007', 'e043', 'r8b', 'r11']),
                       ('核心 + 锚定执行反馈', ['r6', 'e057', 'e007', 'r7', 'r8b', 'r11']),
                       ('核心中 r8b→r1', ['r6', 'e057', 'e007', 'r1', 'r11'])):
        ordered = [r for r in U if r in pool]
        ok = ok_of(ordered); c = compare(ok, BASE_OK)
        print(f'  {name:<16} {100*ok.mean():.2f} IM {im_of(ok):.2f} | vs 基准 Δ {c["delta"]:+.2f} 赢/输 {c["win"]}/{c["loss"]} '
              f'[{c["lo"]:+.2f},{c["hi"]:+.2f}] P {c["p"]:.0f}% | ' + ' / '.join(LABEL[r] for r in ordered))
        OUT[f'描述·{name}'] = dict(qm=100 * float(ok.mean()), im=im_of(ok), **c)
    json.dump(OUT, open(os.path.join(HERE, 'pool_cv_robust.json'), 'w'), ensure_ascii=False, indent=1)
    print('\n写出', os.path.join(HERE, 'pool_cv_robust.json'))
