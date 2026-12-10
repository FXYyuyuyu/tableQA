#!/usr/bin/env python3
"""按未收割空间分类细化投票(免训练):M1 小池 / M2 元组级共识 S_maj / M3 探针细化等价 / M4 路线先验加权。

预注册门见 README(基准 = 「旧池 6·锚 r8b」的数票)。凡带超参或需在 dev 上挑选的机制,一律以按对话二折
交叉验证为准:在一折上挑变体 / 子集 / 权重,到另一折上评估,两折拼回完整 1203 轮后与基准逐轮配对比较。
每个机制族都包含"不改(数票)"这一变体,交叉验证可以选择不用。
"""
import itertools, json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (NT, DB, SQL, TS, SIG, COL, FRM, DLG, OLD, OLD8B, P16, FAMILY_AG, LABEL, HERE, ORIG,
                    PROBE_KINDS, probe_path, clusters, rep, pick, ok_of, im_of, compare, run_sql, rsig,
                    align_sets)

POOLS = {'旧池 6': OLD, '旧池 6·锚 r8b': OLD8B, '全部 16(8→8b)': P16}
BASE = '旧池 6·锚 r8b'
FOLD = DLG % 2
ROUTES = sorted(set(OLD) | set(OLD8B) | set(P16))
BASE_OK = {p: ok_of(r) for p, r in POOLS.items()}
PSIG = {}
REPORT = {}


# ================================================================== 机制
def m_base(runs):
    return lambda t: pick(runs, t)[0]


def m_smaj(runs, mode, lam):
    """簇分 = 票数 + λ·Σ_其他簇(元组重叠 × 对方票数)。
    jac:Jaccard;self:本答案元组被对方佐证的比例;other:对方元组被本答案覆盖的比例。"""
    def f(t):
        g = clusters(runs, t)
        if len(g) < 2:
            return pick(runs, t)[0]
        reps = {s: rep(runs, t, m) for s, m in g.items()}
        res = {s: run_sql(ORIG(DB[t]), SQL[runs[reps[s]]][t]) for s in g}

        def support(s):
            tot = 0.0
            for s2, m2 in g.items():
                if s2 == s:
                    continue
                a = align_sets(res[s], res[s2])
                if a is None:
                    continue
                A, B = a
                if mode == 'jac':
                    v = len(A & B) / len(A | B) if (A or B) else 1.0
                elif mode == 'self':
                    v = len(A & B) / len(A) if A else 0.0
                else:
                    v = len(A & B) / len(B) if B else 0.0
                tot += v * len(m2)
            return tot
        sc = {s: len(g[s]) + lam * support(s) for s in g}
        return reps[max(g, key=lambda s: (sc[s], -min(g[s])))]
    return f


def psig_fn(kinds):
    idx = [PROBE_KINDS.index(k) for k in kinds]

    def f(r, t):
        s = SIG[r][t]
        if s is None:
            return None
        p = PSIG[t].get(r)
        return (s,) if p is None else (s,) + tuple(p[i] for i in idx)
    return f


def m_probe_all(runs, kinds):
    sf = psig_fn(kinds)
    return lambda t: pick(runs, t, sigf=sf)[0]


def m_probe_win(runs, kinds):
    """只拆胜出簇:若其成员在探针上不一致,以最大子簇票数重新与其他簇比较。"""
    sf = psig_fn(kinds)

    def f(t):
        k, best, g = pick(runs, t)
        if not g or len(g[best]) < 2:
            return k
        sub = defaultdict(list)
        for i in g[best]:
            sub[sf(runs[i], t)].append(i)
        if len(sub) == 1:
            return k
        big = max(sub.values(), key=lambda m: (len(m), -min(m)))
        sc = {s: (len(big) if s == best else len(g[s])) for s in g}
        nb = max(g, key=lambda s: (sc[s], -min(g[s])))
        return rep(runs, t, big if nb == best else g[nb])
    return f


def _weights(mask, kind):
    out = {}
    for r in ROUTES:
        a = min(max(float(TS[r][mask].mean()), 1e-3), 1 - 1e-3)
        out[r] = a if kind == 'acc' else float(np.log(a / (1 - a)))
    return out


W = {kind: {f: _weights(FOLD != f, kind) for f in (0, 1)} for kind in ('acc', 'logit')}   # 交叉拟合


def m_prior(runs, kind, tie_only):
    def f(t):
        w = W[kind][FOLD[t]]
        g = clusters(runs, t)
        if not g:
            return 0
        if tie_only:
            key = lambda s: (len(g[s]), sum(w[runs[i]] for i in g[s]), -min(g[s]))
        else:
            key = lambda s: (sum(w[runs[i]] for i in g[s]), -min(g[s]))
        return rep(runs, t, g[max(g, key=key)])
    return f


# ================================================================== 评估工具
def cv_assemble(oks_by_variant):
    cv = np.zeros(NT, bool); chosen = {}
    for f in (0, 1):
        tr, te = FOLD != f, FOLD == f
        best = max(oks_by_variant, key=lambda n: oks_by_variant[n][tr].mean())
        chosen[f] = best
        cv[te] = oks_by_variant[best][te]
    return cv, chosen


def gate_line(name, rows):
    b = rows[BASE]
    g1 = b['delta'] >= 0.5 and b['p'] >= 90
    g3 = b['prec'] > 50
    g4 = all(rows[p]['delta'] >= 0 for p in rows if p != BASE)
    verdict = 'PASS' if (g1 and g3 and g4) else 'FAIL'
    print(f'  ▶ {name}:G1(Δ≥+0.50 且 P≥90%) {"✓" if g1 else "✗"} | G3(精度>50%) {"✓" if g3 else "✗"} '
          f'| G4(其余池 Δ≥0) {"✓" if g4 else "✗"} ⇒ **{verdict}**')
    return verdict


def run_family(fname, makers):
    print(f'\n{"="*110}\n【{fname}】全量(dev 上直接看,乐观,仅作包络)')
    oks = {p: {} for p in POOLS}
    for vname, mk in makers.items():
        for p, runs in POOLS.items():
            oks[p][vname] = ok_of(runs, mk(runs))
        b = compare(oks[BASE][vname], BASE_OK[BASE])
        print(f'  {vname:<30}' + ''.join(f'{p} {100*oks[p][vname].mean():6.2f}({100*(oks[p][vname].mean()-BASE_OK[p].mean()):+.2f})  '
                                          for p in POOLS) + f'| 基准池 赢/输 {b["win"]}/{b["loss"]}')
    print('  —— 二折交叉验证(在一折上挑变体,到另一折上评估)——')
    rows = {}
    for p in POOLS:
        cv, ch = cv_assemble(oks[p])
        rows[p] = dict(compare(cv, BASE_OK[p]), qm=100 * cv.mean(), im=im_of(cv), chosen=ch)
        r = rows[p]
        print(f'  {p:<18} 交叉验证 {r["qm"]:.2f}(基准 {100*BASE_OK[p].mean():.2f})Δ {r["delta"]:+.2f} | 赢/输 {r["win"]}/{r["loss"]} '
              f'精度 {r["prec"]:.0f}% | 95%CI [{r["lo"]:+.2f},{r["hi"]:+.2f}] P(Δ>0) {r["p"]:.0f}% | 两折所选:{ch[0]} / {ch[1]}')
    REPORT[fname] = dict(rows=rows, verdict=gate_line(fname, rows),
                         full={p: {v: 100 * float(o.mean()) for v, o in oks[p].items()} for p in POOLS})


# ================================================================== M1 小池
U = P16
SIDL, CIDL, FRL, TSL = [], [], [], []
for _t in range(NT):
    _sm, _cm = {}, {}
    _s, _c, _f, _ts = [], [], [], []
    for _r in U:
        _sg = SIG[_r][_t]; _cl = COL[_r][_t]
        _s.append(_sm.setdefault(_sg, len(_sm)) if _sg is not None else -1)
        _c.append(_cm.setdefault(_cl, len(_cm)) if _cl is not None else -1)
        _f.append(FRM[_r][_t]); _ts.append(bool(TS[_r][_t]))
    SIDL.append(_s); CIDL.append(_c); FRL.append(_f); TSL.append(_ts)
FOLDL = FOLD.tolist()


def sub_counts(sub):
    """与 common.pick 等价的快速实现(子集按 U 中顺序,位置即优先序),返回两折各自答对轮数。"""
    c = [0, 0]
    for t in range(NT):
        sid = SIDL[t]; g = {}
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
                cid = CIDL[t]
                lv = [u for u in mem if cid[u] >= 0]
                if len(lv) >= 2:
                    cc = Counter(cid[u] for u in lv)
                    top = max(cc.items(), key=lambda kv: kv[1])[0]
                    lv = [u for u in lv if cid[u] == top] or mem
                else:
                    lv = mem
                fr = FRL[t]
                k = max(lv, key=lambda u: (fr[u], -u))
        if TSL[t][k]:
            c[FOLDL[t]] += 1
    return sub, c[0], c[1]


def rule_pool(tr, k):
    acc = {r: float(TS[r][tr].mean()) for r in U}
    anchor = max(U, key=lambda r: acc[r])

    def agr(a, b):
        return (~TS[a] & ~TS[b] & tr).sum() / max(((~TS[a] | ~TS[b]) & tr).sum(), 1)
    fam = float(np.mean([agr(a, b) for a, b in itertools.combinations(FAMILY_AG, 2)]))
    cand = sorted([r for r in U if r != anchor and agr(r, anchor) < fam], key=lambda r: -acc[r])
    return [anchor] + cand[:k - 1], fam


def small_pool():
    print(f'\n{"="*110}\n【M1 小池】从 16 条(8→8b)中挑 3~6 条')
    full_sub = tuple(range(len(U)))
    _, a0, a1 = sub_counts(full_sub)
    assert a0 + a1 == int(BASE_OK['全部 16(8→8b)'].sum()), '快速选择实现与 common.pick 不一致'
    n0, n1 = int((FOLD == 0).sum()), int((FOLD == 1).sum())
    subs = [s for k in (3, 4, 5, 6) for s in itertools.combinations(range(len(U)), k)]
    print(f'  穷举 {len(subs)} 个子集 …', flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        cnt = {s: (c0, c1) for s, c0, c1 in ex.map(sub_counts, subs, chunksize=64)}
    top = sorted(cnt, key=lambda s: -(cnt[s][0] + cnt[s][1]))[:5]
    print('  全量最优前 5(dev 上直接挑,乐观):')
    for s in top:
        print(f'    {100*sum(cnt[s])/NT:.2f}  ' + ' / '.join(LABEL[U[u]] for u in s))

    rows_all = {}
    for tag, ks in (('k=4', (4,)), ('k=5', (5,)), ('k=6', (6,)), ('k=3~6 任选', (3, 4, 5, 6))):
        cand = [s for s in subs if len(s) in ks]
        cv = np.zeros(NT, bool); picked = {}
        for f in (0, 1):
            tr_idx = 1 - f
            best = max(cand, key=lambda s: cnt[s][tr_idx] / (n1 if tr_idx else n0))
            picked[f] = [U[u] for u in best]
            cv[FOLD == f] = ok_of(picked[f])[FOLD == f]
        rows = {p: dict(compare(cv, BASE_OK[p]), qm=100 * cv.mean(), im=im_of(cv)) for p in POOLS}
        r = rows[BASE]
        print(f'  穷举·{tag:<9} 交叉验证 {r["qm"]:.2f} IM {r["im"]:.2f} | vs 基准 Δ {r["delta"]:+.2f} 赢/输 {r["win"]}/{r["loss"]} '
              f'[{r["lo"]:+.2f},{r["hi"]:+.2f}] P {r["p"]:.0f}% | vs 旧池 {rows["旧池 6"]["delta"]:+.2f} | vs 全部16 {rows["全部 16(8→8b)"]["delta"]:+.2f}')
        print(f'      折0上评估所用:{" / ".join(LABEL[x] for x in picked[0])}')
        print(f'      折1上评估所用:{" / ".join(LABEL[x] for x in picked[1])}')
        rows_all[f'穷举·{tag}'] = dict(rows=rows, verdict=gate_line(f'M1 小池·穷举·{tag}', rows),
                                     picked={str(f): v for f, v in picked.items()})

    for k in (3, 4, 5, 6):
        cv = np.zeros(NT, bool); picked = {}
        for f in (0, 1):
            pool, fam = rule_pool(FOLD != f, k)
            picked[f] = pool
            cv[FOLD == f] = ok_of(pool)[FOLD == f]
        rows = {p: dict(compare(cv, BASE_OK[p]), qm=100 * cv.mean(), im=im_of(cv)) for p in POOLS}
        r = rows[BASE]
        print(f'  规则式·k={k}   交叉验证 {r["qm"]:.2f} IM {r["im"]:.2f} | vs 基准 Δ {r["delta"]:+.2f} 赢/输 {r["win"]}/{r["loss"]} '
              f'[{r["lo"]:+.2f},{r["hi"]:+.2f}] P {r["p"]:.0f}% | vs 旧池 {rows["旧池 6"]["delta"]:+.2f} | vs 全部16 {rows["全部 16(8→8b)"]["delta"]:+.2f}')
        print(f'      折0:{" / ".join(LABEL[x] for x in picked[0])}  |  折1:{" / ".join(LABEL[x] for x in picked[1])}')
        rows_all[f'规则式·k={k}'] = dict(rows=rows, verdict=gate_line(f'M1 小池·规则式·k={k}', rows),
                                       picked={str(f): v for f, v in picked.items()})
    REPORT['M1 小池'] = rows_all


# ================================================================== 主流程
def probe_work(t):
    db = DB[t]
    return t, {r: (None if SIG[r][t] is None else
                   tuple(rsig(run_sql(probe_path(kd, db), SQL[r][t])) for kd in PROBE_KINDS)) for r in ROUTES}


if __name__ == '__main__':
    missing = [(k, d) for d in sorted(set(DB)) for k in PROBE_KINDS if not os.path.exists(probe_path(k, d))]
    if missing:
        sys.exit(f'探针库缺失 {len(missing)} 个,先运行 probe_db.py')
    print('基准(数票):' + ' | '.join(f'{p} {100*o.mean():.2f}(IM {im_of(o):.2f})' for p, o in BASE_OK.items()), flush=True)

    small_pool()

    run_family('M2 元组级共识 S_maj', dict(
        [('不改(数票)', m_base)] +
        [(f'{mode}·λ={lam}', (lambda mode, lam: lambda runs: m_smaj(runs, mode, lam))(mode, lam))
         for mode in ('jac', 'self', 'other') for lam in (0.25, 0.5, 1.0)]))

    print('\n计算探针签名 …', flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        for t, d in ex.map(probe_work, range(NT), chunksize=8):
            PSIG[t] = d
    KSETS = {'四种': PROBE_KINDS, '行复制': ('dup',), '切片': ('half0', 'half1'), '逆序': ('rev',)}
    fam = [('不改(数票)', m_base)]
    for kn, ks in KSETS.items():
        fam.append((f'全部细化·{kn}', (lambda ks: lambda runs: m_probe_all(runs, ks))(ks)))
        fam.append((f'只拆胜出簇·{kn}', (lambda ks: lambda runs: m_probe_win(runs, ks))(ks)))
    run_family('M3 探针细化等价', dict(fam))

    run_family('M4 路线先验加权(权重交叉拟合)', {
        '不改(数票)': m_base,
        '加权计票·准确率': lambda runs: m_prior(runs, 'acc', False),
        '加权计票·对数几率': lambda runs: m_prior(runs, 'logit', False),
        '票数优先·平局比准确率': lambda runs: m_prior(runs, 'acc', True),
        '票数优先·平局比对数几率': lambda runs: m_prior(runs, 'logit', True)})

    # ---- 探索性组合(不记 PASS/FAIL)----
    sf = psig_fn(PROBE_KINDS)
    print(f'\n{"="*110}\n【探索性组合】四种探针全部细化 + 平局比交叉拟合准确率')
    for p, runs in POOLS.items():
        def picker(t, runs=runs):
            w = W['acc'][FOLD[t]]
            return pick(runs, t, sigf=sf, score=lambda s, mem: (len(mem), sum(w[runs[i]] for i in mem)))[0]
        ok = ok_of(runs, picker); c = compare(ok, BASE_OK[p])
        print(f'  {p:<18} {100*ok.mean():.2f} Δ {c["delta"]:+.2f} 赢/输 {c["win"]}/{c["loss"]} [{c["lo"]:+.2f},{c["hi"]:+.2f}] P {c["p"]:.0f}%')

    print(f'\n{"="*110}\n【预注册门汇总】(基准 = {BASE})')
    for name, rep_ in REPORT.items():
        if 'verdict' in rep_:
            print(f'  {name:<34} {rep_["verdict"]}')
        else:
            for sub, r in rep_.items():
                print(f'  {name}·{sub:<26} {r["verdict"]}')
    json.dump(REPORT, open(os.path.join(HERE, 'vote_refine.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print('写出', os.path.join(HERE, 'vote_refine.json'))
