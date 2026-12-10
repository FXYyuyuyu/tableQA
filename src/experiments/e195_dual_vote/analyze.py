#!/usr/bin/env python3
"""e195 锚定投票 vs 独立投票(+ 增量共识对照),离线精确模拟。标签:train = e193 官方口径(删 DISTINCT);dev = 官方 TS。
A = 锚定池(e170 池原运行)胜出组;I = 独立池(e195_ind_* / e195d_ind_*)胜出组。只看追问轮(首轮两池相同)。
(1) A=I 与 A≠I 时锚定胜出的准确率;独立答案 = 锚定池其余链多数的比例(独立模式是否只是"收敛到多数")。
(2) 分歧拆分:锚定有争议、独立一致(继承的分歧)/ 独立仍有争议(本轮的分歧)/ 锚定一致。
(3) 规则(库 5 折 CV):M 合并 组分 = 锚定票 + μ×独立票;O 覆盖 A≠I 且锚定胜出票 ≤k 且独立胜出票 ≥m 时改选 I。候选 = 锚定 ∪ 独立输出。
(4) 增量共识对照(只用锚定池):e191 粗粒度变化签名 B(λ)、执行结果差分签名(本链本轮结果相对本链上一轮结果的增 / 删行)B(λ)。
用法:python analyze.py train   |   python analyze.py dev <规则> <参数...>"""
import json, os, random, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e191_change_select']
from upper import load
from diag import ORIG
from transform_probe import run, canon
import anatomy as A
import change_vote as CV

GATE_PREC = 71.0


def setup(split):
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    tag = 'e195' if split == 'train' else 'e195d'
    o = ORIG[split]
    runs = {n: f'{tag}_ind_{o["e057首轮池" if n == "O·e170槽" else n]}' for n in pool}
    IS = {}
    for n, r in runs.items():
        if not os.path.exists(f'src/runs/{r}/traces.jsonl'): continue      # 无独立运行(只做增量共识)时跳过
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
            if k in META: IS[(n, k)] = (t['pred_sql'] or '').strip()
    jobs = sorted({(IS[(n, k)], META[k]['db']) for n in pool for k in keys if (n, k) in IS})
    with ProcessPoolExecutor(max_workers=24) as ex: CAN = {a: (canon(x) if x is not None else None) for a, x in ex.map(run, jobs, chunksize=64)}
    ISIG = {(n, k): CAN.get((IS[(n, k)], META[k]['db'])) if (n, k) in IS else None for n in pool for k in keys}
    IFORM = {(n, k): float(A.E.SIGN @ A.E.form(IS.get((n, k), ''))) for n in pool for k in keys}
    if split == 'train':
        import labels as LB
        fn = 'src/experiments/e193_baserate/nd_labels_train.json'; ND = json.load(open(fn))
        miss = [r for r in runs.values() if f'{r}|{keys[0][0]}|{keys[0][1]}' not in ND]
        if miss: ND.update(LB.build('train', miss)); json.dump(ND, open(fn, 'w'))
        lab = lambda n, k: ND[f'{n}|{k[0]}|{k[1]}']
        ilab = lambda n, k: ND[f'{runs[n]}|{k[0]}|{k[1]}']
    else:
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        lab = lambda n, k: OK[(n, k)]
        ilab = lambda n, k: bool(CH[runs[n]]['ts'].get(str(t_of[k]), False)) if runs[n] in CH else False
    return dict(keys=keys, SIG=SIG, FORM=FORM, META=META, SQ=SQ, pool=pool, ISIG=ISIG, IFORM=IFORM, lab=lab, ilab=ilab)


def groups(P, S):
    g = defaultdict(list)
    for n in P:
        if S[n] is not None: g[S[n]].append(n)
    return g


def turn_view(d, k):
    P = d['pool']
    a = groups(P, {n: d['SIG'][(n, k)] for n in P}); i = groups(P, {n: d['ISIG'][(n, k)] for n in P})
    top = lambda g: max(g, key=lambda s: (len(g[s]), -min(P.index(n) for n in g[s]))) if g else None
    return a, i, top(a), top(i)


def ok_of(d, k, s, a, i):
    """组 s 的正确性:优先取锚定池成员(按写法先验选代表),否则取独立池成员。"""
    P = d['pool']
    if s in a:
        r = max(a[s], key=lambda n: (d['FORM'][(n, k)], -P.index(n))); return d['lab'](r, k)
    r = max(i[s], key=lambda n: (d['IFORM'][(n, k)], -P.index(n))); return d['ilab'](r, k)


def pick(d, k, rule, p):
    a, i, A_, I_ = turn_view(d, k)
    if not a: return None, a, i
    if k[1] == 0 or rule == 'base': return A_, a, i
    if rule == 'M':
        mu, = p; P = d['pool']
        cand = set(a) | set(i)
        return max(cand, key=lambda s: (len(a.get(s, [])) + mu * len(i.get(s, [])), len(a.get(s, [])),
                                          -min([P.index(n) for n in a.get(s, []) + i.get(s, [])]))), a, i
    kmax, m = p
    if I_ is not None and I_ != A_ and len(a[A_]) <= kmax and len(i[I_]) >= m: return I_, a, i
    return A_, a, i


def evaluate(d, ks, rule, p):
    w = l = 0; sel = {}
    for k in ks:
        s, a, i = pick(d, k, rule, p)
        if s is None: sel[k] = d['lab'](d['pool'][0], k); continue
        b, _, _ = pick(d, k, 'base', ())
        sel[k] = ok_of(d, k, s, a, i)
        if s != b:
            bo = ok_of(d, k, b, a, i); w += sel[k] and not bo; l += bo and not sel[k]
    return w, l, sel


GRID = [('M', (mu,)) for mu in (0.25, 0.5, 1.0, 2.0)] + [('O', (kmax, m)) for kmax in (3, 4, 5, 6) for m in (4, 5, 6, 7, 8)]


def main():
    split = sys.argv[1]; d = setup(split); keys = d['keys']; P = d['pool']
    uk = [k for k in keys if k[1] > 0]
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    # (1)
    c = Counter(); cv = Counter()
    for k in uk:
        a, i, A_, I_ = turn_view(d, k)
        if not a: continue
        t = 'A=I' if A_ == I_ else 'A≠I'
        c[(t, 'n')] += 1; c[(t, 'ok')] += ok_of(d, k, A_, a, i); c[(t, 'v')] += len(a[A_])
        if I_ is not None and A_ != I_: c['A≠I 时 I 对'] += ok_of(d, k, I_, a, i)
        for n in P:
            oth = Counter(d['SIG'][(m, k)] for m in P if m != n and d['SIG'][(m, k)] is not None)
            if d['ISIG'][(n, k)] is None or not oth: continue
            cv['n'] += 1; cv['独立=锚定其余多数'] += d['ISIG'][(n, k)] == oth.most_common(1)[0][0]
            cv['锚定=锚定其余多数'] += d['SIG'][(n, k)] == oth.most_common(1)[0][0]
    print(f'## {split}(1)追问 {len(uk)} 轮')
    for t in ('A=I', 'A≠I'):
        n = c[(t, 'n')]; print(f'   {t}: {n} 轮,锚定胜出准确率 {100*c[(t,"ok")]/max(n,1):.1f}%,锚定胜出平均票 {c[(t,"v")]/max(n,1):.2f}')
    print(f'   A≠I 时独立胜出准确率 {100*c["A≠I 时 I 对"]/max(c[("A≠I","n")],1):.1f}%;'
          f'链答案 = 锚定池其余链多数:锚定 {100*cv["锚定=锚定其余多数"]/cv["n"]:.1f}% / 独立 {100*cv["独立=锚定其余多数"]/cv["n"]:.1f}%')
    # (1b) 分层:按锚定胜出票数
    st = defaultdict(Counter)
    for k in uk:
        a, i, A_, I_ = turn_view(d, k)
        if not a: continue
        v = len(a[A_]); t = 'A=I' if A_ == I_ else 'A≠I'
        st[v][(t, 'n')] += 1; st[v][(t, 'ok')] += ok_of(d, k, A_, a, i)
        if t == 'A≠I' and I_ is not None: st[v]['Iok'] += ok_of(d, k, I_, a, i)
    print('   按锚定胜出票数:' + ' | '.join(f'{v}票 A=I {s[("A=I","n")]}轮 {100*s[("A=I","ok")]/max(s[("A=I","n")],1):.0f}% · A≠I {s[("A≠I","n")]}轮 A对 {100*s[("A≠I","ok")]/max(s[("A≠I","n")],1):.0f}% I对 {100*s["Iok"]/max(s[("A≠I","n")],1):.0f}%' for v, s in sorted(st.items())))
    # (2)
    c2 = Counter()
    for k in uk:
        a, i, A_, I_ = turn_view(d, k)
        if not a: continue
        oa = any(ok_of(d, k, s, a, i) for s in a); oi = any(ok_of(d, k, s, a, i) for s in i)
        t = '锚定一致' if len(a) == 1 else ('继承的分歧(独立一致)' if len(i) <= 1 else '本轮的分歧(独立仍分歧)')
        c2[(t, 'n')] += 1; c2[(t, 'ok')] += ok_of(d, k, A_, a, i); c2[(t, 'oa')] += oa; c2[(t, 'oi')] += oi
        c2[(t, 'Iok')] += (ok_of(d, k, I_, a, i) if I_ is not None else 0)
    print('## (2) 分歧拆分')
    for t in ('锚定一致', '继承的分歧(独立一致)', '本轮的分歧(独立仍分歧)'):
        n = c2[(t, 'n')]
        print(f'   {t:<16} {n:>4} 轮:锚定胜出对 {100*c2[(t,"ok")]/max(n,1):.1f}%,独立胜出对 {100*c2[(t,"Iok")]/max(n,1):.1f}%,锚定 oracle {100*c2[(t,"oa")]/max(n,1):.1f}%,独立 oracle {100*c2[(t,"oi")]/max(n,1):.1f}%')
    # (3)
    base = evaluate(d, keys, 'base', ())[2]
    q0 = 100 * np.mean(list(base.values())); i0 = 100 * np.mean([all(base[k] for k in ks) for ks in D.values()])
    print(f'## (3) 规则(基准 QM {q0:.2f} / IM {i0:.2f})')
    if split == 'train':
        for rule, p in GRID:
            w, l, sel = evaluate(d, keys, rule, p)
            q = 100 * np.mean(list(sel.values())); im = 100 * np.mean([all(sel[k] for k in ks) for ks in D.values()])
            print(f'   {rule}{p}: 改对 {w} / 改错 {l},精度 {100*w/max(w+l,1):.0f}%;QM {q-q0:+.2f} IM {im-i0:+.2f}')
        dbs = sorted({d['META'][k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: x % 5 for x, db in enumerate(dbs)}
        W = L = 0; picks = []
        for f in range(5):
            tr = [k for k in keys if fold[d['META'][k]['db']] != f]; te = [k for k in keys if fold[d['META'][k]['db']] == f]
            def sc(rp):
                w, l, _ = evaluate(d, tr, *rp); return (w - l if w >= GATE_PREC / (100 - GATE_PREC) * l else -99, -(w + l))
            best = max(GRID, key=sc); w, l, _ = evaluate(d, te, *best); W += w; L += l; picks.append(best)
        print(f'   库 5 折 CV(选参要求精度 ≥{GATE_PREC:.0f}%):改对 {W} / 改错 {L},净 {W-L:+d},精度 {100*W/max(W+L,1):.0f}%;各折 {picks}')
    else:
        rule = sys.argv[2]; p = tuple(float(x) if '.' in x else int(x) for x in sys.argv[3:])
        w, l, sel = evaluate(d, keys, rule, p)
        q = 100 * np.mean(list(sel.values())); im = 100 * np.mean([all(sel[k] for k in ks) for ks in D.values()])
        print(f'   dev {rule}{p}: 改对 {w} / 改错 {l};QM {q-q0:+.2f} IM {im-i0:+.2f}')
    # (4) 增量共识对照(只用锚定池)
    print('## (4) 增量共识对照(只用锚定池,顺序模拟)')
    rows = {}
    for n in P:
        for k in keys:
            rows[(n, k)] = set(d['SIG'][(n, k)]) if d['SIG'][(n, k)] is not None else None
    def exec_sig(n, k):
        if k[1] == 0: return None
        cur, prev = rows[(n, k)], rows[(n, (k[0], k[1] - 1))]
        if cur is None or prev is None: return None
        return (frozenset(cur - prev), frozenset(prev - cur))
    os.environ['COARSE'] = '1'; CV.COARSE = True
    ast_sig = lambda n, k: CV.change_sig(d['SQ'][(n, (k[0], k[1] - 1))], d['SQ'][(n, k)]) if k[1] > 0 else None
    for name, fsig in (('AST 粗粒度', ast_sig), ('执行结果差分', exec_sig)):
        CS = {(n, k): fsig(n, k) for n in P for k in keys}
        span = Counter()
        for k in uk:
            hist = defaultdict(set)
            for n in P:
                if CS[(n, k)] is not None: hist[CS[(n, k)]].add(d['SIG'][(n, (k[0], k[1] - 1))])
            span['签名'] += len(hist); span['跨历史'] += sum(len(h) > 1 for h in hist.values())
        for lam in (1.0, 2.0):
            sel = {}; w = l = 0
            for dd, ks in D.items():
                prev = None
                for k in sorted(ks, key=lambda x: x[1]):
                    a, i, A_, _ = turn_view(d, k)
                    if not a: sel[k] = d['lab'](P[0], k); prev = None; continue
                    s = A_
                    if k[1] > 0 and prev is not None:
                        H = [n for n in P if d['SIG'][(n, (k[0], k[1] - 1))] == prev]
                        cnt = Counter(CS[(n, k)] for n in P if CS[(n, k)] is not None)
                        sc = {g: len(m) + lam * max([cnt.get(CS[(n, k)], 0) for n in m if n in H and CS[(n, k)] is not None] or [0]) for g, m in a.items()}
                        s = max(a, key=lambda g: (sc[g], len(a[g]), -min(P.index(n) for n in a[g])))
                    sel[k] = ok_of(d, k, s, a, i)
                    if s != A_:
                        bo = ok_of(d, k, A_, a, i); w += sel[k] and not bo; l += bo and not sel[k]
                    prev = s
            q = 100 * np.mean(list(sel.values())); im = 100 * np.mean([all(sel[k] for k in ks) for ks in D.values()])
            print(f'   {name} λ={lam}: 改对 {w} / 改错 {l},精度 {100*w/max(w+l,1):.0f}%;QM {q-q0:+.2f} IM {im-i0:+.2f};签名跨不同历史 {span["跨历史"]}/{span["签名"]}')


if __name__ == '__main__':
    main()
