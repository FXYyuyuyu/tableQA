#!/usr/bin/env python3
"""e166:候选 × 问题类型 交互的正式检验(零模型调用)。

问题:CHASE-SQL 式叙述"不同问题类型适合不同候选"在统计上需要的是 **候选×类型交互项**,
而不是"某候选在某类上最高"。本脚本在 train 镜像(1233 轮)与 dev(1203 轮)上、8 条部署候选上检验它。

模型:条件 logit,以"轮"为层(stratum)。每轮 8 条候选中答对 k 条(0<k<8 的轮才有信息),
  P(答对集合 = S | k) = exp(Σ_{i∈S} η_i) / e_k(exp η),e_k 为初等对称多项式。
  - 以轮为层 ⇒ 轮本身难度、以及类型主效应(它是轮级变量)被完全消去,只剩"同一轮内哪条候选更可能对"。
  - 主模型:η_i = β_c(候选效应,全体共用);交互模型:η_i = β_{c,g}(每个类型 g 各一套)。
  - 交互模型对数似然 = 各类型组分别拟合主模型之和;LR = 2(ll_交互 − ll_主),df = 7(G−1)。
  - 置换检验:在有信息的轮之间打乱类型标签(每轮 8 条候选的对错向量整体随轮移动)。
    零假设"候选的相对优劣不随类型变"下,类型标签对轮内模式可交换 ⇒ 置换 p 精确有效,不依赖渐近 χ²。
另报:
  (b) 跨划分复现:交互偏差 δ_{c,g} = β_{c,g} − β_c 在 train/dev 之间的相关;对照主效应 β_c 的跨划分相关。
  (c) 样本外路由:在一个划分上为每类选最强候选,搬到另一划分,对比"该划分最强单链(事前在另一划分选定)"与简化数票。
类型维度:gold 难度 / 深度 / 问句表面特征(推理时可得,逐项二分) / gold 承接关系(仅分析) / 深度×是否含特征词(可观察组合)。
正确性口径与 e149 相同:dev = 官方 test-suite 标签;train = 原库上官方 result_eq(含 R1/R2 修复后的 SQL)。
"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize
from scipy.stats import chi2, pearsonr, spearmanr
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A                                   # 复用 e149:候选映射 / 加载 / 执行 / 官方判对
from eval.process_sql import get_sql
import sqlglot
from sqlglot import exp

NM = A.NM; C = len(NM)
NPERM = int(os.environ.get('NPERM', 2000))
MIN_INFO = 25                                          # 组内有信息的轮少于此数则并入"其他"/丢弃
RNG = np.random.default_rng(166)


# ---------------------------------------------------------------- 数据
def hardness(gold, db):
    try: return A.EVA.eval_hardness(get_sql(A.schema(db), gold))
    except Exception: return 'unk'


def rel(p, c):
    """e146 同款 gold 承接关系(仅分析用)。"""
    try: a, b = sqlglot.parse_one(p, read='sqlite'), sqlglot.parse_one(c, read='sqlite')
    except Exception: return '无法解析'
    ta = {x.name.lower() for x in a.find_all(exp.Table)}; tb = {x.name.lower() for x in b.find_all(exp.Table)}
    if ta != tb: return '换表/新话题'
    f = lambda z: frozenset(x.sql().lower() for x in (z.args['where'].this.flatten() if z.args.get('where') and isinstance(z.args['where'].this, exp.And) else ([z.args['where'].this] if z.args.get('where') else [])))
    sa = tuple(sorted(e.sql().lower() for e in (a.args.get('expressions') or []))); sb = tuple(sorted(e.sql().lower() for e in (b.args.get('expressions') or [])))
    if sa == sb and f(a) < f(b): return '加条件'
    if sa == sb and f(a) != f(b): return '换/去条件'
    if f(a) == f(b) and sa != sb: return '换投影'
    if bool(b.args.get('order')) != bool(a.args.get('order')) or bool(b.args.get('group')) != bool(a.args.get('group')): return '加排序/分组'
    return '多处同时改'


FEATS = {'否定': r"\b(not|never|without|except|no)\b",
         '最高级': r'\b(most|least|highest|lowest|largest|smallest|max|min|top|best|oldest|youngest)\b',
         '计数': r'\bhow many\b|\bnumber of\b|\bcount\b',
         '指代': r'\b(them|those|these|they|their|its|it|that one|this one|which one)\b',
         '平均/求和': r'\b(average|avg|sum|total)\b'}


def sig_of(rows, ncol_hint=None):
    if rows is None: return None
    return (tuple(sorted(rows, key=repr)), len(rows[0]) if rows else 0)


def build(split):
    keys, META, SQL, TSL = A.load(split)
    if split == 'train':
        Q = {}
        for l in open(f'src/runs/{A.TRAIN[NM[0]]}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); Q[(str(t['dialog_id']), int(t['turn_id']))] = t['question']
    else:
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
        Q = {(str(r['dialog_id']), int(r['turn_id'])): r['question'] for r in R}
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(A.sj, jobs, chunksize=64))
    if TSL is not None: OK = TSL
    else: OK = {(n, k): A.official_eq(EXE[(SQL[(n, k)], META[k]['db'])], EXE[(META[k]['gold'], META[k]['db'])], META[k]['gold'])
                for n in NM for k in keys}
    Y = np.array([[OK[(n, k)] for n in NM] for k in keys], dtype=bool)
    # 简化数票:原库执行结果签名多数,平票按候选顺序(与部署栈不同,只作同口径参照)
    VOTE = np.zeros(len(keys), bool)
    for i, k in enumerate(keys):
        g = defaultdict(list)
        for j, n in enumerate(NM):
            s = sig_of(EXE[(SQL[(n, k)], META[k]['db'])])
            if s is not None: g[s].append(j)
        if g:
            best = max(g.values(), key=lambda m: (len(m), -min(m)))
            VOTE[i] = Y[i, best[0]]
        else: VOTE[i] = Y[i, 0]
    KS = set(keys)
    T = defaultdict(dict)                              # 维度 -> {轮下标: 类型}
    for i, k in enumerate(keys):
        g, db, q, tid = META[k]['gold'], META[k]['db'], Q[k].lower(), k[1]
        T['难度(gold)'][i] = hardness(g, db)
        dep = ('首轮', '轮1', '轮2', '轮3+')[min(tid, 3)]
        T['深度'][i] = dep
        hit = [f for f, p in FEATS.items() if re.search(p, ' ' + q + ' ')]
        for f in FEATS: T[f'特征:{f}'][i] = '有' if f in hit else '无'
        T['深度×含特征词(可观察)'][i] = dep + ('+特征' if hit else '')
        pk = (k[0], tid - 1)
        if tid > 0 and pk in KS: T['承接关系(gold)'][i] = rel(META[pk]['gold'], g)
    return dict(keys=keys, Y=Y, VOTE=VOTE, T=T)


# ---------------------------------------------------------------- 条件 logit
def esp(W):
    """W: (n, C) 正数;返回 E (n, C+1),E[:, j] = e_j(W)。"""
    n = W.shape[0]; E = np.zeros((n, C + 1)); E[:, 0] = 1
    for i in range(C):
        E[:, 1:] = E[:, 1:] + W[:, i:i + 1] * E[:, :-1]
    return E


def negll(beta_free, Y, K):
    beta = np.concatenate([[0.0], beta_free])          # 候选 0 为参照
    W = np.exp(np.broadcast_to(beta, Y.shape)); E = esp(W)
    ek = E[np.arange(len(K)), K]
    ll = (Y * beta).sum() - np.log(ek).sum()
    # 梯度:d log e_k / d η_i = w_i e_{k-1}(w_{-i}) / e_k
    g = Y.sum(0).astype(float)
    for i in range(C):
        Em = np.zeros_like(E); Em[:, 0] = 1
        for j in range(1, C + 1): Em[:, j] = E[:, j] - W[:, i] * Em[:, j - 1]
        g[i] -= (W[:, i] * Em[np.arange(len(K)), K - 1] / ek).sum()
    return -ll, -g[1:]


def fit(Y):
    K = Y.sum(1); m = (K > 0) & (K < C); Y = Y[m].astype(float); K = K[m]
    if len(K) == 0: return 0.0, np.zeros(C), 0
    r = minimize(negll, np.zeros(C - 1), args=(Y, K), jac=True, method='L-BFGS-B')
    return -r.fun, np.concatenate([[0.0], r.x]), len(K)


def ll_grouped(Y, lab):
    return sum(fit(Y[lab == g])[0] for g in np.unique(lab))


def prep(D, dim):
    """取该维度有标签的轮,把有信息轮 < MIN_INFO 的小组丢弃。"""
    lab = D['T'][dim]; idx = np.array(sorted(lab)); L = np.array([lab[i] for i in idx], dtype=object)
    Y = D['Y'][idx]; K = Y.sum(1); info = (K > 0) & (K < C)
    keep_g = {g for g in set(L) if g != 'unk' and (info & (L == g)).sum() >= MIN_INFO}
    m = np.array([l in keep_g for l in L])
    return idx[m], L[m], Y[m]


def test_dim(D, dim):
    idx, L, Y = prep(D, dim)
    K = Y.sum(1); info = (K > 0) & (K < C)
    Yi, Li = Y[info], L[info]
    ll0 = fit(Yi)[0]; ll1 = ll_grouped(Yi, Li)
    G = len(set(Li)); df = (C - 1) * (G - 1); LR = 2 * (ll1 - ll0)
    null = np.array([2 * (ll_grouped(Yi, RNG.permutation(Li)) - ll0) for _ in range(NPERM)])
    p_perm = (1 + (null >= LR).sum()) / (1 + NPERM)
    # 候选主效应强度参照:主模型 vs "所有候选同等"(η=0)
    Kf = Yi.sum(1); llz = -np.log(esp(np.ones_like(Yi, dtype=float))[np.arange(len(Kf)), Kf]).sum()
    LRc = 2 * (ll0 - llz)
    B = {g: fit(Yi[Li == g])[1] for g in sorted(set(Li))}
    B0 = fit(Yi)[1]
    acc = {g: Y[L == g].mean(0) * 100 for g in sorted(set(L))}
    n = {g: int((L == g).sum()) for g in sorted(set(L))}
    return dict(G=G, df=df, LR=LR, p_chi=chi2.sf(LR, df), p_perm=p_perm, null_mean=null.mean(), LRc=LRc, n_info=int(info.sum()),
                B=B, B0=B0, acc=acc, n=n, excess=LR - df)


# ---------------------------------------------------------------- 主流程
def main():
    S = {s: build(s) for s in ('train', 'dev')}
    dims = list(S['dev']['T'])
    R = {s: {} for s in S}
    print(f'候选(条件 logit 以 {NM[0]} 为参照):' + ' / '.join(NM))
    for s, D in S.items():
        Y = D['Y']; K = Y.sum(1)
        print(f'\n{s}:{len(Y)} 轮;有信息轮(0<k<8){((K>0)&(K<C)).sum()};单链 ' + ' / '.join(f'{A.SHORT[n]} {100*Y[:,j].mean():.2f}' for j, n in enumerate(NM))
              + f';简化数票 {100*D["VOTE"].mean():.2f};pass@8 {100*(K>0).mean():.2f}')
    print(f'\n################ (a) 交互检验(置换 {NPERM} 次)################')
    print(f'{"维度":<18}{"划分":>6}{"组数":>5}{"有信息轮":>9}{"LR交互":>9}{"df":>5}{"LR−df":>8}{"χ² p":>9}{"置换 p":>9}{"候选主效应LR":>13}')
    for dim in dims:
        for s in S:
            r = test_dim(S[s], dim); R[s][dim] = r
            print(f'{dim:<18}{s:>6}{r["G"]:>5}{r["n_info"]:>9}{r["LR"]:>9.1f}{r["df"]:>5}{r["excess"]:>+8.1f}{r["p_chi"]:>9.4f}{r["p_perm"]:>9.4f}{r["LRc"]:>13.1f}')
    ntest = len(dims) * 2
    print(f'注:共 {ntest} 个检验,Bonferroni 阈值 {0.05/ntest:.4f};LR−df ≈ 交互"超出噪声期望"的部分,可与候选主效应 LR 对比量级。')

    print('\n################ (b) 跨划分复现:主效应 vs 交互偏差 ################')
    bt, bd = R['train'][dims[0]]['B0'], R['dev'][dims[0]]['B0']
    print(f'候选主效应 β_c(相对 {NM[0]})train↔dev:r = {pearsonr(bt, bd)[0]:+.3f}(8 个候选)')
    print(f'{"维度":<18}{"共同组":>7}{"格数":>6}{"交互偏差 r":>11}{"Spearman":>10}{"各组最强候选一致":>16}')
    for dim in dims:
        rt, rd = R['train'][dim], R['dev'][dim]
        gs = sorted(set(rt['B']) & set(rd['B']))
        if len(gs) < 2: print(f'{dim:<18}  共同组不足'); continue
        dt = np.concatenate([rt['B'][g] - rt['B0'] for g in gs]); dd = np.concatenate([rd['B'][g] - rd['B0'] for g in gs])
        same = sum(int(np.argmax(rt['acc'][g]) == np.argmax(rd['acc'][g])) for g in gs)
        print(f'{dim:<18}{len(gs):>7}{len(dt):>6}{pearsonr(dt, dd)[0]:>+11.3f}{spearmanr(dt, dd)[0]:>+10.3f}{f"{same}/{len(gs)}":>16}')

    print('\n################ (c) 样本外路由:A 划分选每类最强候选 → 用在 B 划分 ################')
    print(f'{"维度":<18}{"方向":>12}{"路由":>8}{"事前最强单链":>12}{"简化数票":>9}{"路由−单链":>10}{"路由−数票":>10}{"B内事后路由上限":>14}')
    for dim in dims:
        for a, b in (('train', 'dev'), ('dev', 'train')):
            ra, Db = R[a][dim], S[b]
            lab = Db['T'][dim]; idx = np.array(sorted(lab)); L = np.array([lab[i] for i in idx], dtype=object)
            Ya = S[a]['Y']; best_single = int(np.argmax(Ya.mean(0)))
            ch = np.array([int(np.argmax(ra['acc'][l])) if l in ra['acc'] else best_single for l in L])
            Yb = Db['Y'][idx]
            route = Yb[np.arange(len(idx)), ch].mean() * 100
            single = Yb[:, best_single].mean() * 100
            vote = Db['VOTE'][idx].mean() * 100
            post = sum(Yb[L == g].mean(0).max() * (L == g).sum() for g in set(L)) / len(L) * 100
            print(f'{dim:<18}{a+"→"+b:>12}{route:>8.2f}{single:>12.2f}{vote:>9.2f}{route-single:>+10.2f}{route-vote:>+10.2f}{post:>14.2f}')
    print('注:(c) 只在该维度有标签的轮上计分(承接关系只含追问轮);"事前最强单链"= 在 A 划分上最强的那一条。')

    print('\n################ 附:各维度各组单链正确率(dev / train)################')
    for dim in dims:
        print(f'\n## {dim}')
        print(f'{"组":<14}{"划分":>6}{"轮":>6}' + ''.join(f'{A.SHORT[n]:>7}' for n in NM) + f'{"最强":>7}')
        for g in sorted(set(R['dev'][dim]['acc']) | set(R['train'][dim]['acc'])):
            for s in ('dev', 'train'):
                if g not in R[s][dim]['acc']: continue
                a = R[s][dim]['acc'][g]
                print(f'{g:<14}{s:>6}{R[s][dim]["n"][g]:>6}' + ''.join(f'{x:>7.1f}' for x in a) + f'{A.SHORT[NM[int(np.argmax(a))]]:>7}')
    json.dump({s: {d: dict(LR=r['LR'], df=r['df'], p_chi=r['p_chi'], p_perm=r['p_perm'], LRc=r['LRc'], n_info=r['n_info'],
                          B={g: v.tolist() for g, v in r['B'].items()}, acc={g: v.tolist() for g, v in r['acc'].items()}, n=r['n'])
                   for d, r in R[s].items()} for s in R},
              open('src/experiments/e166_type_interaction/result.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
