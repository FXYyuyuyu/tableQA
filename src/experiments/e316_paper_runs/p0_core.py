#!/usr/bin/env python3
"""e316 P0:冻结配置零 GPU 分析(论文引用数字统一按此口径)。复刻栈 = sel.select(不剪枝;dev 带否定轮路由)。
池:dev 同步 = e313b_*,不同步 = 8 条独立运行;train 镜像同步 = e247t5_*,不同步 = sel.CH['train']。
判对:train 自造测试库口径(eval_slot.label),dev 官方 TS 口径(sel.jdev)。
输出(p0_core.log / p0_core.json):同步 vs 不同步、逐链单链、pass@k、两两一致 / 错时同错(六行家族内 vs 跨程式)、留一、
副本(纯加权)对照、救援矩阵跨划分相关、同步作用面(门开率 / 替换率 / 链级改对改错 / 被投票吸收)、IM 分解与首错位置。"""
import copy, json, os, sys
from collections import defaultdict, Counter
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e289_new_chains')]
import sel as S
import eval_slot as ES
ROUTE = 'src/runs/e140_route_det/traces.jsonl'
NM = ['e055fp+经验', 'plan2', 'edit', 'e170+形状', 'e005', 'A7', 'chainrw', 'compedit']
SIX = [0, 3, 4, 7]                                      # 六行程式家族
E = os.path.join(REPO, 'src/experiments/e316_paper_runs')


def runs(sp, sync):
    ch = list(S.CH[sp])
    if sp == 'dev': ch[7] = 'e312d_p7'
    return [('e313b_' if sp == 'dev' else 'e247t5_') + c for c in ch] if sync else ch


def load(sp, sync):
    if sp == 'train': return ES.label(S.prepare('train', runs=runs(sp, sync), tag=None if sync else 'e316n'))
    return S.prepare('dev', ROUTE, runs=runs(sp, sync), tag='e313b' if sync else 'e316ns')   # 与 deploy.py 的 CACHE_TAG 同名,共用缓存


def okm(T): return np.array([[bool(c['ok']) for c in t['cands']] for t in T])
def sigm(T): return [[((S.exq(c['sql'], t['db']) or {}).get('sig') if c['sql'] else None) for c in t['cands']] for t in T]
def pick(T): return np.array([bool(S.select(t, prune=False)['ok']) for t in T])


def dlgs(T):
    D = defaultdict(list)
    for i, t in enumerate(T): D[t['did']].append(i)
    return [sorted(v, key=lambda i: T[i]['tid']) for v in D.values()]


def metr(T, q):
    D = dlgs(T); tid = np.array([t['tid'] for t in T])
    return dict(QM=100 * q.mean(), IM=100 * np.mean([q[v].all() for v in D]), T1=100 * q[tid == 0].mean(), FU=100 * q[tid > 0].mean())


def wl(T, a, b):
    """b 对 a:轮 赢 / 输,整段 赢 / 输。"""
    D = dlgs(T); da = np.array([a[v].all() for v in D]); db = np.array([b[v].all() for v in D])
    return int((b & ~a).sum()), int((a & ~b).sum()), int((db & ~da).sum()), int((da & ~db).sum())


def fmt(m): return f"QM {m['QM']:.2f} IM {m['IM']:.2f} 首轮 {m['T1']:.2f} 追问 {m['FU']:.2f}"


def variant(T, drop=(), src=None, dst=()):
    """删槽 = 从候选表中移除(不能置空 SQL:空串在库上执行成功、得空结果,会自成一簇参与投票)。"""
    T2 = copy.deepcopy(T)
    for t in T2:
        cs = t['cands']
        for k in dst: cs[k] = dict(cs[src], slot=k)
        t['cands'] = [c for c in cs if c['slot'] not in drop]
        if 0 in drop: t['route'] = None                 # 路由候选顶替 cands[0](槽 0),删槽 0 时一并删
    return T2


def agree(sig, ok, mask=None):
    K = ok.shape[1]; idx = np.arange(len(sig)) if mask is None else np.where(mask)[0]
    A = np.zeros((K, K)); C = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            A[i, j] = np.mean([sig[q][i] is not None and sig[q][i] == sig[q][j] for q in idx])
            wi = ~ok[idx, i]; C[i, j] = (wi & ~ok[idx, j]).sum() / max(wi.sum(), 1)
    return A, (C + C.T) / 2


def fam(M):
    m = lambda P: float(np.mean([M[i, j] for i, j in P]))
    six = [(i, j) for i in SIX for j in SIX if i < j]
    cross = [(i, j) for i in SIX for j in range(8) if j not in SIX]
    other = [(i, j) for i in range(8) for j in range(8) if i < j and i not in SIX and j not in SIX]
    return m(six), m(cross), m(other)


def rescue(ok):
    K = ok.shape[1]; R = np.full((K, K), np.nan); L = np.full((K, K), np.nan)
    for i in range(K):
        w = ~ok[:, i]
        for j in range(K):
            if i != j and w.sum(): R[i, j] = ok[w, j].mean(); L[i, j] = R[i, j] - ok[:, j].mean()
    return R, L


def sync_info(sp, Ts):
    key = {(t['did'], t['tid']): i for i, t in enumerate(Ts)}
    rep = np.zeros((len(Ts), 8), bool); votes = np.zeros(len(Ts))
    for c, r in enumerate(runs(sp, True)):
        for l in open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl'), encoding='utf-8'):
            x = json.loads(l); i = key.get((str(x['dialog_id']), int(x['turn_id'])))
            if i is None: continue
            rep[i, c] = bool(x.get('consensus_replaced'))
            if x.get('pool_votes') is not None: votes[i] = x['pool_votes']
    return rep, votes


def im_fact(T, q):
    D = dlgs(T)
    t1 = np.array([q[v[0]] for v in D]); rest = np.array([q[v[1:]].all() if len(v) > 1 else True for v in D])
    ne = [int((~q[v]).sum()) for v in D]; first = [next(k for k, i in enumerate(v) if not q[i]) for v in D if not q[v].all()]
    return dict(P_T1=100 * t1.mean(), P_rest_T1=100 * rest[t1].mean(), IM=100 * (t1 & rest).mean(),
                n_err={k: v for k, v in sorted(Counter(min(x, 3) for x in ne).items())},
                first_err={k: v for k, v in sorted(Counter(min(f, 3) for f in first).items())})


def main():
    res = {}; OKS = {}; ORDER = None
    for sp in ('train', 'dev'):
        print(f'\n################ {sp} ################', flush=True)
        Ts, Tn = load(sp, True), load(sp, False)
        assert [(t['did'], t['tid']) for t in Ts] == [(t['did'], t['tid']) for t in Tn]
        qs, qn = pick(Ts), pick(Tn); ms, mn = metr(Ts, qs), metr(Tn, qn)
        okS, okN = okm(Ts), okm(Tn); OKS[sp] = okN
        r = res[sp] = dict(n_turns=len(Ts), n_dialogs=len(dlgs(Ts)), sync=ms, nosync=mn, sync_vs_nosync=wl(Ts, qn, qs))
        print(f'池 同步   {fmt(ms)}\n池 不同步 {fmt(mn)}\n同步 对 不同步:轮 赢/输 {r["sync_vs_nosync"][0]}/{r["sync_vs_nosync"][1]},整段 {r["sync_vs_nosync"][2]}/{r["sync_vs_nosync"][3]}', flush=True)
        # 逐链单链
        D = dlgs(Tn); tid = np.array([t['tid'] for t in Tn])
        def one(ok, k): return dict(QM=100 * ok[:, k].mean(), IM=100 * np.mean([ok[v, k].all() for v in D]), T1=100 * ok[tid == 0, k].mean(), FU=100 * ok[tid > 0, k].mean())
        r['single_nosync'] = [one(okN, k) for k in range(8)]; r['single_sync'] = [one(okS, k) for k in range(8)]
        print('逐链单链(不同步 → 同步):', flush=True)
        for k in range(8):
            a, b = r['single_nosync'][k], r['single_sync'][k]
            print(f'  槽{k} {NM[k]:<12} QM {a["QM"]:.2f} → {b["QM"]:.2f}  IM {a["IM"]:.2f} → {b["IM"]:.2f}  首轮 {a["T1"]:.2f}  追问 {a["FU"]:.2f} → {b["FU"]:.2f}', flush=True)
        best = int(np.argmax([x['QM'] for x in r['single_nosync']])); mean_s = float(np.mean([x['QM'] for x in r['single_nosync']]))
        r['best_single'] = best
        print(f'最强单链 = 槽{best} {NM[best]} {r["single_nosync"][best]["QM"]:.2f};单链均值 {mean_s:.2f};池(不同步)− 最强 {mn["QM"] - r["single_nosync"][best]["QM"]:+.2f} / − 均值 {mn["QM"] - mean_s:+.2f}', flush=True)
        # pass@k
        if sp == 'train': ORDER = [int(x) for x in np.argsort([-x['QM'] for x in r['single_nosync']])]
        r['passk_slot'] = [100 * okN[:, :k].any(1).mean() for k in range(1, 9)]
        r['passk_best'] = [100 * okN[:, ORDER[:k]].any(1).mean() for k in range(1, 9)]
        print('pass@k 槽序   ' + ' '.join(f'{x:.2f}' for x in r['passk_slot']), flush=True)
        print('pass@k 按 train 单链强弱 ' + ' '.join(f'{x:.2f}' for x in r['passk_best']) + f'(顺序 {ORDER})', flush=True)
        print(f'pass@8 同步 {100 * okS.any(1).mean():.2f} / 不同步 {100 * okN.any(1).mean():.2f}', flush=True)
        # 两两一致与同错
        sgN, sgS = sigm(Tn), sigm(Ts)
        A, C = agree(sgN, okN); r['agree'] = A.tolist(); r['coerr'] = C.tolist()
        fa, fc = fam(A), fam(C)
        print(f'两两执行结果一致率(不同步):六行家族内 {100 * fa[0]:.1f}% / 家族×其余 {100 * fa[1]:.1f}% / 其余之间 {100 * fa[2]:.1f}%', flush=True)
        print(f'错时同错率(不同步):六行家族内 {100 * fc[0]:.1f}% / 家族×其余 {100 * fc[1]:.1f}% / 其余之间 {100 * fc[2]:.1f}%', flush=True)
        fu = tid > 0
        As, _ = agree(sgS, okS, fu); An, _ = agree(sgN, okN, fu); off = ~np.eye(8, dtype=bool)
        r['followup_agree'] = (float(An[off].mean()), float(As[off].mean()))
        print(f'追问轮两两一致率 不同步 {100 * An[off].mean():.1f}% → 同步 {100 * As[off].mean():.1f}%', flush=True)
        # 留一 / 副本对照(在不同步池与同步池上各做)
        for nm_, T_, q_ in (('不同步', Tn, qn), ('同步', Ts, qs)):
            base = metr(T_, q_); r[f'loo_{nm_}'] = {}
            print(f'留一({nm_}池,事后删槽):', flush=True)
            for k in range(8):
                qk = pick(variant(T_, drop=(k,))); mk = metr(T_, qk); w = wl(T_, q_, qk)
                r[f'loo_{nm_}'][k] = dict(mk, wl=w)
                print(f'  删槽{k} {NM[k]:<12} QM {mk["QM"] - base["QM"]:+.2f} IM {mk["IM"] - base["IM"]:+.2f}(轮 {w[0]}/{w[1]},整段 {w[2]}/{w[3]})', flush=True)
            for lab, kw in (('六行变体 3/4/7 换成槽 0 副本(纯加权)', dict(src=0, dst=(3, 4, 7))),
                            ('删六行变体 3/4/7(5 链)', dict(drop=(3, 4, 7))),
                            ('其余 4 槽 1/2/5/6 换成槽 0 副本', dict(src=0, dst=(1, 2, 5, 6)))):
                qk = pick(variant(T_, **kw)); mk = metr(T_, qk); w = wl(T_, q_, qk)
                r[f'ctl_{nm_}_{lab}'] = dict(mk, wl=w)
                print(f'  {lab}:QM {mk["QM"]:.2f}({mk["QM"] - base["QM"]:+.2f}) IM {mk["IM"]:.2f}({mk["IM"] - base["IM"]:+.2f})', flush=True)
        # 同步作用面
        rep, votes = sync_info(sp, Ts)
        fix = (~okN & okS) & fu[:, None]; brk = (okN & ~okS) & fu[:, None]; tf = fix.any(1)
        o = {'门开率(追问,上一轮多数≥5)': 100 * float((votes[fu] >= 5).mean()), '任一链被替换的追问轮': 100 * float(rep[fu].any(1).mean()),
             '逐链替换率': [round(100 * float(rep[fu, c].mean()), 1) for c in range(8)],
             '链级 改对/改错(追问)': (int(fix.sum()), int(brk.sum())), '其中本轮被替换': (int((fix & rep).sum()), int((brk & rep).sum())),
             '其中本轮未替换(下游)': (int((fix & ~rep).sum()), int((brk & ~rep).sum())),
             '平均单链追问 不同步→同步': (100 * float(okN[fu].mean()), 100 * float(okS[fu].mean())),
             '追问 pass@8 不同步→同步': (100 * float(okN[fu].any(1).mean()), 100 * float(okS[fu].any(1).mean())),
             '有链改对的追问轮': int(tf.sum()), '其中不同步池本已答对(%)': round(100 * float(qn[tf].mean()), 1) if tf.any() else None,
             '链级改对事件中池已对(%)': round(100 * float((fix & qn[:, None]).sum()) / max(int(fix.sum()), 1), 1)}
        r['sync_effect'] = o
        print('同步作用面:', flush=True)
        for k_, v_ in o.items(): print(f'  {k_}:{v_}', flush=True)
        # IM 分解
        r['im_fact'] = {'同步池': im_fact(Ts, qs), '不同步池': im_fact(Tn, qn), f'最强单链(槽{best})': im_fact(Tn, okN[:, best])}
        print('IM 分解(IM = P(首轮对) × P(其余全对 | 首轮对);错轮数与首错位置,3 = ≥3):', flush=True)
        for k_, v_ in r['im_fact'].items():
            print(f'  {k_}:P(首轮) {v_["P_T1"]:.2f} × P(其余|首轮) {v_["P_rest_T1"]:.2f} = IM {v_["IM"]:.2f};错轮数 {v_["n_err"]};首错位置 {v_["first_err"]}', flush=True)
    # 救援矩阵跨划分
    off = ~np.eye(8, dtype=bool)
    Rt, Lt = rescue(OKS['train']); Rd, Ld = rescue(OKS['dev'])
    res['rescue_r'] = float(np.corrcoef(Rt[off], Rd[off])[0, 1]); res['rescue_lift_r'] = float(np.corrcoef(Lt[off], Ld[off])[0, 1])
    print(f'\n救援矩阵 P(j 对 | i 错) 跨划分相关 r = {res["rescue_r"]:.3f};扣除 j 基率后 r = {res["rescue_lift_r"]:.3f}', flush=True)
    json.dump(res, open(os.path.join(E, 'p0_core.json'), 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
