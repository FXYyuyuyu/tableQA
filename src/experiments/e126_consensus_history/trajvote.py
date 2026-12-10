"""e126 附:轨迹一致性加权投票(离线,独立历史池)。
路线 r 在第 t 轮的票权 = 1(它的上一轮答案与池上一轮提交同签名)或 α(不同 = 它在回答"另一段对话")。
候选级特征(同轮内随路线变化),不违反 J1。提交链本身由该选择器在线式递推产生(因果)。"""
import sys, json, numpy as np
from collections import defaultdict, Counter
sys.argv = sys.argv[:1] + sys.argv[1:]
sys.path.insert(0, 'src/experiments/e126_consensus_history')
import analyze as A
from poolsel import exq, form, SIGN

R, N = A.R, A.N


def pool_from_cache():
    """F 时代的 8 个原候选(cache.jsonl,已过 R1/R2),槽序 = 部署优先序。"""
    SQL = [[c['sql'] for c in r['cands']] for r in R]
    TS = np.array([[int(c['ts']) for c in r['cands']] for r in R])
    return SQL, TS


def vote(sqls, db, wts):
    g = defaultdict(list)
    for j, s in enumerate(sqls):
        e = exq(s, db)
        if e is not None: g[e['sig']].append(j)
    if not g: return 0, None
    sc = {k: sum(wts[j] for j in v) for k, v in g.items()}
    s_ = max(g, key=lambda k: (round(sc[k], 6), len(g[k]), -min(g[k])))
    mem = g[s_]
    if len(mem) > 1:
        cc = Counter(exq(sqls[j], db)['cols'] for j in mem)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [j for j in mem if exq(sqls[j], db)['cols'] == top] or mem
    return max(mem, key=lambda j: (float(SIGN @ form(sqls[j])), -j)), s_


def run(SQL, TS, alpha, scope='prev'):
    byd = defaultdict(list)
    for q in range(N): byd[A.DLG[q]].append(q)
    pick = np.zeros(N, int); nfire = 0
    for v in byd.values():
        v.sort(key=lambda q: R[q]['turn_id'])
        agree = np.ones(8, bool)            # 各路线轨迹迄今是否与提交一致
        for q in v:
            db = R[q]['db_id']
            w = np.where(agree, 1.0, alpha)
            pick[q], wsig = vote(SQL[q], db, w)
            p0, _ = vote(SQL[q], db, np.ones(8))
            nfire += p0 != pick[q] and TS[q][p0] != TS[q][pick[q]]
            sig = [(exq(s, db) or {}).get('sig') for s in SQL[q]]
            now = np.array([s is not None and s == wsig for s in sig])
            agree = now if scope == 'prev' else (agree & now)
    P = TS[np.arange(N), pick]
    return P, nfire


for name, (SQL, TS) in (('当前环境独立池(8 本地路线)', A.baseline()[:2]), ('F 时代原 8 候选(cache)', pool_from_cache())):
    SQL = [list(x) for x in SQL]; TS = np.asarray(TS)
    base, _ = run(SQL, TS, 1.0)
    print(f'== {name}: 等权 {100*base.mean():.2f}(追问 {100*base[~A.FIRST].mean():.2f})IM {A.im(base):.2f}')
    for scope in ('prev', 'all'):
        for al in (0.75, 0.5, 0.25, 0.0):
            P, nf = run(SQL, TS, al, scope)
            w = int(((P == 1) & (base == 0)).sum()); l = int(((P == 0) & (base == 1)).sum())
            lo, hi, pp = A.boot(base, P)
            print(f'  {scope:4s} α={al:.2f}  {100*P.mean():.2f}(Δ{100*(P.mean()-base.mean()):+.2f})追问 {100*P[~A.FIRST].mean():.2f} IM {A.im(P):.2f}  赢{w}/输{l}  P(Δ>0)={100*pp:.0f}%')
