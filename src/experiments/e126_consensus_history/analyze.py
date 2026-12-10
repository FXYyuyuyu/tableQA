#!/usr/bin/env python3
"""e126 评测:在线共识历史池 vs 当前环境独立历史池(同 8 条路线、同选择器 A)。
用法:python analyze.py <run_dir> [--official]
输出:单链(首轮/追问/按深度)、池提交(QM/IM)、oracle、两两同结果率、逐对话自助、官方六指标。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
for p in (REPO, 'src', 'src/experiments/e022_constraint_audit', 'src/experiments/e126_consensus_history'):
    sys.path.insert(0, p)
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from t2sql.genutil import ex_correct
from poolsel import exq

ROUTES = ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local',
          'e121b_e020_local', 'e121e_nl_local', 'e121c_e005_local', 'e121d_e007_local']
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
KEY = {(str(r['dialog_id']), r['turn_id']): q for q, r in enumerate(R)}
FIRST = np.array([r['turn_id'] == 0 for r in R])
DEPTH = np.array([min(r['turn_id'], 3) for r in R])
DLG = np.array([int(r['dialog_id']) for r in R])


def job(a):
    s, g, db = a
    try: return bool(ex_correct(s, g, db)) if s else False
    except Exception: return False


def load_run(rd):
    D = [json.loads(l) for l in open(os.path.join(rd, 'dialogs.jsonl'), encoding='utf-8') if l.strip()]
    SQL = [None] * N; COM = [None] * N; CAR = [None] * N; NCL = np.zeros(N)
    for d in D:
        for t in d['turns']:
            q = KEY[(d['dialog_id'], t['turn_id'])]
            SQL[q] = t['fixed']; COM[q] = t['winner']; CAR[q] = t['carried']; NCL[q] = t['n_clusters']
    assert all(s is not None for s in SQL), '有未完成的对话'
    cache = os.path.join(rd, 'ts.json')
    if os.path.exists(cache):
        TS = np.array(json.load(open(cache)))
    else:
        jobs = [(SQL[q][r], R[q]['gold'], R[q]['db_id']) for q in range(N) for r in range(8)]
        with ProcessPoolExecutor(max_workers=20) as ex:
            flat = list(ex.map(job, jobs, chunksize=16))
        TS = np.array(flat, int).reshape(N, 8)
        json.dump(TS.tolist(), open(cache, 'w'))
    return SQL, TS, np.array(COM), CAR, NCL


def baseline():
    CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
    SQL = [[CH[c]['sql'][str(q)] for c in ROUTES] for q in range(N)]
    TS = np.array([[int(CH[c]['ts'][str(q)]) for c in ROUTES] for q in range(N)])
    pick = np.load('src/experiments/e126_consensus_history/pool_offline.npy')[0]
    return SQL, TS, pick


def same_rate(SQL, idx):
    """两两执行结果相同率(签名相同;报错视为不同)。"""
    tot = same = 0
    for q in idx:
        db = R[q]['db_id']
        sig = [(exq(s, db) or {}).get('sig', ('ERR', r)) for r, s in enumerate(SQL[q])]
        for i in range(8):
            for j in range(i + 1, 8):
                tot += 1; same += sig[i] == sig[j]
    return 100 * same / tot


def im(P):
    by = defaultdict(list)
    for q in range(N): by[DLG[q]].append(P[q])
    return 100 * np.mean([all(v) for v in by.values()])


def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    dl = np.unique(DLG); idx = {d: np.where(DLG == d)[0] for d in dl}
    da = np.array([a[idx[d]].sum() for d in dl]); db_ = np.array([b[idx[d]].sum() for d in dl])
    diff = []
    for _ in range(n):
        s = rng.integers(0, len(dl), len(dl))
        diff.append(100 * (db_[s].sum() - da[s].sum()) / N)
    diff = np.array(diff)
    return np.percentile(diff, 2.5), np.percentile(diff, 97.5), (diff > 0).mean()


def official(rd, SQL, COM):
    from mtsql.data.loader import load_dialogues
    from mtsql.evaluation.official import _parse_im
    from util.example import Example
    Example.configuration('sparc')
    dev = load_dialogues('sparc', 'dev')
    by = defaultdict(dict)
    for q, r in enumerate(R): by[int(r['dialog_id'])][r['turn_id']] = SQL[q][COM[q]] or 'SELECT *'
    p = os.path.join(rd, 'pred_commit.sql')
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by[i]): f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        rpt = os.path.join(rd, f'dev_{t}_commit.txt')
        qm_em, qm = Example.evaluator.accuracy(p, dev, rpt, etype='all')
        im_em, imx = _parse_im(rpt)
        m[f'QM-{t.upper()}'] = 100 * qm; m[f'IM-{t.upper()}'] = 100 * imx
        m['QM-EM'] = 100 * qm_em; m['IM-EM'] = 100 * im_em
    return m


def main():
    rd = sys.argv[1]
    SQL, TS, COM, CAR, NCL = load_run(rd)
    bSQL, bTS, bpick = baseline()
    P = TS[np.arange(N), COM]; bP = bTS[np.arange(N), bpick]
    F, U = FIRST, ~FIRST
    print(f'=== {os.path.basename(rd.rstrip("/"))}  vs  独立历史池(当前环境,同选择器 A)')
    print(f'{"路线":20s} {"全量":>14s} {"首轮":>14s} {"追问":>14s}   (独立 → 共识)')
    for r, nm in enumerate(ROUTES):
        f = lambda X, m: 100 * X[m, r].mean()
        print(f'{nm:20s} {f(bTS,slice(None)):6.2f}→{f(TS,slice(None)):6.2f} {f(bTS,F):6.2f}→{f(TS,F):6.2f} {f(bTS,U):6.2f}→{f(TS,U):6.2f}')
    print(f'{"路线均值":20s} {100*bTS.mean():6.2f}→{100*TS.mean():6.2f} {100*bTS[F].mean():6.2f}→{100*TS[F].mean():6.2f} {100*bTS[U].mean():6.2f}→{100*TS[U].mean():6.2f}')
    print(f'\n池提交 QM-TS  {100*bP.mean():.2f} → {100*P.mean():.2f}  (首轮 {100*bP[F].mean():.2f}→{100*P[F].mean():.2f},追问 {100*bP[U].mean():.2f}→{100*P[U].mean():.2f})')
    print(f'池提交 IM-TS  {im(bP):.2f} → {im(P):.2f}')
    for d in (1, 2, 3):
        m = DEPTH == d
        print(f'  深度 {"≥3" if d == 3 else d}(n={m.sum()}):池 {100*bP[m].mean():.2f} → {100*P[m].mean():.2f};路线均值 {100*bTS[m].mean():.2f} → {100*TS[m].mean():.2f}')
    print(f'oracle  {100*bTS.max(1).mean():.2f} → {100*TS.max(1).mean():.2f}(追问 {100*bTS[U].max(1).mean():.2f} → {100*TS[U].max(1).mean():.2f})')
    w = int(((P == 1) & (bP == 0)).sum()); l = int(((P == 0) & (bP == 1)).sum())
    lo, hi, pp = boot(bP, P)
    print(f'赢 {w} / 输 {l};逐对话自助 95%CI [{lo:+.2f},{hi:+.2f}],P(Δ>0)={100*pp:.1f}%')
    uq = np.where(U)[0]
    print(f'追问轮两两同结果率 {same_rate(bSQL, uq):.1f}% → {same_rate(SQL, uq):.1f}%;首轮 {same_rate(bSQL, np.where(F)[0]):.1f}% → {same_rate(SQL, np.where(F)[0]):.1f}%')
    c = defaultdict(int)
    for q in uq:
        for x in CAR[q]: c[x] += 1
    print('携带方式分布(追问轮之前的提交):', dict(c))
    # 按池的上一轮对错分层:共识历史的作用面
    prevP = {}; prevB = {}
    byd = defaultdict(list)
    for q in range(N): byd[DLG[q]].append(q)
    for v in byd.values():
        v.sort(key=lambda q: R[q]['turn_id'])
        for i in range(1, len(v)):
            prevP[v[i]] = all(P[x] for x in v[:i]); prevB[v[i]] = all(bP[x] for x in v[:i])
    for lab, cond in (('池历史全对', lambda q: prevP[q]), ('池历史有错', lambda q: not prevP[q])):
        idx = [q for q in uq if cond(q)]
        print(f'  {lab}(共识侧,n={len(idx)}):池 {100*P[idx].mean():.2f},路线均值 {100*TS[idx].mean():.2f}')
    for lab, cond in (('池历史全对', lambda q: prevB[q]), ('池历史有错', lambda q: not prevB[q])):
        idx = [q for q in uq if cond(q)]
        print(f'  {lab}(独立侧,n={len(idx)}):池 {100*bP[idx].mean():.2f},路线均值 {100*bTS[idx].mean():.2f}')
    if '--official' in sys.argv:
        m = official(rd, SQL, COM)
        print('官方六指标(池提交):', ' '.join(f'{k} {m[k]:.2f}' for k in ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']))
    np.save(os.path.join(rd, 'commit_ts.npy'), P)


if __name__ == '__main__':
    main()
