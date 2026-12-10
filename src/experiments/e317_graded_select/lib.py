"""e317 选择端:分级共识 / 先行后列两层投票 / 按子句投票合成。公用:载入候选池、执行结果、结果间关系、SQL 子句分解。
池与判对口径同 e316 P0:train 镜像 = e247t5_*(同步)+ e278 自造测试库标签;dev = e316 重建同步池(无路由)+ 官方 TS。
复刻栈基线 = sel.select(prune=False, use_route=False)。"""
import itertools, json, os, sys
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
for p in (REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'),
          os.path.join(REPO, 'src/experiments/e289_new_chains'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')):
    if p not in sys.path: sys.path.insert(0, p)
import sel as S
E = os.path.join(REPO, 'src/experiments/e317_graded_select')
EMPTY = 'src/experiments/e316_paper_runs/empty_route.jsonl'
# 池名 → (划分, 缓存标签);缓存由 e316 建好(prepare 遇已有缓存直接读)
POOLS = {'train': ('train', None), 'dev': ('dev', 'e316rbsn'), 'dev_e313b': ('dev', 'e313b'),
         'cosql': ('dev', 'e316cps'), 'cosql_frozen': ('dev', 'e316cfz'), 'q4b': ('dev', 'e316q4bsy'),
         'dev_sc': ('dev', 'e316sci'), 'cosql_sc': ('dev', 'e316csci'), 'dev_ns': ('dev', 'e316rbnn'), 'cosql_ns': ('dev', 'e316cpn')}   # SC@8 / 不同步池


def load(name):
    sp, tag = POOLS[name]
    if sp == 'train':
        import eval_slot as ES
        lab = os.path.join(E, 'out', 'train_labeled.json')
        if os.path.exists(lab): return json.load(open(lab))
        T = ES.label(S.prepare('train'))
        os.makedirs(os.path.dirname(lab), exist_ok=True); json.dump(T, open(lab, 'w'), ensure_ascii=False)
        return T
    return S.prepare('dev', EMPTY, tag=tag)


# ---------- 判对(新 SQL 用,与缓存同口径) ----------
def judge_jobs(split, jobs):
    """jobs = [(sql, gold, db)] → {job: bool}。train = 自造测试库(tsjudge),dev = 官方 TS。"""
    if not jobs: return {}
    if split == 'train':
        import tsjudge as TJ
        TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
        with ProcessPoolExecutor(20) as ex: return {a: r[1] for a, r in ex.map(TJ.judge, jobs, chunksize=8)}
    with ProcessPoolExecutor(20) as ex: return dict(zip(jobs, ex.map(S.jdev, jobs, chunksize=8)))


# ---------- 指标 ----------
def dlgs(T):
    D = defaultdict(list)
    for i, t in enumerate(T): D[t['did']].append(i)
    return [sorted(v, key=lambda i: T[i]['tid']) for v in D.values()]


def metr(T, q):
    q = np.asarray(q, bool); D = dlgs(T); tid = np.array([t['tid'] for t in T])
    return dict(QM=100 * q.mean(), IM=100 * np.mean([q[v].all() for v in D]), T1=100 * q[tid == 0].mean(), FU=100 * q[tid > 0].mean())


def wl(T, a, b):
    """b 对 a:轮 赢 / 输,整段 赢 / 输。"""
    a = np.asarray(a, bool); b = np.asarray(b, bool); D = dlgs(T)
    da = np.array([a[v].all() for v in D]); db = np.array([b[v].all() for v in D])
    return int((b & ~a).sum()), int((a & ~b).sum()), int((db & ~da).sum()), int((da & ~db).sum())


def fmt(m): return f"QM {m['QM']:.2f} IM {m['IM']:.2f} 首轮 {m['T1']:.2f} 追问 {m['FU']:.2f}"


# ---------- 执行结果与结果间关系 ----------
def res(sql, db):
    """(sig, rows, cols) 或 None(报错);rows 为排序后的行元组(与 sel.exq 的签名同源)。"""
    e = S.exq(sql, db) if sql else None
    if e is None: return None
    sig = e['sig']
    return dict(sig=sig, rows=sig[0], cols=e['cols'], n=e['n'], ncol=e['ncol'])


def _colsets(rows, k):
    return [frozenset(r[i] for r in rows) for i in range(k)]


def proj_of(a, b, cap=64):
    """a 的每列能对上 b 的某一列,且 b 的行按该列映射投影后的行集合 = a 的行集合(集合语义)⇒ a 是 b 的投影(取同一批行、少取 / 换序列)。
    两边非空;单行单值结果容易巧合,要求 a 至少 2 行或 b 只有 1 行。"""
    if a is None or b is None or not a['rows'] or not b['rows'] or a['ncol'] > b['ncol']: return False
    if len(a['rows']) < 2 and len(b['rows']) > 1: return False
    ca, cb = _colsets(a['rows'], a['ncol']), _colsets(b['rows'], b['ncol'])
    opts = [[j for j in range(b['ncol']) if cb[j] == ca[i]] for i in range(a['ncol'])]
    if any(not o for o in opts): return False
    A = set(a['rows'])
    for n, m in enumerate(itertools.product(*opts)):
        if n >= cap: break
        if len(set(m)) < len(m): continue
        if {tuple(r[j] for j in m) for r in b['rows']} == A: return True
    return False


def same_rows(a, b):
    """同一批行、投影不同:一方是另一方的投影(含列换序、DISTINCT 有无)。"""
    return proj_of(a, b) or proj_of(b, a)


def jac(a, b):
    """行级 Jaccard:列数相同按位置比;不同时把窄的一方按列取值集合对齐到宽的一方再比;对不上为 0。空对空(同列名)记 1。"""
    if a is None or b is None: return 0.0
    if not a['rows'] and not b['rows']: return 1.0 if a['cols'] == b['cols'] else 0.0
    if not a['rows'] or not b['rows']: return 0.0
    if a['ncol'] > b['ncol']: a, b = b, a
    if a['ncol'] == b['ncol']:
        A, B = set(a['rows']), set(b['rows'])
    else:
        ca, cb = _colsets(a['rows'], a['ncol']), _colsets(b['rows'], b['ncol'])
        m = []
        for i in range(a['ncol']):
            best = max(range(b['ncol']), key=lambda j: len(ca[i] & cb[j]) / max(len(ca[i] | cb[j]), 1))
            if best in m or not (ca[i] & cb[best]): return 0.0
            m.append(best)
        A, B = set(a['rows']), {tuple(r[j] for j in m) for r in b['rows']}
    return len(A & B) / max(len(A | B), 1)


# ---------- 分簇 ----------
def clusters(t):
    """按执行签名分簇(报错者不参与)。返回 [(sig, [cand idx]), ...],按 (票数↓, 最小槽号↑) 排。"""
    g = defaultdict(list)
    for j, c in enumerate(t['cands']):
        r = res(c['sql'], t['db'])
        if r is not None: g[r['sig']].append(j)
    return sorted(g.items(), key=lambda kv: (-len(kv[1]), min(t['cands'][j]['slot'] for j in kv[1])))


def base_pick(t):
    return S.select(t, prune=False, use_route=False)


def sc_pick(t):
    """朴素 SC:执行签名多数,平票取最小槽号,代表取簇内最小槽号。"""
    cl = clusters(t)
    if not cl: return t['cands'][0]
    return t['cands'][min(cl[0][1], key=lambda j: t['cands'][j]['slot'])]
