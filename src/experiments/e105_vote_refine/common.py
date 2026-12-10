"""e105 共用:17 条 27B 路线的缓存加载、与部署一致的选择规则、统计与执行工具。

选择规则与 e103 完全一致:执行签名聚类(非空 = (排序后行集, 列数);空 = ((), 列名))→ 最大簇
(平局取位置靠前)→ 簇内列名多数票 → 形式规则 → 位置兜底。
"""
import glob, hashlib, json, os, re, sqlite3, sys, time
import numpy as np
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
E103 = os.path.join(ROOT, 'src', 'experiments', 'e103_newpool')
for _p in (ROOT, os.path.join(ROOT, 'src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CACHES = [('cache27.jsonl', ['r1', 'r2', 'r3', 'r4', 'r5', 'r6']),
          ('cache27_old.jsonl', ['r1', 'e057', 'e005', 'e007', 'e020', 'e043']),
          ('cache27_gen2.jsonl', ['r7', 'r8', 'r9', 'r10', 'r11']),
          ('cache27_r8b.jsonl', ['r8b'])]
LABEL = {'r1': '标注行·用词类比', 'r2': '骨架优先·语义类比', 'r3': '计划分解·状态历史',
         'r4': '结构蓝图·同型类比', 'r5': '执行反馈·丢弃指令版', 'r6': '不展开·仅问句',
         'e057': '检索k6-向量', 'e005': '不展开·完整输出', 'e007': '不展开+约定', 'e020': '检索k2-同构',
         'e043': '展开·仅问句', 'r7': '锚定执行反馈', 'r8': '链接前置+提示', 'r8b': '链接前置·只剪枝',
         'r9': '两步规划→SQL', 'r10': '问题展开', 'r11': '编辑式生成'}
FAMILY_AG = ['r1', 'r2', 'r4', 'e057', 'e020']      # "一次调用里分析后生成"家族
OLD = ['r1', 'e057', 'e005', 'e007', 'e020', 'e043']
OLD8B = ['r8b', 'e057', 'e005', 'e007', 'e020', 'e043']
P16 = ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'e057', 'e005', 'e007', 'e020', 'e043',
       'r7', 'r8b', 'r9', 'r10', 'r11']

SIGN = np.array([-1, 1, 1, -1, -1, 1], float)


def form_v(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


# ------------------------------------------------------------------ 加载
SIG, COL, FRM, TS, SQL = {}, {}, {}, {}, {}
META = None
for _fn, _ids in CACHES:
    _recs = [json.loads(l) for l in open(os.path.join(E103, _fn), encoding='utf-8')]
    if META is None:
        META = _recs
    else:
        assert [(r['dialog_id'], r['turn_id']) for r in _recs] == \
               [(r['dialog_id'], r['turn_id']) for r in META], f'{_fn} 轮次顺序与首个缓存不一致'
    for _k, _rid in enumerate(_ids):
        if _rid in TS:
            continue
        _S, _C, _F, _T, _Q = [], [], [], [], []
        for _r in _recs:
            _c = _r['cands'][_k]
            _cols = tuple(_c['cols']) if _c['cols'] is not None else None
            _S.append(None if _cols is None else
                      (('EMPTY', _cols) if _c['n_rows'] == 0 else ('ROWS', _c['rhash'], _c['n_cols'])))
            _C.append(_cols); _F.append(float(SIGN @ form_v(_c['sql'])))
            _T.append(bool(_c['ts'])); _Q.append(_c['sql'] or '')
        SIG[_rid], COL[_rid], FRM[_rid], TS[_rid], SQL[_rid] = _S, _C, _F, np.array(_T, bool), _Q
NT = len(META)
DB = [r['db_id'] for r in META]
QUES = [r['question'] for r in META]
GOLD = [r['gold'] for r in META]
DLG = np.array([int(r['dialog_id']) for r in META])
TURN = np.array([r['turn_id'] for r in META])


# ------------------------------------------------------------------ 选择
def clusters(runs, t, sigf=None):
    g = defaultdict(list)
    for k, r in enumerate(runs):
        s = SIG[r][t] if sigf is None else sigf(r, t)
        if s is not None:
            g[s].append(k)
    return g


def rep(runs, t, mem):
    mem = sorted(mem)
    if len(mem) < 2:
        return mem[0]
    lv = [k for k in mem if COL[runs[k]][t] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[runs[k]][t] for k in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [k for k in lv if COL[runs[k]][t] == top] or mem
    else:
        lv = mem
    return max(lv, key=lambda k: (FRM[runs[k]][t], -k))


def pick(runs, t, sigf=None, score=None):
    """返回 (被选候选在 runs 中的位置, 胜出簇签名, 簇字典)。"""
    g = clusters(runs, t, sigf)
    if not g:
        return 0, None, g
    sc = score if score is not None else (lambda s, mem: len(mem))
    best = max(g, key=lambda s: (sc(s, g[s]), -min(g[s])))
    return rep(runs, t, g[best]), best, g


def ok_of(runs, picker=None):
    picker = picker or (lambda t: pick(runs, t)[0])
    return np.array([TS[runs[picker(t)]][t] for t in range(NT)], bool)


# ------------------------------------------------------------------ 统计
def im_of(ok):
    d = defaultdict(list)
    for v, g in zip(ok, DLG):
        d[g].append(v)
    return 100 * float(np.mean([all(v) for v in d.values()]))


def boot(a, b, mask=None, n=2000, seed=0):
    m = np.ones(NT, bool) if mask is None else mask
    d = defaultdict(list)
    for v, g, s in zip(a.astype(int) - b.astype(int), DLG, m):
        if s:
            d[g].append(v)
    uq = sorted(d); rng = np.random.RandomState(seed); o = []
    for _ in range(n):
        smp = rng.choice(uq, len(uq), replace=True)
        o.append(100 * sum(sum(d[x]) for x in smp) / max(sum(len(d[x]) for x in smp), 1))
    o = np.array(o)
    return float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5)), float(100 * (o > 0).mean())


def compare(a, b, mask=None):
    m = np.ones(NT, bool) if mask is None else mask
    w = int((a & ~b & m).sum()); l = int((~a & b & m).sum())
    lo, hi, p = boot(a, b, m)
    return dict(delta=100 * float(a[m].mean() - b[m].mean()), win=w, loss=l, lo=lo, hi=hi, p=p,
                prec=100 * w / max(w + l, 1))


# ------------------------------------------------------------------ 执行
def ORIG(db):
    return os.path.join(ROOT, 'data', 'sparc', 'database', db, db + '.sqlite')


PROBE_ROOT = os.path.join(ROOT, 'src', 'runs', '_probe_db')
PROBE_KINDS = ('dup', 'half0', 'half1', 'rev')


def probe_path(kind, db):
    return os.path.join(PROBE_ROOT, kind, db, db + '.sqlite')


def ts_instances(db, cap):
    """test-suite 扰动实例(不含与原库同名的那份)。只用于测量,不得进入选择。"""
    fs = sorted(glob.glob(os.path.join(ROOT, 'data', 'sparc', 'database-testsuite', db, '*.sqlite')))
    return [f for f in fs if os.path.basename(f) != db + '.sqlite'][:cap]


_EX = {}


def run_sql(path, sql, cap=20000, timeout=8.0):
    """只读执行,返回 (列名, 行) 或 None(报错 / 超时)。行内 NULL 规范为空串,与部署执行器一致。"""
    key = (path, sql)
    if key in _EX:
        return _EX[key]
    res, con = None, None
    if sql and os.path.exists(path):
        try:
            con = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
            con.text_factory = lambda b: b.decode(errors='ignore')
            t0 = time.time()
            con.set_progress_handler(lambda: 1 if time.time() - t0 > timeout else 0, 20000)
            cur = con.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = [tuple('' if v is None else str(v) for v in r) for r in cur.fetchmany(cap)]
            res = (cols, rows)
        except Exception:
            res = None
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass
    _EX[key] = res
    return res


def rsig(res):
    """与缓存 rhash 同口径的结果签名。"""
    if res is None:
        return None
    cols, rows = res
    if not rows:
        return ('EMPTY', tuple(str(c).lower() for c in cols))
    return ('ROWS', hashlib.sha1(repr(tuple(sorted(rows))).encode('utf-8')).hexdigest()[:16], len(cols))


def norm_col(c):
    c = str(c).strip().strip('"`[]').lower()
    if '(' not in c:
        c = c.split('.')[-1]
    return re.sub(r'\s+', '', c)


def align_sets(ra, rb):
    """按列名(去表前缀)取交集投影成元组集合;无同名列但列数相同则按位置;否则 None。"""
    if ra is None or rb is None:
        return None
    ca = [norm_col(c) for c in ra[0]]; cb = [norm_col(c) for c in rb[0]]
    common = [x for x in dict.fromkeys(cb) if x in ca]
    if common:
        ia = [ca.index(x) for x in common]; ib = [cb.index(x) for x in common]
        return {tuple(r[i] for i in ia) for r in ra[1]}, {tuple(r[i] for i in ib) for r in rb[1]}
    if len(ca) == len(cb):
        return set(ra[1]), set(rb[1])
    return None


def jaccard(ra, rb):
    a = align_sets(ra, rb)
    if a is None:
        return 0.0
    A, B = a
    return 1.0 if not (A or B) else len(A & B) / len(A | B)
