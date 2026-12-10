#!/usr/bin/env python3
"""(4) 空簇回退:把 AST 拆细换成**粗粒度执行计划**拆细。

用户诊断:AST 回退让 IM-EM +0.30 但 QM-EX −0.17 ⇒ 选出的 SQL"语法上像"但执行更差。
AST 规范形是最细粒度(平均簇数 2.67),拆得过碎。改用粗粒度执行结构:
  P1 完整执行计划哈希(EXPLAIN QUERY PLAN 全序列)
  P2 **表访问顺序**(计划里出现的表名序列,即 JOIN 顺序,忽略索引细节)
  P3 **WHERE 结构**(条件个数 + 使用的运算符集合,忽略具体列与取值)
  P4 P2 ∧ P3(JOIN 顺序 + WHERE 结构,用户建议的组合)
仅在**胜出簇执行结果为空**时启用,其余轮次完全保留原投票。
"""
import json, os, re, sys, sqlite3, hashlib
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
from ast_v2 import ast2  # noqa
OUT = 'src/experiments/e081_contrastive'
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[k]
_P = {}
def plan_rows(sql, db):
    k = (db, sql)
    if k not in _P:
        p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        try:
            con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
            _P[k] = [str(x[-1]).lower() for x in
                     con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall()]
            con.close()
        except Exception: _P[k] = None
    return _P[k]
def K_planfull(q, i):
    rs = plan_rows(SQ[q][i], R[q]['db_id'])
    if rs is None: return 'FAIL'
    st = [re.sub(r'\s+', ' ', re.sub(r'\bas \w+\b', '', re.sub(r'\(~\d+ rows?\)', '', x))).strip()
          for x in rs]
    return hashlib.md5(' | '.join(st).encode()).hexdigest()[:10]
def K_joinorder(q, i):
    """表访问顺序 = JOIN 顺序,忽略索引/扫描方式。"""
    rs = plan_rows(SQ[q][i], R[q]['db_id'])
    if rs is None: return 'FAIL'
    seq = []
    for x in rs:
        m = re.search(r'\b(?:scan|search)\s+(?:table\s+)?([a-z_][a-z0-9_]*)', x)
        if m: seq.append(m.group(1))
    return tuple(seq)
def K_wherestruct(q, i):
    """WHERE 结构 = 条件个数 + 运算符集合,忽略具体列与取值。"""
    s = ' ' + re.sub(r'\s+', ' ', (SQ[q][i] or '').lower()) + ' '
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    if not m: return (0, ())
    w = m.group(1)
    nc = len(re.findall(r'\band\b|\bor\b', w)) + 1
    ops = tuple(sorted(set(re.findall(r'(>=|<=|!=|<>|=|>|<|\blike\b|\bin\b|\bbetween\b|\bnot\b)', w))))
    return (nc, ops)
def K_join_where(q, i): return (K_joinorder(q, i), K_wherestruct(q, i))
def K_ast(q, i): return ast2(SQ[q][i] or '', R[q]['db_id'])
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
RULES = json.load(open(f'{OUT}/_train_rules.json'))
CUES = json.load(open(f'{OUT}/_train_rules.json')) and None
# 复用 rule_search2 的命中判定:直接重算 dev 侧线索/属性
sys.argv = ['x']
src = open(f'{OUT}/rule_search2.py').read()
ns = {}
exec(src.split('# ---------- train ----------')[0], ns)
cue_vec, prop_vec, CN, PROPN = ns['cue_vec'], ns['prop_vec'], list(ns['CUES']), ns['PROPN']
DC = np.array([cue_vec(r['question']) for r in R], bool)
DP = np.zeros((N, 8, len(PROPN)), bool)
for q, r in enumerate(R):
    for i in range(8):
        e = exq(SQ[q][i], r['db_id'])
        DP[q, i] = prop_vec(SQ[q][i], r['db_id'], e['n'] if e else 0,
                            e['ncol'] if e else 0, e is not None)
def dcue(q, name):
    if name == '<any>': return True
    inv = name.endswith('(无)'); nm = name[:-3] if inv else name
    v = DC[q, CN.index(nm)]; return (not v) if inv else v
def dprop(q, i, name):
    inv = name.endswith('(无)'); nm = name[:-3] if inv else name
    v = DP[q, i, PROPN.index(nm)]; return (not v) if inv else v
def hit(q, i):
    for p, n, cn, p1, p2 in RULES:
        if dcue(q, cn) and dprop(q, i, p1) and (p2 is None or dprop(q, i, p2)): return True
    return False
def select(q, prune=True, fbkey=None):
    g = defaultdict(list)
    for i in range(8):
        e = exq(SQ[q][i], R[q]['db_id'])
        if e is not None: g[e['sig']].append(i)
    if not g: return 0, False
    if prune and len(g) >= 2:
        H = {i: hit(q, i) for i in range(8)}
        surv = [s for s in g if not all(H[i] for i in g[s])]
        if surv: g = {s: g[s] for s in surv}
    s_ = max(g, key=lambda s: (len(g[s]), -min(g[s]))); mem = g[s_]
    fired = False
    if fbkey is not None and s_[0] == ():          # 胜出簇执行结果为空 ⇒ 回退
        fired = True
        h = defaultdict(list)
        for i in range(8):
            e = exq(SQ[q][i], R[q]['db_id'])
            if e is not None: h[(e['sig'], fbkey(q, i))].append(i)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), -min(h[s])))]
    return stage2(mem, q), fired
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
def official(sel, tag):
    by = defaultdict(dict)
    for q, r in enumerate(R): by[int(r['dialog_id'])][r['turn_id']] = SQ[q][sel[q]] or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by)+1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{t}_{tag}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{t}_{tag}.txt')
        m[f'QM-{t.upper()}'] = 100*qm; m[f'IM-{t.upper()}'] = 100*im
        m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    return m
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
CFG = [('B 不回退(train 剪枝)', None), ('AST 回退', K_ast), ('P1 完整执行计划', K_planfull),
       ('P2 表访问顺序(JOIN序)', K_joinorder), ('P3 WHERE 结构', K_wherestruct),
       ('★P4 JOIN序 ∧ WHERE结构', K_join_where)]
print('=== 空簇回退:AST vs 粗粒度执行计划(仅胜出簇为空时启用)===')
print(f'  {"回退键":26s} {"触发":>4s} {"平均子簇数":>9s} ' + ' '.join(f'{c:>7s}' for c in cols))
base_m = None
for nm, kf in CFG:
    sel = []; fired = 0; nsub = []
    for q in range(N):
        p, f_ = select(q, True, kf); sel.append(p); fired += f_
        if f_ and kf is not None:
            h = set()
            for i in range(8):
                e = exq(SQ[q][i], R[q]['db_id'])
                if e is not None: h.add((e['sig'], kf(q, i)))
            nsub.append(len(h))
    m = official(np.array(sel), nm.split()[0].replace('★', ''))
    if base_m is None: base_m = m
    print(f'  {nm:26s} {fired:4d} {np.mean(nsub) if nsub else 0:9.2f} '
          + ' '.join(f'{m[c]:7.2f}' for c in cols))
    if nm != 'B 不回退(train 剪枝)':
        print(f'  {"  Δ vs 不回退":26s} {"":4s} {"":9s} '
              + ' '.join(f'{m[c]-base_m[c]:+7.2f}' for c in cols))
