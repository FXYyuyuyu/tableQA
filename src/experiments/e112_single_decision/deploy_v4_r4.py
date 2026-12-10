#!/usr/bin/env python3
"""e112 叠加检验:配置 F(deploy_v4.py 原样)+ R4 恒空反连接修复(施加于全部候选,含 e097 路由候选)。
输入读 e081_contrastive,输出写 scratch,不覆盖 pred_F。
原说明:完整组合:train 证伪剪枝 + P4 空簇回退 + e097 历史链一致路由(否定轮 + 下游轮同步)。

三个机制作用面互不重叠:
  剪枝  所有 ≥2 簇的轮次(生效 51 轮)          —— 选择端
  回退  胜出簇执行结果为空的轮次(63 轮)         —— 选择端
  路由  否定轮 46 + 其下游轮 24 = 70 轮        —— 生成端(检索提示词)
路由按"顶替 e055 槽位"实现,e055 是主候选;其余 7 个候选不变。
⚠️ e097 为 DashScope API 生成,池内 8 候选为本地 vLLM;来源差实测 −0.44pp。
"""
import json, os, re, sys, sqlite3, hashlib
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
import networkx as nx
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    s1, _, _ = repair_join(sql, SCH[db], FS[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    return s2 or sql
IN = 'src/experiments/e081_contrastive'; OUT = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
sys.path.insert(0, OUT); import ev as E4
R = [json.loads(l) for l in open(f'{IN}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ0 = [[c['sql'] for c in r['cands']] for r in R]
TS0 = np.array([[c['ts'] for c in r['cands']] for r in R], int)
NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
ISNEG = np.array([bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', r['question'].lower()) + ' '))
                  for r in R])
KEY = {(str(r['dialog_id']), r['turn_id']): q for q, r in enumerate(R)}
E97 = {}
for l in open('src/runs/e097_routed/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); E97[KEY[(str(t['dialog_id']), t['turn_id'])]] = t
def w(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return s2, (bool(ex_correct(s2, g, db)) if s2 else False)
with ProcessPoolExecutor(max_workers=20) as ex:
    o97 = dict(zip(sorted(E97), ex.map(
        w, [(E97[q]['pred_sql'], R[q]['gold'], R[q]['db_id']) for q in sorted(E97)], chunksize=8)))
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
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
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
def K_p4(sql, db):
    rs = plan_rows(sql, db)
    seq = tuple(m.group(1) for x in (rs or [])
                for m in [re.search(r'\b(?:scan|search)\s+(?:table\s+)?([a-z_][a-z0-9_]*)', x)] if m)
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    if m:
        wc = m.group(1)
        wh = (len(re.findall(r'\band\b|\bor\b', wc)) + 1,
              tuple(sorted(set(re.findall(
                  r'(>=|<=|!=|<>|=|>|<|\blike\b|\bin\b|\bbetween\b|\bnot\b)', wc)))))
    else: wh = (0, ())
    return (seq, wh)
# train 规则
RULES = json.load(open(f'{IN}/_train_rules.json'))
src = open(f'{IN}/rule_search2.py').read().split('# ---------- train ----------')[0]
ns = {}; exec(src, ns)
cue_vec, prop_vec, CN, PROPN = ns['cue_vec'], ns['prop_vec'], list(ns['CUES']), ns['PROPN']
DC = np.array([cue_vec(r['question']) for r in R], bool)
def dprops(q, sql):
    e = exq(sql, R[q]['db_id'])
    return prop_vec(sql, R[q]['db_id'], e['n'] if e else 0, e['ncol'] if e else 0, e is not None)
def dcue(q, name):
    if name == '<any>': return True
    inv = name.endswith('(无)'); nm = name[:-3] if inv else name
    v = DC[q, CN.index(nm)]; return (not v) if inv else v
def hit(q, sql):
    pv = dprops(q, sql)
    def gp(name):
        inv = name.endswith('(无)'); nm = name[:-3] if inv else name
        v = pv[PROPN.index(nm)]; return (not v) if inv else v
    for p, n, cn, p1, p2 in RULES:
        if dcue(q, cn) and gp(p1) and (p2 is None or gp(p2)): return True
    return False
def stage2(cands, q):
    if len(cands) < 2: return cands[0]
    db = R[q]['db_id']
    cc = Counter(exq(s, db)['cols'] for s, _, _ in cands if exq(s, db))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        cands = [c for c in cands if exq(c[0], db) and exq(c[0], db)['cols'] == t] or cands
    return max(cands, key=lambda c: (float(SIGN @ form(c[0])), -c[1]))
def select(q, cands, prune, fb):
    db = R[q]['db_id']
    g = defaultdict(list)
    for j, (s, o, t) in enumerate(cands):
        e = exq(s, db)
        if e is not None: g[e['sig']].append(j)
    if not g: return cands[0]
    if prune and len(g) >= 2:
        H = {j: hit(q, cands[j][0]) for j in range(len(cands))}
        surv = [s for s in g if not all(H[j] for j in g[s])]
        if surv: g = {s: g[s] for s in surv}
    s_ = max(g, key=lambda s: (len(g[s]), -min(cands[j][1] for j in g[s]))); mem = g[s_]
    if fb and s_[0] == ():
        h = defaultdict(list)
        for j, (s, o, t) in enumerate(cands):
            e = exq(s, db)
            if e is not None: h[(e['sig'], K_p4(s, db))].append(j)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), -min(cands[j][1] for j in h[s])))]
    return stage2([cands[j] for j in mem], q)
def build0(q, route):
    c = [(SQ0[q][i], i, bool(TS0[q][i])) for i in range(8)]
    if route and q in E97 and o97[q][0]:
        if route == 'neg' and E97[q]['pass'] != 'A': return c
        c[0] = (o97[q][0], 0, bool(o97[q][1]))
    return c
R4J = sorted({(s, R[q]['gold'], R[q]['db_id']) for q in range(N) for s, _, _ in build0(q, 'all') + build0(q, None)
              if E4.r4_repair(s or '', R[q]['db_id'])[1]})
def w4(a):
    s, g, db = a
    s2 = E4.r4_repair(s, db)[0]
    return (s, db), (s2, bool(ex_correct(s2, g, db)))
with ProcessPoolExecutor(max_workers=20) as ex:
    R4M = dict(ex.map(w4, R4J, chunksize=2))
print(f'R4 触发的不同候选 SQL {len(R4M)} 条', flush=True)
def build(q, route, r4=False):
    c = build0(q, route)
    if r4: c = [(R4M[(s, R[q]['db_id'])][0], i, R4M[(s, R[q]['db_id'])][1]) if (s, R[q]['db_id']) in R4M else (s, i, t)
                for s, i, t in c]
    return c
def run(prune, fb, route, r4=False):
    sq, ts = [], []
    for q in range(N):
        s, _, t = select(q, build(q, route, r4), prune, fb)
        sq.append(s); ts.append(int(t))
    return sq, np.array(ts, int)
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
def official(sqls, tag):
    by = defaultdict(dict)
    for r, s in zip(R, sqls): by[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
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
CFG = [('A 现部署(收空版)', False, False, None, False),
       ('★F B + P4 回退 + e097 路由(全)', True, True, 'all', False),
       ('A4 A + R4', False, False, None, True),
       ('F4 ★F + R4', True, True, 'all', True)]
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
res = {}
SQLS = {}
for nm, pr, fb, rt, r4 in CFG:
    sqls, v = run(pr, fb, rt, r4); SQLS[nm] = sqls; res[nm] = (official(sqls, 'e112_' + nm.split()[0].replace('★', '')), v)
print('=== 官方六指标 ===')
print(f'  {"配置":32s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, (m, v) in res.items():
    print(f'  {nm:32s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
ma = res['A 现部署(收空版)'][0]
print(f'\n  {"相对 A":32s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, (m, v) in res.items():
    if nm.startswith('A '): continue
    print(f'  {nm:32s} ' + ' '.join(f'{m[c]-ma[c]:+7.2f}' for c in cols))
va = res['A 现部署(收空版)'][1]
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0)
print(f'\n  {"配置":32s} {"赢/输":>9s} {"95%CI(QM-TS)":>18s} {"P(Δ>0)":>7s}')
for nm, (m, v) in res.items():
    if nm.startswith('A '): continue
    ww = int(((v == 1) & (va == 0)).sum()); ll = int(((v == 0) & (va == 1)).sum())
    d = v - va; byd = defaultdict(list)
    for q in range(N): byd[DID[q]].append(d[q])
    o = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        o.append(100*sum(sum(byd[x]) for x in smp)/max(sum(len(byd[x]) for x in smp), 1))
    o = np.array(o)
    print(f'  {nm:32s} {ww:4d}/{ll:<4d} '
          f'[{np.percentile(o,2.5):+6.2f},{np.percentile(o,97.5):+6.2f}] {100*(o>0).mean():6.1f}%')

print('\n=== F4 相对 ★F ===')
nf, n4 = '★F B + P4 回退 + e097 路由(全)', 'F4 ★F + R4'
mf, vf = res[nf]; m4, v4 = res[n4]
print('  ' + ' '.join(f'{c}:{m4[c]-mf[c]:+.2f}' for c in cols))
d = v4 - vf; byd = defaultdict(list)
for q in range(N): byd[DID[q]].append(d[q])
rng = np.random.RandomState(0); o = []
for _ in range(2000):
    smp = rng.choice(uq, len(uq), replace=True)
    o.append(100*sum(sum(byd[x]) for x in smp)/max(sum(len(byd[x]) for x in smp), 1))
o = np.array(o)
print(f'  赢/输 {int(((v4==1)&(vf==0)).sum())}/{int(((v4==0)&(vf==1)).sum())}  95%CI [{np.percentile(o,2.5):+.2f},{np.percentile(o,97.5):+.2f}]  P(Δ>0)={100*(o>0).mean():.1f}%')
for a_, b_ in (('A 现部署(收空版)', 'A4 A + R4'), (nf, n4)):
    va_, vb_ = res[a_][1], res[b_][1]
    ch = [q for q in range(N) if SQLS[a_][q] != SQLS[b_][q]]
    print(f'\n  {b_} 相对 {a_}:提交 SQL 改变 {len(ch)} 轮')
    for q in ch:
        print(f"    {R[q]['dialog_id']}-{R[q]['turn_id']}  {va_[q]}→{vb_[q]}  {SQLS[b_][q][:110]}")
json.dump({k: dict(m=v[0], ts=v[1].tolist()) for k, v in res.items()}, open(f'{OUT}/deploy_r4.json', 'w'), ensure_ascii=False, indent=1)
