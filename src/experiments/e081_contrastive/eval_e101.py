#!/usr/bin/env python3
"""e101(单槽 + 一致链 + 两条规则)评测:分区效果 + 结构命中 + 官方六指标。"""
import json, os, re, sys, sqlite3
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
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
OUT = 'src/experiments/e081_contrastive'
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); KEY = [(r['dialog_id'], r['turn_id']) for r in R]
QI = {KEY[q]: q for q in range(N)}
SQ0 = [[c['sql'] for c in r['cands']] for r in R]
TS0 = np.array([[c['ts'] for c in r['cands']] for r in R], int)
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
COMMIT = [l.strip() for l in open(f'{OUT}/pred_F.sql', encoding='utf-8') if l.strip()]
E = {}
for l in open('src/runs/e101_cond1/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); E[QI[(str(t['dialog_id']), t['turn_id'])]] = t
def w(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return s2, (bool(ex_correct(s2, g, db)) if s2 else False)
with ProcessPoolExecutor(max_workers=20) as ex:
    oc = list(ex.map(w, [(COMMIT[q], R[q]['gold'], R[q]['db_id']) for q in range(N)], chunksize=16))
    oe = dict(zip(sorted(E), ex.map(
        w, [(E[q]['pred_sql'], R[q]['gold'], R[q]['db_id']) for q in sorted(E)], chunksize=8)))
tb = np.array([x[1] for x in oc], int)
print(f'配置 F(基线)QM-TS {100*tb.mean():.2f}')
pA = [q for q in E if E[q]['pass'] == 'A']; pB = [q for q in E if E[q]['pass'] == 'B']
print(f'\n=== 分区效果(与配置 F 已提交的 SQL 对照)===')
print(f'  {"分区":10s} {"轮数":>5s} {"SQL改变":>7s} {"F 基线":>7s} {"e101":>7s} {"Δ":>7s}')
for nm, idx in (('触发轮 A', pA), ('下游轮 B', pB)):
    chg = sum(1 for q in idx if oe[q][0] != oc[q][0])
    a = np.mean([tb[q] for q in idx]); b = np.mean([oe[q][1] for q in idx])
    print(f'  {nm:10s} {len(idx):5d} {chg:7d} {100*a:7.2f} {100*b:7.2f} {100*(b-a):+7.2f}')
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
ST = {'EXCEPT/NOT IN': lambda s: 'except' in s or ' not in ' in s,
      'INTERSECT': lambda s: 'intersect' in s, 'DISTINCT': lambda s: ' distinct ' in s,
      'ORDER BY+LIMIT': lambda s: bool(re.search(r'\border by\b', s)) and ' limit ' in s}
print(f'\n=== 结构命中(仅在 e101 覆盖的 {len(E)} 轮上)===')
print(f'  {"结构":16s} {"gold用它":>8s} {"F 基线":>7s} {"e101":>7s} {"Δ":>7s}')
for nm, f in ST.items():
    idx = [q for q in E if f(norm(R[q]['gold']))]
    if len(idx) < 3: continue
    a = np.mean([f(norm(oc[q][0])) for q in idx]); b = np.mean([f(norm(oe[q][0])) for q in idx])
    print(f'  {nm:16s} {len(idx):8d} {100*a:6.1f}% {100*b:6.1f}% {100*(b-a):+7.1f}')
print(f'\n=== 全量 DISTINCT 命中(检查是否还有连带损伤)===')
gd = [q for q in range(N) if ' distinct ' in norm(R[q]['gold'])]
a = np.mean([' distinct ' in norm(oc[q][0]) for q in gd])
b = np.mean([' distinct ' in norm(oe[q][0] if q in E else oc[q][0]) for q in gd])
print(f'  gold 用 DISTINCT 的 {len(gd)} 轮:F {100*a:.1f}% -> e101 {100*b:.1f}% ({100*(b-a):+.1f})')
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
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
def build(mode):
    s = list(COMMIT)
    if mode in ('A', 'AB'):
        for q in pA:
            if oe[q][0]: s[q] = oe[q][0]
    if mode == 'AB':
        for q in pB:
            if oe[q][0]: s[q] = oe[q][0]
    return s
print(f'\n=== 官方六指标 ===')
print(f'  {"配置":30s} ' + ' '.join(f'{c:>7s}' for c in cols))
res = {}
for mode, nm in (('F', 'F 配置(当前最优)'), ('A', 'F + e101(仅触发轮)'),
                 ('AB', '★H F + e101(触发轮+下游同步)')):
    sq = COMMIT if mode == 'F' else build(mode)
    m = official(sq, 'e101_' + mode); res[nm] = (m, sq)
    print(f'  {nm:30s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
mf = res['F 配置(当前最优)'][0]
print(f'\n  {"相对 F":30s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, (m, _) in res.items():
    if nm.startswith('F 配置'): continue
    print(f'  {nm:30s} ' + ' '.join(f'{m[c]-mf[c]:+7.2f}' for c in cols))
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0)
print(f'\n  {"配置":30s} {"赢/输":>9s} {"95%CI(QM-TS)":>18s} {"P(Δ>0)":>7s}')
for nm, (m, sq) in res.items():
    if nm.startswith('F 配置'): continue
    v = np.array([bool(ex_correct(rep(sq[q], R[q]['db_id']), R[q]['gold'], R[q]['db_id']))
                  if sq[q] else False for q in range(N)], int)
    ww = int(((v == 1) & (tb == 0)).sum()); ll = int(((v == 0) & (tb == 1)).sum())
    d = v - tb; byd2 = defaultdict(list)
    for q in range(N): byd2[DID[q]].append(d[q])
    o_ = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        o_.append(100*sum(sum(byd2[x]) for x in smp)/max(sum(len(byd2[x]) for x in smp), 1))
    o_ = np.array(o_)
    print(f'  {nm:30s} {ww:4d}/{ll:<4d} '
          f'[{np.percentile(o_,2.5):+6.2f},{np.percentile(o_,97.5):+6.2f}] {100*(o_>0).mean():6.1f}%')
