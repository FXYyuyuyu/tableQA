#!/usr/bin/env python3
"""e097 历史链一致的路由:与 e096 拼接版对照,并出官方六指标。"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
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
N = len(R)
COMMIT = [l.strip() for l in open(f'{OUT}/pred_B.sql', encoding='utf-8') if l.strip()]
NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
ISNEG = np.array([bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', r['question'].lower()) + ' '))
                  for r in R])
KEY = {(str(r['dialog_id']), r['turn_id']): q for q, r in enumerate(R)}
E97 = {}
for l in open('src/runs/e097_routed/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); E97[KEY[(str(t['dialog_id']), t['turn_id'])]] = t
E96 = {}
for l in open('src/runs/e096_negretr/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); E96[KEY[(str(t['dialog_id']), t['turn_id'])]] = t['pred_sql']
def corr(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return s2, (bool(ex_correct(s2, g, db)) if s2 else False)
jobs = [(COMMIT[q], R[q]['gold'], R[q]['db_id']) for q in range(N)]
jobs += [((E97[q]['pred_sql'] if q in E97 else ''), R[q]['gold'], R[q]['db_id']) for q in range(N)]
jobs += [(E96.get(q, ''), R[q]['gold'], R[q]['db_id']) for q in range(N)]
with ProcessPoolExecutor(max_workers=20) as ex:
    o = list(ex.map(corr, jobs, chunksize=16))
CB = o[:N]; C97 = o[N:2*N]; C96 = o[2*N:]
tb = np.array([x[1] for x in CB], int)
print(f'基线 B(train 剪枝)QM-TS {100*tb.mean():.2f}')
# ---- 一致性核查 ----
passA = [q for q in E97 if E97[q]['pass'] == 'A']
passB = [q for q in E97 if E97[q]['pass'] == 'B']
chgA = sum(1 for q in passA if C97[q][0] != CB[q][0])
chgB = sum(1 for q in passB if C97[q][0] != CB[q][0])
print(f'\n=== 历史链一致性的实际影响 ===')
print(f'  Pass A(46 否定轮,历史换成部署提交):SQL 改变 {chgA} 轮')
print(f'  Pass B(24 下游轮,历史含被替换的否定轮):SQL 改变 {chgB} 轮'
      f'({100*chgB/max(len(passB),1):.0f}%)')
d96 = sum(1 for q in passA if C97[q][0] != CB[q][0] and E96.get(q, '') != E97[q]['pred_sql'])
print(f'  e097(部署历史)与 e096(自身历史)在否定轮上给出不同 SQL:'
      f'{sum(1 for q in passA if (E96.get(q, "") or "") != (E97[q]["pred_sql"] or ""))}/{len(passA)}')
print(f'\n  {"":22s} {"否定轮(46)":>11s} {"下游轮(24)":>11s} {"其余(1133)":>11s} {"全量":>7s}')
sub = lambda t, m: 100*np.mean([t[q] for q in range(N) if m(q)])
mA = lambda q: ISNEG[q]; mB = lambda q: q in E97 and E97[q]['pass'] == 'B'
mC = lambda q: not ISNEG[q] and not (q in E97 and E97[q]['pass'] == 'B')
t97 = np.array([x[1] for x in C97], int); t96 = np.array([x[1] for x in C96], int)
print(f'  {"基线 B(部署提交)":22s} {sub(tb, mA):11.2f} {sub(tb, mB):11.2f} {sub(tb, mC):11.2f} '
      f'{100*tb.mean():7.2f}')
print(f'  {"e096 拼接(自身历史)":22s} {sub(t96, mA):11.2f} {sub(t96, mB):11.2f} {"—":>11s} {"—":>7s}')
print(f'  {"e097 一致链(部署历史)":22s} {sub(t97, mA):11.2f} {sub(t97, mB):11.2f} {"—":>11s} {"—":>7s}')
# ---- 组装 ----
def build(mode):
    sq = list(COMMIT)
    if mode in ('splice96', 'both96'):
        for q in range(N):
            if ISNEG[q] and E96.get(q): sq[q] = E96[q]
    if mode in ('routed97', 'both97'):
        for q in passA:
            if E97[q]['pred_sql']: sq[q] = E97[q]['pred_sql']
    if mode == 'both97':
        for q in passB:
            if E97[q]['pred_sql']: sq[q] = E97[q]['pred_sql']
    return sq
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
print(f'\n=== 官方六指标 ===')
print(f'  {"配置":34s} ' + ' '.join(f'{c:>7s}' for c in cols))
res = {}
for mode, nm in (('base', 'B 部署(train 剪枝,无路由)'),
                 ('splice96', 'e096 拼接路由(自身历史)'),
                 ('routed97', 'e097 一致链路由(仅否定轮)'),
                 ('both97', 'e097 一致链 + 下游轮同步更新')):
    m = official(build(mode), 'r_' + mode)
    res[nm] = m
    print(f'  {nm:34s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
b = res['B 部署(train 剪枝,无路由)']
print(f'\n  {"相对 B":34s} ' + ' '.join(f'{c:>7s}' for c in cols))
for nm, m in res.items():
    if nm.startswith('B '): continue
    print(f'  {nm:34s} ' + ' '.join(f'{m[c]-b[c]:+7.2f}' for c in cols))
