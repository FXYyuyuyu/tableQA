#!/usr/bin/env python3
"""e131 新部署最优(e130,72.82)的剩余误差分解:生成墙 / 选择墙 / 级联,按轮深分层。"""
import json, sys, os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from t2sql.genutil import ex_correct
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOL = ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed',
        'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e129c_compedit_nothinkhist']
RES = ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local', 'e121b_e020_local',
       'e121e_nl_local', 'e118c_exechist', 'e117a_linkprune', 'e119a_edit_think', 'e118d_compedit',
       'e129e_e055_nothinkhist', 'e129f_e054_nothinkhist', 'e129g_e056_nothinkhist', 'e129h_e057_nothinkhist',
       'e123a_base_think', 'e123b_base_plain', 'e125a_bare_think', 'e130a_e057fp_keeplast1', 'e130d_e057fp_think400']
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
# 部署提交的 SQL(完整栈输出)
pred = []
for blk in open('src/experiments/e130_partial_history/pred_e130_best.sql', encoding='utf-8').read().split('\n\n'):
    for line in blk.strip().split('\n'):
        if line.strip(): pred.append(line.strip())
assert len(pred) == N, (len(pred), N)
def chk(a):
    s, g, db = a
    try: return a, bool(ex_correct(s, g, db))
    except Exception: return a, False
jobs = sorted({(pred[t], R[t]['gold'], R[t]['db_id']) for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: OK = dict(ex.map(chk, jobs, chunksize=32))
ok = [OK[(pred[t], R[t]['gold'], R[t]['db_id'])] for t in range(N)]
DEPTH = lambda t: '首轮' if R[t]['turn_id'] == 0 else ('轮1' if R[t]['turn_id'] == 1 else ('轮2' if R[t]['turn_id'] == 2 else '轮3+'))
PREV = {t: t - 1 for t in range(N) if R[t]['turn_id'] > 0}
inpool = [any(ts(k, t) for k in POOL) for t in range(N)]
inres = [any(ts(k, t) for k in POOL + RES) for t in range(N)]
print(f'部署(e130)全量正确 {100*sum(ok)/N:.2f}  池内有正解 {100*sum(inpool)/N:.2f}  含 19 条储备后 {100*sum(inres)/N:.2f}')
cat = Counter(); depthcat = defaultdict(Counter)
for t in range(N):
    if ok[t]: c = '答对'
    elif inpool[t]: c = '选择墙:池内有正解没选中'
    elif inres[t]: c = '生成墙A:储备池里有,现役池没有'
    else: c = '生成墙B:27 条全错'
    cat[c] += 1; depthcat[DEPTH(t)][c] += 1
print(f'\n{"类别":<28}{"轮数":>6}{"占比":>7}   ' + ' '.join(f'{d:>7}' for d in ('首轮', '轮1', '轮2', '轮3+')))
for c in ('答对', '选择墙:池内有正解没选中', '生成墙A:储备池里有,现役池没有', '生成墙B:27 条全错'):
    print(f'{c:<30}{cat[c]:>6}{100*cat[c]/N:>6.1f}%   ' + ' '.join(f'{depthcat[d][c]:>7}' for d in ('首轮', '轮1', '轮2', '轮3+')))
# 级联:错误轮里,上一轮是否答对
print('\n=== 追问轮错误的上游状态 ===')
cc = Counter()
for t in range(N):
    if R[t]['turn_id'] == 0 or ok[t]: continue
    cc[('上一轮也错' if not ok[PREV[t]] else '上一轮对')] += 1
    if not ok[PREV[t]]: cc[('上一轮错·本轮池内有正解' if inpool[t] else '上一轮错·本轮池内无正解')] += 1
    else: cc[('上一轮对·本轮池内有正解' if inpool[t] else '上一轮对·本轮池内无正解')] += 1
tot = cc['上一轮也错'] + cc['上一轮对']
for k in ('上一轮对', '上一轮对·本轮池内有正解', '上一轮对·本轮池内无正解', '上一轮也错', '上一轮错·本轮池内有正解', '上一轮错·本轮池内无正解'):
    print(f'  {k:<28}{cc[k]:>5}  {100*cc[k]/tot:5.1f}%')
# 选择墙细分:正解簇票数
print('\n=== 选择墙细分(池内有正解但没选中的轮)===')
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols))
jobs2 = sorted({(sql(k, t), R[t]['db_id']) for k in POOL for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs2, chunksize=64))
sig = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])]
vc = Counter()
for t in range(N):
    if ok[t] or not inpool[t]: continue
    g = defaultdict(list)
    for k in POOL:
        if sig(k, t) is not None: g[sig(k, t)].append(k)
    good = [len(m) for s, m in g.items() if ts(m[0], t)]
    vc[f'正解簇票数 {max(good) if good else 0}'] += 1
for k, v in sorted(vc.items()): print(f'  {k}: {v}')
