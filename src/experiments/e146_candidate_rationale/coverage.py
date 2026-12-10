#!/usr/bin/env python3
"""e146-D:用"覆盖 + 互补"回答为什么选这些候选(用户框架)。
(1) pass@k 曲线(贪心加入顺序)(2) 各难度下:全对/部分对/全错 与投票收割率
(3) 各候选的"独有正解"按类别分布(互补从何而来)。对象 = 72.40 部署的 8 条候选。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
from eval.evaluation import Evaluator
from eval.process_sql import get_schema, Schema, get_sql
from t2sql.genutil import ex_correct
from concurrent.futures import ProcessPoolExecutor
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOL = {'e055首轮池': 'e139_e055fp', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e057首轮池': 'e138a_full_hist',
        'e005': 'e139_e005', 'e007': 'e139_e007', '链式改写v2': 'e142_chainrw_bankv2', '编辑词表': 'e137_bi_compedit'}
NM = list(POOL); K = [POOL[n] for n in NM]
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
pred = [l.strip() for blk in open(f'{S}/pred_e142v2_X.sql', encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
def chk(a):
    s, g, db = a
    try: return a, bool(ex_correct(s, g, db))
    except Exception: return a, False
with ProcessPoolExecutor(max_workers=20) as ex:
    OK = dict(ex.map(chk, sorted({(pred[t], R[t]['gold'], R[t]['db_id']) for t in range(N)})))
DEP = [OK[(pred[t], R[t]['gold'], R[t]['db_id'])] for t in range(N)]
# 路由通道(部署栈第 9 个信息来源,约 70 轮)
ROUTE = {}
for l in open('src/runs/e140_route_det/traces.jsonl', encoding='utf-8'):
    t = json.loads(l)
    for q, r in enumerate(R):
        if str(r['dialog_id']) == str(t['dialog_id']) and r['turn_id'] == t['turn_id']: ROUTE[q] = t['pred_sql']; break
route_ok = {q: bool(ex_correct(s, R[q]['gold'], R[q]['db_id'])) for q, s in ROUTE.items() if s}
DD = dataset_dir('sparc'); EVA = Evaluator(); SCH = {}
def hard(t):
    db = R[t]['db_id']
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    try: return EVA.eval_hardness(get_sql(SCH[db], R[t]['gold']))
    except Exception: return 'unk'
HD = [hard(t) for t in range(N)]
print('(1) pass@k 曲线(每步贪心加入使 oracle 增加最多的候选)')
chosen = []; left = list(range(len(K)))
while left:
    best = max(left, key=lambda i: sum(any(ts(K[j], t) for j in chosen + [i]) for t in range(N)))
    chosen.append(best); left.remove(best)
    o = 100 * sum(any(ts(K[j], t) for j in chosen) for t in range(N)) / N
    print(f'  k={len(chosen)} +{NM[best]:<10} pass@k = {o:6.2f}')
o8 = sum(any(ts(k, t) for k in K) for t in range(N))
o9 = sum(any(ts(k, t) for k in K) or route_ok.get(t, False) for t in range(N))
print(f'  (含路由通道的 9 源 pass@9 = {100*o9/N:.2f};路由通道独有 {o9-o8} 轮)')
print(f'  部署 QM-TS(本口径)= {100*sum(DEP)/N:.2f};收割率 = 部署对 / pass@8 = {100*sum(DEP)/o8:.1f}%')
print('\n(2) 按难度:候选对的条数分布与投票收割')
print(f'{"难度":<8}{"轮":>5}{"8条全对":>9}{"部分对":>8}{"全错":>7}{"部分对里投票选对":>16}{"最强单链":>10}{"部署":>7}')
for h in ('easy', 'medium', 'hard', 'extra'):
    idx = [t for t in range(N) if HD[t] == h]
    n = [sum(ts(k, t) for k in K) for t in idx]
    allc = sum(1 for x in n if x == 8); none = sum(1 for x in n if x == 0); part = [t for t, x in zip(idx, n) if 0 < x < 8]
    best = max(100 * sum(ts(k, t) for t in idx) / len(idx) for k in K)
    print(f'{h:<8}{len(idx):>5}{100*allc/len(idx):>8.1f}%{100*len(part)/len(idx):>7.1f}%{100*none/len(idx):>6.1f}%'
          f'{100*sum(DEP[t] for t in part)/max(len(part),1):>15.1f}%{best:>10.1f}{100*sum(DEP[t] for t in idx)/len(idx):>7.1f}')
print('\n(3) 各候选的"独有正解"(其余 7 条全错、它对)按难度与深度分布 —— 互补从何而来')
print(f'{"候选":<12}{"独有":>5}' + ''.join(f'{h:>8}' for h in ('easy', 'medium', 'hard', 'extra')) + ''.join(f'{d:>7}' for d in ('首轮', '轮1', '轮2', '轮3+')) + f'{"被投票收割":>10}')
for n, k in zip(NM, K):
    u = [t for t in range(N) if ts(k, t) and not any(ts(x, t) for x in K if x != k)]
    hc = Counter(HD[t] for t in u); dc = Counter(('首轮', '轮1', '轮2', '轮3+')[min(R[t]['turn_id'], 3)] for t in u)
    print(f'{n:<12}{len(u):>5}' + ''.join(f'{hc[h]:>8}' for h in ('easy', 'medium', 'hard', 'extra'))
          + ''.join(f'{dc[d]:>7}' for d in ('首轮', '轮1', '轮2', '轮3+')) + f'{sum(DEP[t] for t in u):>10}')
