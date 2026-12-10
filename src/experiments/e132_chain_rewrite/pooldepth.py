#!/usr/bin/env python3
"""e132 池级按深度分层(完整栈提交结果)+ 新候选与池内其他候选的相同率/独有正解。"""
import json, sys, itertools
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from t2sql.genutil import ex_correct
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
def load(p): return [l.strip() for blk in open(p, encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
P = {'e130(72.82)': load(f'{S}/pred_e132pa_Y.sql'), '+A 链式改写': load(f'{S}/pred_e132pa_X.sql'), '+B 链式+上轮SQL': load(f'{S}/pred_e132pb_X.sql')}
def chk(a):
    s, g, db = a
    try: return a, bool(ex_correct(s, g, db))
    except Exception: return a, False
jobs = sorted({(p[t], R[t]['gold'], R[t]['db_id']) for p in P.values() for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: OK = dict(ex.map(chk, jobs, chunksize=32))
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
IDX = {'首轮': [t for t in range(N) if R[t]['turn_id'] == 0], '轮1': [t for t in range(N) if R[t]['turn_id'] == 1],
       '轮2': [t for t in range(N) if R[t]['turn_id'] == 2], '轮3+': [t for t in range(N) if R[t]['turn_id'] >= 3]}
print(f'{"池(完整栈)":<18}' + ''.join(f'{k:>8}' for k in IDX) + f'{"IM-TS":>8}')
for nm, p in P.items():
    ok = [OK[(p[t], R[t]['gold'], R[t]['db_id'])] for t in range(N)]
    im = 100 * sum(all(ok[t] for t in v) for v in DLG.values()) / len(DLG)
    print(f'{nm:<20}' + ''.join(f'{100*sum(ok[t] for t in v)/len(v):>8.2f}' for v in IDX.values()) + f'{im:>8.2f}')
POOL = ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed', 'e121c_e005_local', 'e121d_e007_local', 'e129c_compedit_nothinkhist']
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    return a, (tuple(sorted(map(tuple, e.rows), key=repr)), len(e.columns))
NEW = ['e118b_rewrite', 'e132a_chainrw', 'e132b_chainrw_prevsql']
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in POOL + NEW for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
print(f'\n{"候选(第 8 槽)":<18}{"与其余 7 条平均相同率":>18}{"独有正解(其余 7 条全错)":>22}')
for k in NEW:
    ag = sum(sum(1 for t in range(N) if EXE[(sql(k, t), R[t]['db_id'])] is not None and EXE[(sql(k, t), R[t]['db_id'])] == EXE[(sql(o, t), R[t]['db_id'])]) / N for o in POOL) / len(POOL)
    solo = sum(1 for t in range(N) if ts(k, t) and not any(ts(o, t) for o in POOL))
    print(f'{k:<22}{100*ag:>14.1f}%{solo:>20}')
