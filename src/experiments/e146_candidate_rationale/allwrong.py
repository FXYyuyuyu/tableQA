#!/usr/bin/env python3
"""e146-B:"8 条候选全错"的轮 —— 失败模式拆解(dev,描述性)。
维度:深度 / 难度 / 上一轮部署是否已错(级联)/ 与 gold 最接近的候选错在哪个 SQL 部件(官方 partial match)。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e146_candidate_rationale')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
from eval.evaluation import Evaluator, build_valid_col_units, rebuild_sql_val, rebuild_sql_col, build_foreign_key_map_from_json
from eval.process_sql import get_schema, Schema, get_sql
from t2sql.genutil import ex_correct
from concurrent.futures import ProcessPoolExecutor
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
K = ['e139_e055fp', 'e139_plan2', 'e139_edit', 'e138a_full_hist', 'e139_e005', 'e139_e007', 'e142_chainrw_bankv2', 'e137_bi_compedit']
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
pred = [l.strip() for blk in open(f'{S}/pred_e142v2_X.sql', encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
def chk(a):
    s, g, db = a
    try: return a, bool(ex_correct(s, g, db))
    except Exception: return a, False
with ProcessPoolExecutor(max_workers=20) as ex:
    OK = dict(ex.map(chk, sorted({(pred[t], R[t]['gold'], R[t]['db_id']) for t in range(N)})))
DEP = [OK[(pred[t], R[t]['gold'], R[t]['db_id'])] for t in range(N)]
DD = dataset_dir('sparc'); KM = build_foreign_key_map_from_json(os.path.join(DD, 'tables.json')); EVA = Evaluator(); SCH = {}
def parts(s, t):
    db = R[t]['db_id']
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    sc = SCH[db]
    try: g = get_sql(sc, R[t]['gold']); p = get_sql(sc, s)
    except Exception: return None, None
    hard = EVA.eval_hardness(g)
    g = rebuild_sql_col(build_valid_col_units(g['from']['table_units'], sc), rebuild_sql_val(g), KM[db])
    p = rebuild_sql_col(build_valid_col_units(p['from']['table_units'], sc), rebuild_sql_val(p), KM[db])
    EVA.eval_exact_match(p, g)
    return hard, {k: v['f1'] for k, v in EVA.partial_scores.items()}
AW = [t for t in range(N) if not any(ts(k, t) for k in K)]
print(f'8 条候选全错:{len(AW)} 轮 = {100*len(AW)/N:.1f}%(pass@8 = {100-100*len(AW)/N:.2f})')
dep = Counter(('首轮', '轮1', '轮2', '轮3+')[min(R[t]['turn_id'], 3)] for t in AW)
tot = Counter(('首轮', '轮1', '轮2', '轮3+')[min(R[t]['turn_id'], 3)] for t in range(N))
print('按深度(全错率):' + '  '.join(f'{d} {dep[d]}/{tot[d]}={100*dep[d]/tot[d]:.1f}%' for d in ('首轮', '轮1', '轮2', '轮3+')))
fu = [t for t in AW if R[t]['turn_id'] > 0]
casc = sum(1 for t in fu if not DEP[t - 1])
print(f'追问轮全错 {len(fu)} 轮中,上一轮部署已错(级联)的 {casc} 轮 = {100*casc/max(len(fu),1):.1f}%(全体追问轮该比例 {100*sum(1 for t in range(N) if R[t]["turn_id"]>0 and not DEP[t-1])/sum(1 for t in range(N) if R[t]["turn_id"]>0):.1f}%)')
H = Counter(); C = Counter(); nc = 0; combos = Counter()
for t in AW:
    best = None
    for k in K:
        h, p = parts(sql(k, t), t)
        if p is None: continue
        sc = sum(p.values())
        if best is None or sc > best[0]: best = (sc, h, p)
    if best is None: H['无法解析'] += 1; continue
    H[best[1]] += 1; nc += 1
    bad = sorted(k for k, v in best[2].items() if v < 1 and '(no' not in k)
    for k in bad: C[k] += 1
    combos['+'.join(bad) or '部件全对(差在 FROM/JOIN 或值)'] += 1
hall = Counter(parts(R[t]['gold'], t)[0] for t in range(N))
print('按难度(全错率):' + '  '.join(f'{h} {H[h]}/{hall[h]}={100*H[h]/max(hall[h],1):.1f}%' for h in ('easy', 'medium', 'hard', 'extra')))
print(f'\n与 gold 最接近的那条候选,错在哪些部件({nc} 轮,可多选):')
for k, v in C.most_common(): print(f'  {k:<10} {v:>4}({100*v/nc:.0f}%)')
print('\n最常见的错误组合:')
for k, v in combos.most_common(8): print(f'  {v:>4}  {k}')
json.dump(AW, open('src/experiments/e146_candidate_rationale/allwrong_turns.json', 'w'))
