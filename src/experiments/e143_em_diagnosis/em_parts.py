#!/usr/bin/env python3
"""e143:QM-EM 为什么弱 —— 在当前最好的确定性池(e141)上,找"执行正确(TS 对)但 EM 判错"的轮,
用官方评测器的同一套 rebuild + partial_scores 逐部件定位差异。"""
import json, os, sys, re
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
from eval.evaluation import (Evaluator, build_valid_col_units, rebuild_sql_val, rebuild_sql_col, build_foreign_key_map_from_json)
from eval.process_sql import get_schema, Schema, get_sql
from t2sql.genutil import ex_correct
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
pred = [l.strip() for blk in open(f'{S}/pred_e141p_X.sql', encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
assert len(pred) == N
DD = dataset_dir('sparc')
kmaps = build_foreign_key_map_from_json(os.path.join(DD, 'tables.json'))
ev = Evaluator()
cnt = Counter(); comp = Counter(); ex_comp = defaultdict(list)
for t in range(N):
    db = R[t]['db_id']; dbp = os.path.join(DD, 'database', db, db + '.sqlite')
    schema = Schema(get_schema(dbp))
    try: g = get_sql(schema, R[t]['gold'])
    except Exception: continue
    try: p = get_sql(schema, pred[t])
    except Exception: cnt['pred 无法解析'] += 1; continue
    km = kmaps[db]
    g = rebuild_sql_col(build_valid_col_units(g['from']['table_units'], schema), rebuild_sql_val(g), km)
    p = rebuild_sql_col(build_valid_col_units(p['from']['table_units'], schema), rebuild_sql_val(p), km)
    em = ev.eval_exact_match(p, g)
    ts = bool(ex_correct(pred[t], R[t]['gold'], db))
    cnt[('TS对' if ts else 'TS错') + '·' + ('EM对' if em else 'EM错')] += 1
    if ts and not em:
        bad = [k for k, v in ev.partial_scores.items() if v['f1'] < 1]
        for k in bad: comp[k] += 1
        key = '+'.join(sorted(bad)) or '(部件都对,但 FROM/JOIN 等未计入部件处不同)'
        ex_comp[key].append(t)
print('轮次四象限:', dict(cnt))
tot = cnt['TS对·EM错']
print(f'\n"执行正确但 EM 错" {tot} 轮({100*tot/N:.1f}%)—— 各部件不一致的次数:')
for k, v in comp.most_common(): print(f'  {k:<18} {v:>4}({100*v/max(tot,1):.0f}%)')
print('\n最常见的不一致组合与样例:')
for k, ts_ in sorted(ex_comp.items(), key=lambda kv: -len(kv[1]))[:6]:
    t = ts_[0]
    print(f'\n  [{len(ts_)} 轮] {k}\n    pred: {pred[t][:130]}\n    gold: {R[t]["gold"][:130]}')
json.dump({k: v for k, v in ex_comp.items()}, open('src/experiments/e143_em_diagnosis/em_fail_ts_ok.json', 'w'), ensure_ascii=False)
