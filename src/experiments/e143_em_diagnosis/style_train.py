#!/usr/bin/env python3
"""e143-e:在 train 上学"标注写法偏好"打分器。
样本 = train 上执行正确(与 gold 结果一致)的候选;标签 = 它的 EM 是否对。
即专门学"执行已对时,什么写法更像标注"。特征全部来自 SQL 的 AST(不看问题、不看 gold)。"""
import json, os, re, sys, pickle
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp
from t2sql import executor
from eval.evaluation import Evaluator, build_valid_col_units, rebuild_sql_val, rebuild_sql_col, build_foreign_key_map_from_json
from eval.process_sql import get_schema, Schema, get_sql
HERE = os.path.dirname(os.path.abspath(__file__))
FEATS = ['n_tables', 'n_join', 'alias_T', 'count_star', 'count_col', 'count_distinct', 'select_distinct', 'order_limit',
         'agg_max_min', 'n_subq', 'in_subq', 'not_in', 'except_', 'select_star', 'n_select', 'group', 'having_count_star',
         'having_count_col', 'length', 'dq_literal', 'lower_kw']
def feat(s):
    f = dict.fromkeys(FEATS, 0.0)
    try: a = sqlglot.parse_one(s, read='sqlite')
    except Exception: return None
    f['n_tables'] = len({x.name.lower() for x in a.find_all(exp.Table)})
    f['n_join'] = len(list(a.find_all(exp.Join)))
    f['alias_T'] = float(bool(re.search(r'\bAS\s+T\d\b', s, re.I)))
    for c in a.find_all(exp.Count):
        arg = c.this
        if isinstance(arg, exp.Star): f['count_star'] += 1
        elif isinstance(arg, exp.Distinct): f['count_distinct'] += 1
        else: f['count_col'] += 1
    sel = a if isinstance(a, exp.Select) else a.find(exp.Select)
    if sel is not None:
        f['select_distinct'] = float(bool(sel.args.get('distinct')))
        f['select_star'] = float(any(isinstance(e, exp.Star) for e in sel.expressions))
        f['n_select'] = len(sel.expressions)
        f['group'] = float(bool(sel.args.get('group')))
        h = sel.args.get('having')
        if h:
            for c in h.find_all(exp.Count):
                f['having_count_star' if isinstance(c.this, exp.Star) else 'having_count_col'] += 1
    f['order_limit'] = float(bool(a.args.get('order')) and bool(a.args.get('limit')))
    f['agg_max_min'] = float(len(list(a.find_all(exp.Max))) + len(list(a.find_all(exp.Min))))
    f['n_subq'] = len(list(a.find_all(exp.Select))) - 1
    f['in_subq'] = float(any(isinstance(x, exp.In) and x.args.get('query') for x in a.find_all(exp.In)))
    f['not_in'] = float(bool(re.search(r'\bNOT\s+IN\b', s, re.I)))
    f['except_'] = float(bool(re.search(r'\bEXCEPT\b', s, re.I)))
    f['length'] = len(s) / 100.0
    f['dq_literal'] = float('"' in s)
    f['lower_kw'] = float(bool(re.search(r'\bcount\(|\bselect\b', s)))
    return [f[k] for k in FEATS]
DD = dataset_dir('sparc'); KM = build_foreign_key_map_from_json(os.path.join(DD, 'tables.json')); EVA = Evaluator(); SCH = {}
def em(s, g, db):
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    sc = SCH[db]
    try: gg = get_sql(sc, g); pp = get_sql(sc, s)
    except Exception: return None
    gg = rebuild_sql_col(build_valid_col_units(gg['from']['table_units'], sc), rebuild_sql_val(gg), KM[db])
    pp = rebuild_sql_col(build_valid_col_units(pp['from']['table_units'], sc), rebuild_sql_val(pp), KM[db])
    return bool(EVA.eval_exact_match(pp, gg))
def same(a):
    s, g, db = a
    e1, e2 = executor.run(s, db), executor.run(g, db)
    return a, (e1.status == 'ok' and e2.status == 'ok' and len(e1.columns) == len(e2.columns)
               and sorted(map(tuple, e1.rows), key=repr) == sorted(map(tuple, e2.rows), key=repr))
if __name__ == '__main__':
    D = load_dialogues('sparc', 'train')
    RUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
    rows = []
    for rn in RUNS:
        for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); di, j = int(t['dialog_id']), int(t['turn_id'])
            s = (t['pred_sql'] or '').strip()
            if s: rows.append((s, D[di]['interaction'][j]['query'], D[di]['database_id']))
    rows = sorted(set(rows))
    with ProcessPoolExecutor(max_workers=20) as ex: SAME = dict(ex.map(same, rows, chunksize=64))
    X, y = [], []
    for s, g, db in rows:
        if not SAME[(s, g, db)]: continue
        e = em(s, g, db); f = feat(s)
        if e is None or f is None: continue
        X.append(f); y.append(int(e))
    X = np.array(X); y = np.array(y)
    print(f'train 执行正确的候选 {len(y)} 条,其中 EM 对 {y.mean()*100:.1f}%')
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((X - mu) / sd, y)
    auc = cross_val_score(LogisticRegression(max_iter=2000), (X - mu) / sd, y, cv=5, scoring='roc_auc').mean()
    print(f'5 折 AUC(执行对的候选里区分 EM 对/错)= {auc:.3f}')
    for k, w in sorted(zip(FEATS, clf.coef_[0]), key=lambda kv: -abs(kv[1]))[:10]:
        print(f'  {k:<18} {w:+.2f}')
    pickle.dump(dict(clf=clf, mu=mu, sd=sd, feats=FEATS), open(f'{HERE}/style_model.pkl', 'wb'))
    print('写出 style_model.pkl')
