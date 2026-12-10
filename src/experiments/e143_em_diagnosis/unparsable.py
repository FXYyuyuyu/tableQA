#!/usr/bin/env python3
"""e143-b:官方评测器解析不了的提交 SQL —— 执行上对不对?卡在什么语法?"""
import json, os, sys, re
from collections import Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
from eval.process_sql import get_schema, Schema, get_sql
from t2sql.genutil import ex_correct
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
pred = [l.strip() for blk in open(f'{S}/pred_e141p_X.sql', encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
DD = dataset_dir('sparc')
bad = []
for t in range(len(R)):
    db = R[t]['db_id']; schema = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    try: get_sql(schema, pred[t])
    except Exception as e: bad.append((t, type(e).__name__ + ': ' + str(e)[:60]))
ts = {t: bool(ex_correct(pred[t], R[t]['gold'], R[t]['db_id'])) for t, _ in bad}
print(f'无法解析 {len(bad)} 轮,其中执行正确(TS 对){sum(ts.values())} 轮')
feat = Counter()
PAT = {'双引号标识符/字符串 "..."': r'"', 'LIKE': r'\bLIKE\b', 'CAST': r'\bCAST\b', 'CASE': r'\bCASE\b', '||': r'\|\|',
       'IS NULL / IS NOT NULL': r'\bIS\s+(NOT\s+)?NULL\b', '!=': r'!=', 'COUNT(DISTINCT': r'COUNT\s*\(\s*DISTINCT', 'EXISTS': r'\bEXISTS\b',
       'LEFT JOIN': r'\bLEFT\s+JOIN\b', 'AS 别名(列)': r'\bAS\s+\w+\s*(,|FROM)', '反引号': r'`', 'ROUND/ABS/SUBSTR 等函数': r'\b(ROUND|ABS|SUBSTR|LENGTH|STRFTIME|DATE|UPPER|LOWER)\s*\(',
       '算术表达式 +-*/ 在 SELECT': r'SELECT[^F]*[\+\-\*/][^F]*FROM', 'WITH/CTE': r'^\s*WITH\b', 'IN (值列表)': r"\bIN\s*\(\s*'"}
for t, e in bad:
    s = pred[t]
    hit = [k for k, p in PAT.items() if re.search(p, s, re.I)]
    for k in hit or ['(未匹配已知模式)']: feat[k] += 1
print('\n无法解析的 SQL 里出现的语法(可多选):')
for k, v in feat.most_common(): print(f'  {k:<26} {v}')
print('\n异常类型:', Counter(e.split(':')[0] for _, e in bad).most_common(5))
print('\n样例(TS 对的):')
for t, e in [x for x in bad if ts[x[0]]][:6]:
    print(f'  [{e}]\n    {pred[t][:150]}')
json.dump([t for t, _ in bad], open('src/experiments/e143_em_diagnosis/unparsable_turns.json', 'w'))
