#!/usr/bin/env python3
"""e319 CoSQL 版(由 e141 build_bank.py 生成:CoSQL train 追问轮,拒绝采样只留与 gold 执行一致者;输出到本目录)。e141:在 train 上构造"改写示例库" —— 每条示例示范链式改写的两步:
  (上一轮自足问句, 上一轮 SQL, 追问) → (SELF-CONTAINED 自足问句, SQL)
用 gold SQL 做拒绝采样:只保留"由改写后的问句写出的 SQL 在 train 库上与 gold 执行一致"的条目。
不展开推理(便宜),一轮一次调用。"""
import json, os, re, sys, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.gen.paradigms import _CRW_SYS, _extract_sql
from t2sql import executor
HERE = os.path.dirname(os.path.abspath(__file__))
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
D = load_dialogues('cosql', 'train')
SYS = _CRW_SYS.format(sql_note=' (and the SQL that answered it)')
def schema_of(db):
    from mtsql.gen.prompt import make_prompter
    raise RuntimeError
from mtsql.config import RunConfig
cfg = RunConfig.from_yaml('src/experiments/e139_pool_deterministic/e139_chainrw_b.yaml', run_name='_e141_bank')
from mtsql.gen.structured import StructuredPrompter
PP = StructuredPrompter(cfg)
DDL = {}
def ddl(db):
    if db not in DDL: DDL[db] = PP._pm.get_db_prompt(PP._args, db)
    return DDL[db]
def call(msgs, mx=500):
    body = json.dumps({'model': 'Qwen3-8B', 'messages': msgs, 'max_tokens': mx, 'temperature': 0,
                       'chat_template_kwargs': {'enable_thinking': False}}).encode()
    for _ in range(3):
        try:
            r = json.loads(op.open(urllib.request.Request('http://127.0.0.1:' + os.environ.get('RW_PORT', '8017') + '/v1/chat/completions', body,
                                                          {'Content-Type': 'application/json'}), timeout=180).read())
            return r['choices'][0]['message']['content'] or ''
        except Exception: pass
    return ''
JOBS = []
for di, d in enumerate(D):
    db = d['database_id']
    for j in range(1, len(d['interaction'])):
        JOBS.append((di, j, db, d['interaction'][j-1]['utterance'], d['interaction'][j-1]['query'],
                     d['interaction'][j]['utterance'], d['interaction'][j]['query']))
print(f'train 追问轮 {len(JOBS)}', flush=True)
def work(a):
    di, j, db, pq, psql, cq, gold = a
    body = (f'Database schema:\n{ddl(db)}\n\nPrevious question (self-contained): {pq}\n'
            f'Previous SQL: {psql}\n\nCurrent question: {cq}')
    out = call([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': body}])
    m = re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$', out or '')
    sc = m.group(1).strip() if m else ''
    sql = _extract_sql(out)
    if not sc or not sql: return None
    e1, e2 = executor.run(sql, db), executor.run(gold, db)      # 修正:executor.run 要的是 db_id,不是路径
    ok = (e1.status == 'ok' and e2.status == 'ok'
          and sorted(map(tuple, e1.rows), key=repr) == sorted(map(tuple, e2.rows), key=repr)
          and len(e1.columns) == len(e2.columns))
    return dict(di=di, j=j, db=db, prev_q=pq, prev_sql=psql, cur_q=cq, sc=sc, sql=sql, gold=gold, ok=bool(ok))
import sys as _s
LIMIT = int(_s.argv[1]) if len(_s.argv) > 1 else 0
if LIMIT: JOBS = JOBS[:LIMIT]
with ThreadPoolExecutor(max_workers=24) as ex:
    res = [r for r in ex.map(work, JOBS) if r]
with open(f'{HERE}/bank_all.jsonl', 'w', encoding='utf-8') as f:     # 全部输出(含未通过)留作诊断
    for r in res: f.write(json.dumps(r, ensure_ascii=False) + '\n')
keep = [r for r in res if r['ok']]
print(f'生成 {len(res)},验证通过 {len(keep)}({100*len(keep)/max(len(res),1):.1f}%)')
with open(f'{HERE}/bank.jsonl', 'w', encoding='utf-8') as f:
    for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('写出 bank.jsonl')
