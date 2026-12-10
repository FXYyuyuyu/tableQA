#!/usr/bin/env python3
"""e319 CoSQL 版(由 e142 build_bank_v2.py 生成:难例由 gold SQL 反推自足问句)。e142:补上"模型做错的难例"。对 e141 建库时未通过验证的 train 追问轮,把**正确 SQL**给模型,
让它反推出"与对话一致、且正好对应该 SQL"的自足问句(不得凭空添加对话里没有的信息)。
示例 = (上一轮问句, 上一轮 SQL, 追问) → (反推自足问句, gold SQL)。与 e141 已通过的 4091 条合并成 v2 库。"""
import json, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.structured import StructuredPrompter
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = 'src/experiments/e319_cosql_resources'
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
cfg = RunConfig.from_yaml('src/experiments/e139_pool_deterministic/e139_chainrw_b.yaml', run_name='_e142_bank')
PP = StructuredPrompter(cfg); DDL = {}
def ddl(db):
    if db not in DDL: DDL[db] = PP._pm.get_db_prompt(PP._args, db)
    return DDL[db]
SYS = ('You are given a turn of a multi-turn conversation about a database: the previous question, the SQL that '
       'answered it, the follow-up question, and the CORRECT SQL for the follow-up. Write ONE self-contained question '
       'that (a) means exactly what the follow-up means in this conversation, (b) can be understood without the '
       'conversation, and (c) is answered exactly by the correct SQL. Resolve every reference, carry over every '
       'condition, ordering and grouping the correct SQL keeps from the previous turn, and state what is asked for '
       '(all information / specific columns / a count). Do NOT add any condition or detail that is not implied by '
       'the conversation. Output one line: SELF-CONTAINED: <question>')
def call(msgs):
    body = json.dumps({'model': 'Qwen3-8B', 'messages': msgs, 'max_tokens': 200, 'temperature': 0,
                       'chat_template_kwargs': {'enable_thinking': False}}).encode()
    for _ in range(3):
        try:
            r = json.loads(op.open(urllib.request.Request('http://127.0.0.1:' + os.environ.get('RW_PORT', '8017') + '/v1/chat/completions', body,
                                                          {'Content-Type': 'application/json'}), timeout=180).read())
            return r['choices'][0]['message']['content'] or ''
        except Exception: pass
    return ''
ALL = [json.loads(l) for l in open(f'{SRC}/bank_all.jsonl', encoding='utf-8')]
OK = [r for r in ALL if r['ok']]; BAD = [r for r in ALL if not r['ok']]
print(f'e141 库:通过 {len(OK)},难例 {len(BAD)}', flush=True)
def work(r):
    body = (f'Database schema:\n{ddl(r["db"])}\n\nPrevious question: {r["prev_q"]}\nPrevious SQL: {r["prev_sql"]}\n'
            f'Follow-up question: {r["cur_q"]}\nCorrect SQL for the follow-up: {r["gold"]}')
    out = call([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': body}])
    m = re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$', out or '')
    if not m: return None
    q = dict(r); q['model_sc'] = r['sc']; q['model_sql'] = r['sql']; q['sc'] = m.group(1).strip(); q['src'] = 'reverse'
    return q
with ThreadPoolExecutor(max_workers=24) as ex:
    REV = [x for x in ex.map(work, BAD) if x]
for r in OK: r['src'] = 'verified'
print(f'反推成功 {len(REV)} / {len(BAD)}')
with open(f'{HERE}/bank_v2.jsonl', 'w', encoding='utf-8') as f:
    for r in OK + REV: f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open(f'{HERE}/bank_hard.jsonl', 'w', encoding='utf-8') as f:
    for r in REV: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'写出 bank_v2.jsonl({len(OK)+len(REV)} 条)与 bank_hard.jsonl({len(REV)} 条)')
