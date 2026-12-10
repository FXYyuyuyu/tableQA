#!/usr/bin/env python3
"""e288 目标库合成示例(可部署:只用目标库 schema / 内容行,不碰 gold):8B(思考开)为每个库写 6 段 3 轮示范对话(问句 + SQLite),
覆盖过滤 / 连表 / 分组 / HAVING / 排序取前 / 嵌套 IN·NOT IN / INTERSECT·EXCEPT·UNION / 聚合,追问须依赖上一轮;
在原库执行,只保留整段 SQL 都能执行且结果非空的对话。输出 jsonl:{db, kind: first|follow, prev_q, prev_sql, cur_q, cur_sql}。
用法:gen_synth.py <split> <输出 jsonl> [库名,...]"""
import json, os, re, sqlite3, sys, time
from concurrent.futures import ThreadPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.llm.client import LLMClient
from mtsql.data.loader import load_dialogues
SYS = """You create example conversations for a text-to-SQL system. You are given a SQLite database schema with a few sample rows.
Write 6 realistic conversations of exactly 3 turns. In each conversation a user asks questions about the data, and every question is answered by one correct SQLite query.
Rules:
- Use only tables and columns that exist in the schema; join tables only along their foreign keys; use values that actually appear in the sample rows when filtering.
- Turn 2 and turn 3 must be follow-up questions that depend on the previous turn (refer to it with words like "those", "them", "of these", "what about", "how many are there", "also", "only"), e.g. refine a filter, change the requested columns, count or aggregate the previous result, sort it or take the top one, add a second condition with INTERSECT / EXCEPT or IN / NOT IN.
- Across the 6 conversations cover different structures: filters, joins, GROUP BY with aggregates, HAVING, ORDER BY with LIMIT, nested subqueries, set operations, COUNT / AVG / SUM / MAX / MIN.
Output format (nothing else):
Conversation 1
Q1: <question>
SQL1: <query>
Q2: <question>
SQL2: <query>
Q3: <question>
SQL3: <query>
Conversation 2
..."""


def run_ok(db, sql):
    p = os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')
    try:
        con = sqlite3.connect(f'file:{p}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 5 else 0, 10000)
        r = con.execute(sql).fetchmany(1); con.close(); return bool(r)
    except Exception: return False


def main():
    split, out = sys.argv[1], sys.argv[2]
    dbs = sys.argv[3].split(',') if len(sys.argv) > 3 else sorted({d['database_id'] for d in load_dialogues('sparc', split)})
    cfg = RunConfig.from_yaml(os.path.join(REPO, 'src/runs/e216_e055fp_firstA/config.yaml')); pr = make_prompter(cfg)
    llms = [LLMClient('Qwen3-8B', f'http://127.0.0.1:{p}/v1', 'DUMMY', think=True) for p in (8017, 8018)]
    done = set()
    if os.path.exists(out): done = {json.loads(l)['db'] for l in open(out)}
    todo = [db for db in dbs if db not in done]

    def one(ix):
        i, db = ix
        user = f'Database schema:\n{pr._pm.get_db_prompt(pr._args, db)}'
        try: txt = llms[i % 2].chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], max_tokens=7000, think=True) or ''
        except Exception: txt = ''
        txt = re.sub(r'(?s)^.*</think>', '', txt)
        items, nconv, nkeep = [], 0, 0
        for blk in re.split(r'(?im)^\s*conversation\s+\d+\s*$', txt)[1:]:
            qs = dict(re.findall(r'(?im)^\s*Q([123])\s*:\s*(.+?)\s*$', blk)); ss = dict(re.findall(r'(?im)^\s*SQL([123])\s*:\s*(.+?)\s*$', blk))
            turns = [(qs.get(str(j)), (ss.get(str(j)) or '').strip().rstrip(';')) for j in (1, 2, 3)]
            nconv += 1
            if not all(q and s for q, s in turns) or not all(run_ok(db, s) for q, s in turns): continue
            nkeep += 1
            items.append(dict(db=db, kind='first', prev_q='', prev_sql='', cur_q=turns[0][0], cur_sql=turns[0][1]))
            for j in (1, 2): items.append(dict(db=db, kind='follow', prev_q=turns[j - 1][0], prev_sql=turns[j - 1][1], cur_q=turns[j][0], cur_sql=turns[j][1]))
        return db, items, nconv, nkeep
    with open(out, 'a', encoding='utf-8') as f, ThreadPoolExecutor(32) as ex:
        for db, items, nc, nk in ex.map(one, enumerate(todo)):
            for x in items: f.write(json.dumps(x, ensure_ascii=False) + '\n')
            if not items: f.write(json.dumps(dict(db=db, kind='none'), ensure_ascii=False) + '\n')
            f.flush(); print(f'{db}:对话 {nc},保留 {nk}', flush=True)


if __name__ == '__main__':
    main()
