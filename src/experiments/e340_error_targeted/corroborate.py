#!/usr/bin/env python3
"""e340 第 2 点:gold 互证。对"e055fp 全量单链没答对"的 train 轮(经验库 / 对比库 / 示例库的可疑来源),给 gold 历史,用 4 个关 think 的不同视图各独立重推一次,
看能否复现 gold 的 TS 结果。能复现 = 难但公平,保留;都不能 = 疑似 gold 错 / 标注习惯,从各库剔除。不用模型判 gold,只看执行结果。用法:corroborate.py <sparc|cosql> <端口>"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from types import SimpleNamespace as NS
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e278_train_testsuite']
from mtsql.data.loader import load_dialogues
from mtsql.planning.transition import _dk
from mtsql.llm.client import LLMClient
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.gen.parser import extract_sql_block
from mtsql.gen.paradigms import _fl_db_view
import tsjudge as TJ
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
ds, port = sys.argv[1], sys.argv[2]
OUT = f'src/experiments/e340_error_targeted/corrob_{ds}.jsonl'
EN = 'You write SQLite queries. Given the database schema and the conversation so far, write one SQL query that answers the last question. Answer with one line only: SQL: <query>'
ZH = '你负责写 SQLite 查询。根据数据库结构和此前的对话,写一条回答最后一个问题的 SQL。只输出一行:SQL: <查询>'
V = [('ddl', 0.0, EN), ('mv', 0.0, EN), ('zh', 0.0, ZH), ('ddl_t', 0.7, EN)]


def main():
    Dl = load_dialogues(ds, 'train')
    drop = set(json.load(open(f'src/experiments/e330_clean_resources/drop_selfver_{ds}.json')))
    bank = {tuple(map(str, x['key'])) for x in map(json.loads, open('src/experiments/e212_full_bank/bank_full.jsonl'))} if ds == 'sparc' else set()
    J = []
    for i, d in enumerate(Dl):
        for j, it in enumerate(d['interaction']):
            if _dk(it['utterance'], it['query']) in drop or (str(i), str(j)) in bank:
                J.append(dict(key=[str(i), j], db=d['database_id'], q=it['utterance'], gold=it['query'], hist=[(a['utterance'], a['query']) for a in d['interaction'][:j]]))
    done = {tuple(x['key']) for x in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    J = [x for x in J if tuple(x['key']) not in done]
    print(f'{ds} 待互证 {len(J)} 轮(已完成 {len(done)})', flush=True)
    cfg = RunConfig.from_yaml('src/runs/e318t_plan1/config.yaml'); pr = make_prompter(cfg)
    mv = NS(schema_mode='mschema', schema_shuffle=True, schema_profile=False)
    llm = LLMClient('Qwen3-8B', f'http://localhost:{port}/v1', 'DUMMY', think=False)

    def one(x):
        out = []
        for nm, temp, sys_ in V:
            sch = _fl_db_view(mv, pr, x['db']) if nm == 'mv' else pr._pm.get_db_prompt(pr._args, x['db'])
            h = '\n'.join(f'Q{k + 1}: {q}\nSQL{k + 1}: {g}' for k, (q, g) in enumerate(x['hist'])) or '(none)'
            u = f'Database schema:\n{sch}\n\nConversation so far:\n{h}\n\nLast question: {x["q"]}'
            try: r = llm.chat([{'role': 'system', 'content': sys_}, {'role': 'user', 'content': u}], max_tokens=600, temperature=temp, top_p=0.95 if temp else 1, think=False)
            except Exception: r = ''
            s = extract_sql_block(re.sub(r'(?is)^.*</think>', '', r or '').replace('SQL：', 'SQL:'))
            out.append(s)
        return dict(key=x['key'], db=x['db'], q=x['q'], gold=x['gold'], sqls=out)

    F = open(OUT, 'a', encoding='utf-8')
    with ThreadPoolExecutor(48) as ex:
        for n, y in enumerate(ex.map(one, J)):
            F.write(json.dumps(y, ensure_ascii=False) + '\n'); F.flush()
            if n % 300 == 0: print(f'  {n}/{len(J)}', flush=True)
    print('生成完成', flush=True)


if __name__ == '__main__':
    main()
