#!/usr/bin/env python3
"""e229 首轮专用反思(用户认可的方案 2):首轮没有上下文,错误集中在"问的是什么、答案应是什么形状"与词到库元素的对应。
对 e216 首轮失败库(535 条:全 train e055fp 首轮答错 + 镜像集 v1 首轮条目)重新反思,输出 ASKS / CUE / MISTAKE / RULE / NOISE,
并生成首轮注入渲染(问句 → 答案形状;错误 SQL;正确 SQL;规则)。输出 bank_first_v2.jsonl(可续跑)。"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.llm.client import LLMClient
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter

OUT = 'src/experiments/e229_first_reflect/bank_first_v2.jsonl'
SYS = ('You review a mistake made by a text-to-SQL system on a single, self-contained question over a SQLite database. '
       'You get the schema, the question, the system\'s reasoning (if available), its wrong SQL and the correct SQL. '
       'Most mistakes on such questions come from misreading what the question asks for (which entity and attributes to return, '
       'whether to count, list, group per item, pick the top item, or return all columns) or from mapping a word to the wrong table, column or value. '
       'Output exactly these lines:\n'
       'ASKS: what the question asks for - the answer target and its shape (for example: names of the X that ...; the number of X; '
       'for each Y the count of X; the single X with the largest Y; all information about X).\n'
       'CUE: the words of the question that decide this shape or operation (quote them).\n'
       'MISTAKE: what the wrong SQL does differently from the correct one (one sentence).\n'
       'RULE: one general rule of the form "When a question says ..., the query should ..." that avoids this mistake on other databases. '
       'Do not mention table, column or value names of this database. If the correct SQL follows an annotation habit rather than the literal '
       'wording (for example not showing a count that is only used for sorting), state that habit.\n'
       'NOISE: yes if the correct SQL contains something the question does not ask for or misses something it asks for (an annotation quirk), otherwise no.')
LABS = ('ASKS', 'CUE', 'MISTAKE', 'RULE', 'NOISE')


def main():
    B = [json.loads(l) for l in open('src/experiments/e216_first_bank/bank_first.jsonl', encoding='utf-8')]
    resp = {}
    for p in ('a', 'b'):
        for l in open(f'src/runs/e212_e055fp_full_{p}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l)
            if int(t['turn_id']) == 0: resp[f'full{p}{t["dialog_id"]}'] = re.sub(r'(?s)^.*</think>', '', t['response'] or '').strip()[-1500:]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding='utf-8'): done.add(tuple(json.loads(l)['key']))
    cfg = RunConfig.from_yaml('src/runs/e147_e055fp/config.yaml'); pr = make_prompter(cfg)
    llms = [LLMClient('Qwen3-8B', f'http://localhost:{p}/v1', 'DUMMY', think=True) for p in (8017, 8018)]
    jobs = [x for x in B if tuple(x['key']) not in done]
    print(f'待反思 {len(jobs)} 条', flush=True)

    def one(ix):
        i, x = ix
        rs = resp.get(x['key'][0], '')
        user = (f'Database schema:\n{pr._pm.get_db_prompt(pr._args, x["db"])}\n\nQuestion: {x["q"]}\n\n' +
                (f'System reasoning:\n{rs}\n\n' if rs else '') + f'Wrong SQL: {x["wrong"]}\n\nCorrect SQL: {x["gold"]}')
        try: r = llms[i % 2].chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], max_tokens=4000, think=True)
        except Exception: r = ''
        txt = re.sub(r'(?s)^.*</think>', '', r or '')
        alt = '|'.join(LABS)
        g = lambda lab: (re.search(rf'(?is)^\s*{lab}\s*:\s*(.+?)(?=^\s*({alt})\s*:|\Z)', txt, re.M) or [None, ''])[1].strip()
        y = {a: x[a] for a in ('key', 'db', 'prev_q', 'q', 'gold', 'wrong')}
        y.update({lab.lower(): g(lab) for lab in LABS})
        y['lesson'] = y['rule']                                  # 供 _lesson_block 的"有 lesson 才入库"过滤
        y['header'] = ('Lessons from mistakes made on similar questions in other databases '
                       '(what the question asks for, a wrong query, the correct query and the rule; use the rule, not their table names):\n')
        y['render'] = (f'- Question: {x["q"]}\n  It asks for: {" ".join(y["asks"].split())}\n  Wrong SQL: {x["wrong"]}\n'
                       f'  Correct SQL: {x["gold"]}\n  Rule: {" ".join(y["rule"].split())}\n')
        return y
    with open(OUT, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=48) as ex:
        for n, y in enumerate(ex.map(one, enumerate(jobs))):
            f.write(json.dumps(y, ensure_ascii=False) + '\n'); f.flush()
            if n % 50 == 0: print(f'  {n}/{len(jobs)}', flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
