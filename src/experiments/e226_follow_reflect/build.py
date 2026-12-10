#!/usr/bin/env python3
"""e226 追问专用反思(用户:追问轮引入上下文,经验在"构造阶段"就应与首轮不同)。
输入 = e216 追问失败库(1929 条,全 train e055fp 追问答错轮)。每条给模型:此前各轮问句 + 正确 SQL、本轮问句、错误 SQL、正确 SQL,
以及 AST 算出的事实:正确 SQL / 错误 SQL 相对上一轮正确 SQL 各成分的改动(保留 / 增加 / 删除 / 替换)。要求按上下文关系输出:
RELATION / CUE / CARRY / MISTAKE / RULE / CONTEXT(该错误是否与上下文有关)/ NOISE(正确 SQL 是否含问句未要求之物)。
输出 bank_follow_ctx.jsonl(可续跑)。"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.llm.client import LLMClient
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from diag import comps
from build_banks import change

OUT = 'src/experiments/e226_follow_reflect/bank_follow_ctx.jsonl'
SYS = ('You review a mistake made by a text-to-SQL system on a FOLLOW-UP question of a multi-turn conversation over a SQLite database. '
       'A follow-up depends on the conversation: its correct query is usually built from the previous query by keeping some parts and changing others. '
       'You get the schema, the earlier questions with their correct SQL, the current follow-up, the wrong SQL, the correct SQL, and two computed facts: '
       'how the correct SQL and the wrong SQL each change the previous correct SQL. Focus on the relation between the follow-up and the conversation. '
       'Output exactly these lines:\n'
       'RELATION: how the follow-up relates to the previous turn, one of: narrow the previous result with a new condition / ask other attributes of the previous result / '
       'aggregate or count over the previous result / sort or pick top items of the previous result / replace a condition or entity of the previous question / '
       'combine with the previous result (union, intersection, exclusion) / a new question unrelated to the previous result.\n'
       'CUE: the words of the follow-up that signal this relation (quote them).\n'
       'CARRY: what the correct query keeps from the previous query and what it changes (tables, conditions, selected columns, grouping), in general terms.\n'
       'MISTAKE: what the wrong query kept or changed wrongly relative to the previous query (one sentence).\n'
       'RULE: one general rule of the form "When the previous query ... and the follow-up says ..., ..." that avoids this mistake in other databases. '
       'Do not mention table, column or value names of this database.\n'
       'CONTEXT: yes if the mistake is about using the conversation (keeping or changing parts of the previous query); no if it is a single-question mistake '
       '(wrong column or table for a word, wrong value, wrong function) that would happen even without the conversation.\n'
       'NOISE: yes if the correct SQL contains something the question does not ask for or misses something it asks for (an annotation quirk), otherwise no.')
LABS = ('RELATION', 'CUE', 'CARRY', 'MISTAKE', 'RULE', 'CONTEXT', 'NOISE')


def prev_golds():
    M = {}
    for p in ('a', 'b'):
        for l in open(f'src/runs/e212_e055fp_full_{p}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); M[(f'full{p}{t["dialog_id"]}', int(t['turn_id']))] = t['gold']
    for l in open('src/runs/e147_e055fp/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); M[(str(t['dialog_id']), int(t['turn_id']))] = t['gold']
    return M


def main():
    B = [json.loads(l) for l in open('src/experiments/e216_first_bank/bank_follow.jsonl', encoding='utf-8')]
    M = prev_golds()
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding='utf-8'): done.add(tuple(json.loads(l)['key']))
    cfg = RunConfig.from_yaml('src/runs/e147_e055fp/config.yaml'); pr = make_prompter(cfg)
    llms = [LLMClient('Qwen3-8B', f'http://localhost:{p}/v1', 'DUMMY', think=True) for p in (8017, 8018)]
    jobs = [x for x in B if tuple(x['key']) not in done]
    print(f'待反思 {len(jobs)} 条', flush=True)

    def one(ix):
        i, x = ix
        k = (x['key'][0], int(x['key'][1]))
        golds = [M.get((k[0], j)) for j in range(k[1])]
        pg = golds[-1] if golds else None
        P, G, W = comps(pg), comps(x['gold']), comps(x['wrong'])
        facts = (f'Correct SQL vs previous correct SQL: {change(P, G)}\nWrong SQL vs previous correct SQL: {change(P, W)}\n') if (P and G and W) else ''
        ctx = '\n'.join(f'Q{j + 1}: {q}\nCorrect SQL: {g}' for j, (q, g) in enumerate(zip(x['prev_q'], golds)))
        user = (f'Database schema:\n{pr._pm.get_db_prompt(pr._args, x["db"])}\n\nConversation so far:\n{ctx}\n\n'
                f'Current follow-up: {x["q"]}\n\nWrong SQL: {x["wrong"]}\n\nCorrect SQL: {x["gold"]}\n\n{facts}')
        try: r = llms[i % 2].chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], max_tokens=4000, think=True)
        except Exception: r = ''
        txt = re.sub(r'(?s)^.*</think>', '', r or '')
        alt = '|'.join(LABS)
        g = lambda lab: (re.search(rf'(?is)^\s*{lab}\s*:\s*(.+?)(?=^\s*({alt})\s*:|\Z)', txt, re.M) or [None, ''])[1].strip()
        y = {a: x[a] for a in ('key', 'db', 'prev_q', 'q', 'gold', 'wrong')}
        y['prev_gold'] = pg
        y.update({lab.lower(): g(lab) for lab in LABS})
        return y
    with open(OUT, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=48) as ex:
        for n, y in enumerate(ex.map(one, enumerate(jobs))):
            f.write(json.dumps(y, ensure_ascii=False) + '\n'); f.flush()
            if n % 100 == 0: print(f'  {n}/{len(jobs)}', flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
