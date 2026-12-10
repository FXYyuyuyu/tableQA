#!/usr/bin/env python3
"""e211 失败反思经验库 v2(读出错链完整思考的尾部 5000 字 + 最终输出;其余同 e208)。原说明:e208 失败反思经验库(用户第 2 点):train 镜像集上 T1 池至少一条链答错的轮,把 schema、对话上下文(此前问句 + 此前各轮正确 SQL)、
当前问句、出错链的推理(去 think 后的分析行)与错误 SQL、正确 SQL 交给 Qwen3-8B(think),让它写出
MISTAKE / CAUSE / LESSON(不含本库表列名的通用教训;若正确 SQL 遵循的是标注习惯则写出该习惯)/ STEPS。
输出 bank.jsonl(可续跑)。用法:python build_bank.py [--workers 32]"""
import argparse, json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e184_sync_gate']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.llm.client import LLMClient
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
import j5 as J
from ask import items

OUT = 'src/experiments/e211_reflection_v2/bank_v2.jsonl'
SYS = ('You review a mistake made by a text-to-SQL system on one turn of a multi-turn conversation over a SQLite database. '
       'You get the database schema, the conversation so far with the correct SQL of the earlier turns, the current question, '
       'the system\'s reasoning and its wrong SQL, and the correct SQL. Compare them carefully and output exactly these lines:\n'
       'MISTAKE: what the wrong query does differently from the correct one (one sentence).\n'
       'CAUSE: which reasoning step went wrong - for example misreading what the answer should show, keeping or dropping a '
       'condition from earlier turns, putting a value on the wrong column, choosing the wrong table or join, wrong grouping or '
       'ordering (one sentence).\n'
       'LESSON: one general rule that avoids this mistake on other databases and other conversations. Do not mention the table, '
       'column or value names of this database. If the correct SQL follows an annotation habit rather than the literal wording '
       '(for example not showing a count that is only used for sorting, or returning all columns), state that habit as the rule.\n'
       'STEPS: 3-5 short numbered steps of reasoning from the question (and the conversation) to the correct query.')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=32); A = ap.parse_args()
    d = J.build('train'); keys = d['keys']; P = d['P']; META = d['META']
    Q = {k: (prev, q) for k, prev, q in items('train')}
    resp = {}
    for n, run in (('e055首轮池', 'e147_e055fp'), ('两步规划', 'e147_plan2'), ('编辑式', 'e147_edit'), ('O·e170槽', 'e170_shapefirst_vhfollow'),
                   ('e005', 'e147_e005'), ('A7', 'e179_opfirst_a7'), ('链式改写v2', 'e147_chainrw_v2'), ('编辑词表', 'e147_compedit')):
        for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); resp[(n, (str(t['dialog_id']), int(t['turn_id'])))] = (t['response'] or '').strip()   # e211:保留完整思考
    cfg = RunConfig.from_yaml('src/runs/e147_e055fp/config.yaml'); pr = make_prompter(cfg)
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT, encoding='utf-8'): done.add(tuple(json.loads(l)['key']))
    jobs = []
    for k in keys:
        wrong = [n for n in P if not d['lab'](n, k)]
        if not wrong or tuple(k) in done: continue
        g = defaultdict(list)
        for n in wrong:
            if d['SIG'][(n, k)] is not None: g[d['SIG'][(n, k)]].append(n)
        n0 = max(g[max(g, key=lambda s: len(g[s]))], key=lambda n: -P.index(n)) if g else wrong[0]
        prev, q = Q[k]
        ctx = '\n'.join(f'Q{i + 1}: {pq}\nCorrect SQL: {META[(k[0], i)]["gold"]}' for i, pq in enumerate(prev)) or '(this is the first question)'
        jobs.append(dict(key=list(k), db=META[k]['db'], prev_q=prev, q=q, gold=META[k]['gold'], wrong=d['SQ'][(n0, k)],
                         wrong_chain=n0, n_wrong=len(wrong), reasoning=resp.get((n0, k), '')[-5000:], ctx=ctx))
    print(f'待反思 {len(jobs)} 轮', flush=True)
    llm = LLMClient('Qwen3-8B', 'http://localhost:8017/v1', 'DUMMY', think=True)

    def one(j):
        user = (f'Database schema:\n{pr._pm.get_db_prompt(pr._args, j["db"])}\n\nConversation so far:\n{j["ctx"]}\n\n'
                f'Current question: {j["q"]}\n\nSystem reasoning (the end of its full thinking, then its final answer):\n{j["reasoning"]}\n\nWrong SQL: {j["wrong"]}\n\nCorrect SQL: {j["gold"]}')
        try: r = llm.chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': user}], max_tokens=4000, think=True)
        except Exception as e: r = ''
        txt = re.sub(r'(?s)^.*</think>', '', r or '')
        g = lambda lab: (re.search(rf'(?is)^\s*{lab}\s*:\s*(.+?)(?=^\s*(MISTAKE|CAUSE|LESSON|STEPS)\s*:|\Z)', txt, re.M) or [None, ''])[1].strip()
        return dict({a: j[a] for a in ('key', 'db', 'prev_q', 'q', 'gold', 'wrong', 'wrong_chain', 'n_wrong')},
                    mistake=g('MISTAKE'), cause=g('CAUSE'), lesson=g('LESSON'), steps=g('STEPS'))
    with open(OUT, 'a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=A.workers) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush()
            if i % 50 == 0: print(f'  {i}/{len(jobs)}', flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
