#!/usr/bin/env python3
"""e339 用户 11-05 第 4 点：对比经验库。来源 = bank_full(e055fp 等在 SParC train 上答错的轮,与 P0 经验库同源,两数据集同用)。
过滤(确定性,不用模型判噪,见 e229/e330):错 SQL 与 gold 都能执行、gold 非空、去重后行集合不同、不是只差投影(任一方的列子集上行多重集相等)。
原因由 8B 写:看问句 + 错 SQL + 两边执行结果,解释"这条 SQL 为什么不符合这个问题",禁止写规则 / 建议 / 改法;含规则词的丢弃。
输出 contrast_bank.jsonl(带 render/header,structured._lesson_block 直接可用)。用法:build_contrast.py [--dry]"""
import os, re, sys, json, sqlite3
from collections import Counter
from itertools import permutations
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
D = 'src/experiments/e339_diverse_prompts'
SYS = ('You review one SQL query written for one question. You are shown the question (with the conversation before it), a WRONG query written for it and what it returned, '
       'and the CORRECT query and what it returned.\n'
       'Say why the WRONG query does not fit THIS question: point at the specific clause of the wrong query and the specific words of the question it conflicts with, and say what the '
       'wrong query actually returns compared with what this question asks for.\n'
       'Do NOT state a general rule or advice. Do not use the words always, never, should, must, avoid, remember, ensure or "make sure". Do not describe how to fix the query. At most two sentences.\n'
       'Output one line: WHY: ...')
RULE = re.compile(r'\b(always|never|should|must|avoid|remember|ensure|make sure|in general|generally|best practice)\b', re.I)
HEADER = ('Contrast cases from other databases. Each shows a query written for a similar question that does not answer it, why it does not fit that question, and the correct query. '
          'Use them to check your own query against the words of the current question; do not copy their table or column names:\n')


def run(a):
    sql, db = a
    try:
        con = sqlite3.connect(f'file:{db_path("sparc", db)}?mode=ro', uri=True); con.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        n = [0]
        def tick():
            n[0] += 1; return 1 if n[0] > 400 else 0
        con.set_progress_handler(tick, 100000)
        cur = con.execute(sql); rows = cur.fetchmany(5000); con.close()
        return a, (rows, len(cur.description or []))
    except Exception:
        return a, None


def cover(big, small):
    if big[1] < small[1] or big[1] > 6 or len(big[0]) != len(small[0]) or not small[0]: return False
    t = Counter(tuple(map(str, r)) for r in small[0])
    return any(Counter(tuple(str(r[i]) for i in p) for r in big[0]) == t for p in permutations(range(big[1]), small[1]))


def prev(r):
    if r is None: return '(execution error)'
    return f'{len(r[0])} rows; first rows: ' + '; '.join(str(tuple(x))[:80] for x in r[0][:3])


def main():
    B = [json.loads(l) for l in open('src/experiments/e212_full_bank/bank_full.jsonl', encoding='utf-8')]
    jobs = sorted({(x['wrong'] or '', x['db']) for x in B} | {(x['gold'], x['db']) for x in B})
    with ProcessPoolExecutor(8) as ex: R = dict(ex.map(run, jobs, chunksize=32))
    C = Counter(); K = []; seen = set()
    for x in B:
        w, g = R[(x['wrong'] or '', x['db'])], R[(x['gold'], x['db'])]
        if not w or not g: C['执行失败'] += 1; continue
        if not g[0]: C['gold 空'] += 1; continue
        if {tuple(map(str, r)) for r in w[0]} == {tuple(map(str, r)) for r in g[0]}: C['行集合相同(只差重复 / 顺序)'] += 1; continue
        if cover(w, g) or cover(g, w): C['只差投影'] += 1; continue
        if (x['db'], x['q']) in seen: C['重复'] += 1; continue
        seen.add((x['db'], x['q'])); K.append(x); C['保留'] += 1
    print(f'bank_full {len(B)} → {dict(C)};保留中首轮 {sum(not x["prev_q"] for x in K)}', flush=True)
    if '--dry' in sys.argv:
        return
    from mtsql.llm.client import LLMClient
    from mtsql.config import RunConfig
    from mtsql.gen.prompt import make_prompter
    cfg = RunConfig.from_yaml('src/runs/e318t_plan1/config.yaml'); pr = make_prompter(cfg)
    ports = [int(p) for p in os.environ.get('PORTS', '8017').split(',')]
    llms = [LLMClient('Qwen3-8B', f'http://localhost:{p}/v1', 'DUMMY', think=True) for p in ports]

    def one(ix):
        i, x = ix
        ctx = '\n'.join(f'Q{k + 1}: {q}' for k, q in enumerate(x['prev_q'])) or '(this is the first question)'
        u = (f'Database schema:\n{pr._pm.get_db_prompt(pr._args, x["db"])}\n\nConversation so far:\n{ctx}\n\nQuestion: {x["q"]}\n\n'
             f'WRONG query: {x["wrong"]}\nIt returned: {prev(R[(x["wrong"], x["db"])])}\n\nCORRECT query: {x["gold"]}\nIt returned: {prev(R[(x["gold"], x["db"])])}')
        try: r = llms[i % len(llms)].chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': u}], max_tokens=3000, think=True)
        except Exception: r = ''
        t = re.sub(r'(?s)^.*</think>', '', r or '').strip()
        m = re.search(r'(?is)WHY\s*:\s*(.+)', t)
        return dict(x, why=' '.join(m.group(1).split()) if m else '')
    O = open(f'{D}/contrast_raw.jsonl', 'w', encoding='utf-8'); F = open(f'{D}/contrast_bank.jsonl', 'w', encoding='utf-8'); c = Counter()
    with ThreadPoolExecutor(32 * len(ports)) as ex:
        for n, y in enumerate(ex.map(one, enumerate(K))):
            O.write(json.dumps(y, ensure_ascii=False) + '\n'); O.flush()
            if not y['why']: c['无输出'] += 1; continue
            if RULE.search(y['why']): c['含规则词丢弃'] += 1; continue
            c['入库'] += 1
            fu = f' (follow-up to: {y["prev_q"][-1]})' if y['prev_q'] else ''
            e = dict(key=y['key'], db=y['db'], prev_q=y['prev_q'], q=y['q'], gold=y['gold'], wrong=y['wrong'], why=y['why'], lesson=y['why'], header=HEADER,
                     render=f'- Question: {y["q"]}{fu}\n  Wrong SQL: {y["wrong"]}\n  Why it does not fit this question: {y["why"]}\n  Correct SQL: {y["gold"]}\n')
            F.write(json.dumps(e, ensure_ascii=False) + '\n'); F.flush()
            if n % 100 == 0: print(f'  {n}/{len(K)} {dict(c)}', flush=True)
    print('完成', dict(c), flush=True)


if __name__ == '__main__':
    main()
