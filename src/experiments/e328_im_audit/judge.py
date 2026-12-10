#!/usr/bin/env python3
"""e328 步骤 3:8B(think)盲判"每条 SQL 是否忠实回答当前问句"(不告诉哪条是 gold,顺序随机),
与人工判读(labels.json)对比:T(胜者错 gold 对)/ G(gold 不忠实)/ C(两者都可)。"""
import json, os, re, sys, random
from concurrent.futures import ThreadPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); sys.path[:0] = ['src']
from mtsql.llm.client import LLMClient
SYS = ('You check SQL answers to the CURRENT question of a multi-turn conversation over a SQLite database. You see the earlier questions '
       '(with the SQL that correctly answered them), the current question, and two candidate queries with what they return. Judge each '
       'candidate independently: is it a faithful answer to what the current question asks, given the conversation? Accept any reasonable '
       'reading and any equivalent way of writing it (extra or fewer display columns, ordering, DISTINCT or join style are fine when the '
       'question does not pin them down). Reject a candidate only when it answers a different question: wrong entity or table, a condition '
       'missing, added or changed, wrong aggregation or grouping, ignoring the clarification, or returning something the question did not ask for.\n'
       'Output exactly two lines:\nQUERY 1: FAITHFUL or WRONG - short reason\nQUERY 2: FAITHFUL or WRONG - short reason')


def parse(path):
    out = []
    for b in open(path).read().split('\n\n#####'):
        k = int(re.search(r'\[(\d+)\]', b).group(1)); prev = re.findall(r'前 Q: (.*)\n\s+G: (.*)', b)
        q = re.search(r'本 Q: (.*)', b).group(1); g = re.search(r'GOLD: (.*)\n\s+→ (.*)', b)
        w = re.search(r'★胜 .*?: (.*)\n\s+→ (.*)', b)
        if not w: w = re.search(r'簇 \d+ 票 .*?: (.*)\n\s+→ (.*)', b)
        out.append(dict(k=k, prev=prev, q=q, gold=g.group(1), grow=g.group(2), win=w.group(1), wrow=w.group(2)))
    return out


def ask(llm, x, rnd, flip=False):
    A = [('gold', x['gold'], x['grow']), ('win', x['win'], x['wrow'])]; rnd.shuffle(A)
    if flip: A = A[::-1]
    ctx = '\n'.join(f'Q{i + 1}: {q}\n  SQL: {s}' for i, (q, s) in enumerate(x['prev'])) or '(none)'
    body = f'Earlier turns:\n{ctx}\n\nCurrent question: {x["q"]}\n\n' + '\n\n'.join(f'Query {i + 1}: {s}\nReturns: {r}' for i, (_, s, r) in enumerate(A))
    r = llm.chat([{'role': 'system', 'content': SYS}, {'role': 'user', 'content': body}], max_tokens=3000, think=True) or ''
    r = re.sub(r'(?s)<think>.*?</think>', '', r)
    v = {}
    for i, (nm, _, _) in enumerate(A):
        m = re.search(rf'(?i)QUERY {i + 1}\s*:\s*(FAITHFUL|WRONG)', r); v[nm] = m.group(1).upper() if m else '?'
    return v


if __name__ == '__main__':
    D = 'src/experiments/e328_im_audit'; L = json.load(open(f'{D}/labels.json'))
    X = [('has', x) for x in parse(f'{D}/has_right.txt')] + [('none35', x) for x in parse(f'{D}/no_right.txt') if x['k'] <= 35]
    llm = LLMClient(model='Qwen3-8B', base_url='http://localhost:8017/v1', api_key='x')
    with ThreadPoolExecutor(16) as ex:
        V = list(ex.map(lambda a: ask(llm, a[1][1], random.Random(a[0])), enumerate(X)))
        V2 = list(ex.map(lambda a: ask(llm, a[1][1], random.Random(a[0]), True), enumerate(X)))
    from collections import Counter
    conf = Counter(); rows = []
    c2 = Counter()
    for (s, x), v, v2 in zip(X, V, V2):
        h = 'T' if x['k'] in L[s]['T'] else ('G' if x['k'] in L[s]['G'] else 'C')
        m = 'G' if v['gold'] == 'WRONG' else ('T' if v['win'] == 'WRONG' else 'C')
        g2 = v['gold'] == 'WRONG' and v2['gold'] == 'WRONG'; t2 = v['gold'] == v2['gold'] == 'FAITHFUL' and v['win'] == v2['win'] == 'WRONG'
        c2[(h, 'G2' if g2 else ('T2' if t2 else '-'))] += 1
        conf[(h, m)] += 1; rows.append(dict(set=s, k=x['k'], human=h, model=m, v=v, v2=v2))
    json.dump(rows, open(f'{D}/judge_rows.json', 'w'), ensure_ascii=False, indent=0)
    print('人工(行) × 模型(列):')
    for h in 'TGC': print(f'  {h}: ' + ' '.join(f'{m} {conf[(h, m)]:2d}' for m in 'TGC'))
    print('双序一致(G2 = 两次都判 gold 错;T2 = 两次都 gold 忠实且胜者错):')
    for h in 'TGC': print(f'  {h}: ' + ' '.join(f'{m} {c2[(h, m)]:2d}' for m in ('G2', 'T2', '-')))
