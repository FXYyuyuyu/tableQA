#!/usr/bin/env python3
"""e189 V2:SQL 在前,对"到本轮为止的全部问句"打分 log P(Q1..Qt | 库, SQL)。读 scores_<split>.jsonl 的组,补 s2 字段 → scores_<split>_v2.jsonl。"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e189_noisy_channel', 'src/experiments/e187_answer_type']
import score as S
from ask import items

H2 = ('Below is a SQL query over a database, followed by the conversation in which a user asked for it: the query answers the '
      'LAST question, taking the earlier questions into account.\nDatabase {db}: {sch}\n\nSQL: {sql}\nConversation:\n')


def main():
    split = sys.argv[1]
    Q = {k: prev + [q] for k, prev, q in items(split)}
    rows = [json.loads(l) for l in open(f'{S.OUT}/scores_{split}.jsonl', encoding='utf-8')]
    db = {}
    from upper import load
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    def one(r):
        k = (r['key'][0], int(r['key'][1]))
        pre = H2.format(db=META[k]['db'], sch=S.schema(META[k]['db']), sql=r['sql'])
        suf = ''.join(f'Q{i + 1}: {q}\n' for i, q in enumerate(Q[k]))
        try: r['s2'] = S.lp(pre, suf)
        except Exception as e: r['s2'] = None
        return r
    # 分词边界核对:整段分词的尾部 = 单独分词的后缀
    r0 = rows[0]; k0 = (r0['key'][0], int(r0['key'][1]))
    pre = H2.format(db=META[k0]['db'], sch=S.schema(META[k0]['db']), sql=r0['sql']); suf = ''.join(f'Q{i + 1}: {q}\n' for i, q in enumerate(Q[k0]))
    a = S._S.post(f'{S.URL}/tokenize', json=dict(model='Qwen3-8B', prompt=pre + suf)).json()['tokens']
    b = S._S.post(f'{S.URL}/tokenize', json=dict(model='Qwen3-8B', prompt=suf)).json()['tokens']
    print('分词边界一致' if a[-len(b):] == b else '分词边界不一致!', flush=True)
    with open(f'{S.OUT}/scores_{split}_v2.jsonl', 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=32) as ex:
        for r in ex.map(one, rows): f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('完成', flush=True)


if __name__ == '__main__':
    main()
