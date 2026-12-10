#!/usr/bin/env python3
"""e189 反向似然(noisy channel)J5:每个竞争组的代表 SQL 下,模型复述出用户本轮原问句的对数概率 log P(q_t | 上下文, SQL)。
同一轮各组的问句完全相同 ⇒ 总对数概率可直接比较,无需长度归一。只做 prefill(prompt_logprobs),不解码。
两种上下文:V0 = 此前各轮只给问句;V1 = 此前各轮问句 + 上一轮简化数票选中的 SQL(可部署,不看 gold)。
输出 scores_<split>.jsonl:每轮每组 {key, sig, rep, ok, votes, s0, s1}。用法:python score.py train|dev"""
import json, os, sys, threading
import requests
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
from upper import load
from ask import items

URL = 'http://localhost:8017'
_S = requests.Session(); _S.trust_env = False          # 不走环境代理
OUT = 'src/experiments/e189_noisy_channel'
T = {t['db_id']: t for t in json.load(open('data/sparc/tables.json'))}


def schema(db):
    t = T[db]; cols = defaultdict(list)
    for ti, c in t['column_names_original']:
        if ti >= 0: cols[ti].append(c)
    return '; '.join(f'{n}({", ".join(cols[i])})' for i, n in enumerate(t['table_names_original']))


HEAD = ('Below is a conversation in which a user asks questions about a database. Before each question, the SQL query that '
        'answers it is shown.\nDatabase {db}: {sch}\n\n')


def prompt(db, prev_q, prev_sql, sql, q):
    p = HEAD.format(db=db, sch=schema(db))
    for i, pq in enumerate(prev_q):
        if prev_sql is not None and i == len(prev_q) - 1:
            p += f'SQL: {prev_sql}\n'
        p += f'Question: {pq}\n\n'
    return p + f'SQL: {sql}\nQuestion:', ' ' + q


_NQ = {}; _L = threading.Lock()
def nq(q):
    with _L:
        if q in _NQ: return _NQ[q]
    n = _S.post(f'{URL}/tokenize', json=dict(model='Qwen3-8B', prompt=q)).json()['count']
    with _L: _NQ[q] = n
    return n


def lp(pre, q):
    r = _S.post(f'{URL}/v1/completions', json=dict(model='Qwen3-8B', prompt=pre + q, max_tokens=1, temperature=0,
                                                         prompt_logprobs=0)).json()
    pl = r['choices'][0]['prompt_logprobs'][-nq(q):]
    return sum(next(iter(d.values()))['logprob'] for d in pl)


def main():
    split = sys.argv[1]
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    Q = {k: (prev, q) for k, prev, q in items(split)}
    def groups(k):
        g = defaultdict(list)
        for n in pool:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        return g
    rep = lambda g, s, k: max(g[s], key=lambda n: (FORM[(n, k)], -pool.index(n)))
    win_sql = {}
    for k in keys:
        g = groups(k)
        if g:
            w = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s]))); win_sql[k] = SQ[(rep(g, w, k), k)]
        else:
            win_sql[k] = SQ[(pool[0], k)]
    jobs = []
    for k in keys:
        g = groups(k)
        if len(g) < 2: continue
        prev, q = Q[k]; db = META[k]['db']
        psql = win_sql.get((k[0], k[1] - 1)) if k[1] > 0 else None
        for s in g:
            r = rep(g, s, k)
            jobs.append(dict(key=list(k), sig=str(hash(s)), rep=r, ok=bool(OK[(r, k)]), votes=len(g[s]),
                             sql=SQ[(r, k)], db=db, prev=prev, q=q, psql=psql))
    print(f'{split}:争议轮组 {len(jobs)}', flush=True)

    def one(j):
        p0, q = prompt(j['db'], j['prev'], None, j['sql'], j['q'])
        p1, _ = prompt(j['db'], j['prev'], j['psql'], j['sql'], j['q'])
        try: j['s0'] = lp(p0, q); j['s1'] = lp(p1, q) if j['prev'] else j['s0']
        except Exception as e: j['s0'] = j['s1'] = None; j['err'] = str(e)[:200]
        return {a: j[a] for a in ('key', 'sig', 'rep', 'ok', 'votes', 'sql', 's0', 's1')}
    with open(f'{OUT}/scores_{split}.jsonl', 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=32) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
            if i % 500 == 0: print(f'  {i}/{len(jobs)}', flush=True)
    print('完成', flush=True)


if __name__ == '__main__':
    main()
