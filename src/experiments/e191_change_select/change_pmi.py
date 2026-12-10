#!/usr/bin/env python3
"""e191-2 变化点互信息(用户机制 2,prefill only):
  pmi(c) = log P(q_t | 上一轮 SQL p, 候选 c) − log P(q_t | p, p)   ("从 p 改成 c,用户会怎么追问",以"不改"为参照)
两种 p:own = 候选所在链自己的上一轮 SQL(与机制 1 的变化签名一致);sel = 简化数票选中的上一轮 SQL(轮内参照项为常数)。
只做追问争议轮。组代表:优先取上一轮答案 = 选中上一轮的成员(已选历史上),否则按写法先验。
输出 pmi_<split>.jsonl;分析 python change_pmi.py <split> analyze。"""
import json, os, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e189_noisy_channel', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
import score as S
from ask import items

OUT = 'src/experiments/e191_change_select'
HEAD = ('Below, a user is querying a database in a conversation. Their previous question was answered by the previous SQL query; '
        'their follow-up question changed it into the new SQL query.\nDatabase {db}: {sch}\n\n')


def prompt(db, prev_q, p, c):
    s = HEAD.format(db=db, sch=S.schema(db))
    s += 'Earlier questions:\n' + '\n'.join(f'{i + 1}. {x}' for i, x in enumerate(prev_q)) + '\n\n'
    return s + f'Previous SQL query: {p}\nNew SQL query: {c}\nThe follow-up question that asked for this change:'


def score_main(split):
    from upper import load
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    Q = {k: (prev, q) for k, prev, q in items(split)}
    rep = lambda mem, k: max(mem, key=lambda n: (FORM[(n, k)], -pool.index(n)))
    def groups(k):
        g = defaultdict(list)
        for n in pool:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        return g
    win = {}
    for k in keys:
        g = groups(k)
        win[k] = rep(g[max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s])))], k) if g else pool[0]
    jobs = []
    for k in keys:
        g = groups(k)
        if k[1] == 0 or len(g) < 2: continue
        pk = (k[0], k[1] - 1); psel = SQ[(win[pk], pk)]; selsig = SIG[(win[pk], pk)]
        prev, q = Q[k]
        for s, mem in g.items():
            onh = [n for n in mem if SIG[(n, pk)] == selsig]
            r = rep(onh or mem, k)
            jobs.append(dict(key=list(k), ok=bool(OK[(r, k)]), votes=len(mem), onh=len(onh), rep=r, c=SQ[(r, k)],
                             p_own=SQ[(r, pk)], p_sel=psel, db=META[k]['db'], prev=prev, q=q))
    print(f'{split}:追问争议轮组 {len(jobs)}', flush=True)
    cache = {}
    def lp(db, prev, p, c, q):
        key = (db, tuple(prev), p, c, q)
        if key not in cache: cache[key] = S.lp(prompt(db, prev, p, c), ' ' + q)
        return cache[key]
    def one(j):
        try:
            for v in ('own', 'sel'):
                p = j['p_' + v]
                j['raw_' + v] = lp(j['db'], j['prev'], p, j['c'], j['q'])
                j['ref_' + v] = lp(j['db'], j['prev'], p, p, j['q'])
                j['pmi_' + v] = j['raw_' + v] - j['ref_' + v]
        except Exception as e:
            j['err'] = str(e)[:200]
        return {a: j.get(a) for a in ('key', 'ok', 'votes', 'onh', 'rep', 'c', 'p_own', 'p_sel', 'raw_own', 'ref_own', 'pmi_own', 'raw_sel', 'ref_sel', 'pmi_sel')}
    with open(f'{OUT}/pmi_{split}.jsonl', 'w', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=32) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
            if i % 500 == 0: print(f'  {i}/{len(jobs)}', flush=True)
    print('完成', flush=True)


def analyze(split, fixed=None):
    R = defaultdict(list)
    for l in open(f'{OUT}/pmi_{split}.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if r.get('pmi_own') is None: continue
        R[tuple(r['key'])].append(r)
    n_all = {'train': 1233, 'dev': 1203}[split]
    print(f'## {split}:追问争议轮 {len(R)}')
    for V in ('pmi_own', 'raw_own', 'pmi_sel'):
        pairs = defaultdict(list); top = vote = nt = 0
        for k, gs in R.items():
            if not any(g['ok'] for g in gs) or all(g['ok'] for g in gs): continue
            nt += 1; top += max(gs, key=lambda g: g[V])['ok']; vote += max(gs, key=lambda g: g['votes'])['ok']
            for p in gs:
                if not p['ok']: continue
                for q in gs:
                    if q['ok']: continue
                    d = p[V] - q[V]; pairs['全部'].append(d)
                    pairs['同票' if p['votes'] == q['votes'] else ('正解组票少' if p['votes'] < q['votes'] else '正解组票多')].append(d)
                    if max(g['votes'] for g in gs) <= 4: pairs['低票层(最大组≤4)'].append(d)
        print(f'  {V}:有正有误 {nt} 轮,取最高分组 对 {top} / 数票 对 {vote}')
        for a in ('全部', '同票', '低票层(最大组≤4)', '正解组票少', '正解组票多'):
            ds = pairs[a]
            if ds: print(f'     {a:<14} 对数 {len(ds):>4}  AUC {np.mean([(d > 0) + 0.5 * (d == 0) for d in ds]):.3f}')
    grid = [fixed] if fixed else [(V, g, d) for V in ('pmi_own', 'pmi_sel') for g in (1, 2) for d in (0, 1, 2, 4, 8)]
    for V, g, d in grid:
        w = l = fire = 0
        for k, gs in R.items():
            o = sorted(gs, key=lambda x: -x['votes']); win = o[0]
            alts = [x for x in o[1:] if win['votes'] - x['votes'] <= g and x[V] - win[V] > d]
            if not alts: continue
            new = max(alts, key=lambda x: x[V]); fire += 1
            w += new['ok'] and not win['ok']; l += win['ok'] and not new['ok']
        print(f'   {V} 票差≤{g} 领先>{d:<3}:开火 {fire:>3} 改对 {w:>3} / 改错 {l:>3}  净 {w-l:+d}({100*(w-l)/n_all:+.2f}pp)')


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == 'analyze':
        analyze(sys.argv[1], (sys.argv[3], int(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else None)
    else:
        score_main(sys.argv[1])
