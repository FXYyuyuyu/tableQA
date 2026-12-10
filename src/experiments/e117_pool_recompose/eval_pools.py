#!/usr/bin/env python3
"""e117 指定池对照(收空版层次,描述性):现役池 / 去掉冗余检索变体 / 换入新路线 / 各种半展开半不展开组合。
另报:oracle(池中任一条对)、池内两两错误一致率、展开:不展开比例。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E

EXTRA = json.load(open(os.path.join(HERE, 'extra_channels.json'), encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
NAMES = [c['name'] for c in R[0]['cands']] + list(EXTRA)
IDX = {n: i for i, n in enumerate(NAMES)}
NOTHINK = {'e005_full_qwen', 'e007_mult_qwen', 'e117b_edit'}


def sig_job(a):
    sql, db = a
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols), cols)


SQ = [[c['sql'] or '' for c in r['cands']] + [EXTRA[n]['sql'].get(str(t), '') for n in EXTRA] for t, r in enumerate(R)]
TS = [[bool(c['ts']) for c in r['cands']] + [bool(EXTRA[n]['ts'].get(str(t), False)) for n in EXTRA] for t, r in enumerate(R)]
jobs = sorted({(SQ[t][i], R[t]['db_id']) for t in range(N) for i in range(len(NAMES))})
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(sig_job, jobs, chunksize=64))
SIG = [[(EX[(SQ[t][i], R[t]['db_id'])] or (None, None))[0] for i in range(len(NAMES))] for t in range(N)]
COL = [[(EX[(SQ[t][i], R[t]['db_id'])] or (None, None))[1] for i in range(len(NAMES))] for t in range(N)]
FRM = [[float(E.SIGN @ E.form(SQ[t][i])) for i in range(len(NAMES))] for t in range(N)]


def pick(t, sub):
    g = defaultdict(list)
    for i in sub:
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return sub[0]
    s = max(g, key=lambda s: (len(g[s]), -min(g[s]))); mem = g[s]
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv); top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def stats(sub):
    qm = 100 * sum(TS[t][pick(t, sub)] for t in range(N)) / N
    orc = 100 * sum(any(TS[t][i] for i in sub) for t in range(N)) / N
    ag = []
    for a, b in itertools.combinations(sub, 2):
        both_wrong_same = sum(1 for t in range(N) if (not TS[t][a]) and (not TS[t][b]) and SIG[t][a] == SIG[t][b])
        wrong_either = sum(1 for t in range(N) if (not TS[t][a]) or (not TS[t][b]))
        ag.append(both_wrong_same / max(wrong_either, 1))
    nt = sum(1 for i in sub if NAMES[i] in NOTHINK)
    return qm, orc, 100 * sum(ag) / len(ag), len(sub) - nt, nt


POOLS = {
    '现役 8 条(= 收空版 71.40)': ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
                             'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'NL_only'],
    '去掉两条 k 变体(6 条)': ['e055_retr_k6', 'e057_retr_embed', 'e005_full_qwen', 'e007_mult_qwen',
                        'e020_think_iso_retrieval', 'NL_only'],
    '去掉三条检索冗余(5 条)': ['e055_retr_k6', 'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'NL_only'],
    '6 条 + 编辑式': ['e055_retr_k6', 'e057_retr_embed', 'e005_full_qwen', 'e007_mult_qwen',
                 'e020_think_iso_retrieval', 'NL_only', 'e117b_edit'],
    '6 条 + 链接前置': ['e055_retr_k6', 'e057_retr_embed', 'e005_full_qwen', 'e007_mult_qwen',
                  'e020_think_iso_retrieval', 'NL_only', 'e117a_linkprune'],
    '6 条 + 两条新路线(8 条)': ['e055_retr_k6', 'e057_retr_embed', 'e005_full_qwen', 'e007_mult_qwen',
                        'e020_think_iso_retrieval', 'NL_only', 'e117a_linkprune', 'e117b_edit'],
    '半展开半不展开(4:4)': ['e055_retr_k6', 'e057_retr_embed', 'e020_think_iso_retrieval', 'e115b_first_pool_form',
                     'e005_full_qwen', 'e007_mult_qwen', 'NL_only', 'e117b_edit'],
    '现役 8 条把 e055 换成首轮池版': ['e115b_first_pool_form', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
                           'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'NL_only'],
    '全量最优(乐观,仅参考)': ['e054_retrieval', 'e056_retr_k8', 'e005_full_qwen', 'e007_mult_qwen', 'NL_only',
                      'e117a_linkprune', 'e117b_edit', 'e115b_first_pool_form'],
}
print(f"{'池':<28}{'条数':>4}{'QM-TS':>8}{'oracle':>8}{'两两同错率':>10}{'展开:不展开':>12}")
out = {}
for nm, ch in POOLS.items():
    sub = tuple(sorted(IDX[c] for c in ch))
    qm, orc, ag, th, nt = stats(sub)
    out[nm] = dict(qm=qm, oracle=orc, agree=ag, think=th, nothink=nt, members=ch)
    print(f'{nm:<30}{len(ch):>4}{qm:>8.2f}{orc:>8.2f}{ag:>9.1f}%{f"{th}:{nt}":>12}')
json.dump(out, open(os.path.join(HERE, 'eval_pools.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出 eval_pools.json')
