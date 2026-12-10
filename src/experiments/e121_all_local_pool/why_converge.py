#!/usr/bin/env python3
"""Q1:首轮五通道为何趋同?分三步——示例是否真的不同 / 答案对示例是否敏感 / 趋同里有多少是"变对了"。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad'
CH = json.load(open(f'{S}/e115/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
FIRST = [t for t in range(N) if R[t]['turn_id'] == 0]
FOLLOW = [t for t in range(N) if R[t]['turn_id'] > 0]
# 五个检索通道:(名, 原版, 首轮池版, k, embed)
CHS = [('e055 词面k6', 'e115c_e055_local', 'e115b_first_pool_form', 6, False),
       ('e054 词面k4', 'e115g_e054_local', 'e115d_e054_fp', 4, False),
       ('e056 词面k8', 'e115h_e056_local', 'e115e_e056_fp', 8, False),
       ('e057 向量k6', 'e115i_e057_local', 'e120_e057_fp_embed', 6, True),
       ('e020 同构k2', 'e121b_e020_local', 'e121a_e020_fp', 2, False)]
def sq(n, t): return CH[n]['sql'].get(str(t), '') or ''
def ts(n, t): return bool(CH[n]['ts'].get(str(t), False))
def sj(a):
    sql, db = a
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols))
ALL = sorted({(sq(n, t), R[t]['db_id']) for _, a, b, _, _ in CHS for n in (a, b) for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EX = dict(ex.map(sj, ALL, chunksize=64))
sig = lambda n, t: EX[(sq(n, t), R[t]['db_id'])]

print('=== 步骤 1:首轮示例集合本身有多不同(修好 retrieve_first 之后)===')
from mtsql.planning.transition import TransitionIndex
from mtsql.data.loader import load_dialogues
ti = TransitionIndex('sparc'); dev = load_dialogues('sparc', 'dev')
fq = [d['interaction'][0]['utterance'] for d in dev]
assert len(fq) == len(FIRST), (len(fq), len(FIRST))
key = lambda e: (e['cur_q'], e['cur_sql'])
DS = {}
for nm, _, _, k, emb in CHS:
    DS[nm] = [{key(e) for e in ti.retrieve_first(q, k=k, form_bonus=0.2, embed=emb)} for q in fq]
pairJ = {}
for a, b in itertools.combinations([c[0] for c in CHS], 2):
    js = [len(x & y) / max(len(x | y), 1) for x, y in zip(DS[a], DS[b])]
    pairJ[(a, b)] = js
    print(f'  {a:<12} ↔ {b:<12} 平均 Jaccard {sum(js)/len(js):.3f}  完全不相交的轮 {100*sum(1 for j in js if j==0)/len(js):5.1f}%')

print('\n=== 步骤 2:原版(无首轮池)首轮提示词本来就一样吗 ===')
for a, b in itertools.combinations(range(5), 2):
    na, nb = CHS[a][1], CHS[b][1]
    ident = sum(1 for t in FIRST if sq(na, t).strip() == sq(nb, t).strip())
    same = sum(1 for t in FIRST if sig(na, t) is not None and sig(na, t) == sig(nb, t))
    print(f'  {CHS[a][0]:<12} ↔ {CHS[b][0]:<12} SQL 字面完全相同 {100*ident/len(FIRST):5.1f}%   执行结果相同 {100*same/len(FIRST):5.1f}%')

print('\n=== 步骤 3:示例不同 ⇒ 答案不同吗(首轮 vs 追问轮)===')
print(f'  {"通道对":<28}{"首轮·示例不相交轮":>18}{"其中答案仍相同":>16}{"追问轮答案相同":>16}')
for a, b in itertools.combinations(range(5), 2):
    na, nb = CHS[a][2], CHS[b][2]
    dj = [t for i, t in enumerate(FIRST) if pairJ[(CHS[a][0], CHS[b][0])][i] == 0]
    if not dj: continue
    sm = sum(1 for t in dj if sig(na, t) is not None and sig(na, t) == sig(nb, t))
    fo = sum(1 for t in FOLLOW if sig(na, t) is not None and sig(na, t) == sig(nb, t))
    print(f'  {CHS[a][0]+" ↔ "+CHS[b][0]:<28}{len(dj):>18}{100*sm/len(dj):>15.1f}%{100*fo/len(FOLLOW):>15.1f}%')

print('\n=== 步骤 4:趋同里有多少只是"一起变对了"(首轮)===')
for tag, idx in (('原版', 1), ('首轮池版', 2)):
    tot = bc = agr_wrong = n_wrong = 0
    for a, b in itertools.combinations(range(5), 2):
        na, nb = CHS[a][idx], CHS[b][idx]
        for t in FIRST:
            tot += 1
            if ts(na, t) and ts(nb, t): bc += 1
            else:
                n_wrong += 1
                if sig(na, t) is not None and sig(na, t) == sig(nb, t): agr_wrong += 1
    acc = sum(100 * sum(ts(c[idx], t) for t in FIRST) / len(FIRST) for c in CHS) / 5
    print(f'  {tag:<8} 首轮单链均值 {acc:5.2f}   "两边都对"的配对占 {100*bc/tot:5.1f}%'
          f'   非都对配对中答案相同 {100*agr_wrong/max(n_wrong,1):5.1f}%(共 {n_wrong} 对)')
