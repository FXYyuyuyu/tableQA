#!/usr/bin/env python3
"""e177-2:① 继承条件丢失(条件键 = 运算符 + 不带表前缀的列名 + 取值);② 操作错中缺 / 多的成分(A3 vs B vs 链改);③ "同结构同对象却错"的例子。train 镜像。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e176_op_first', 'src/experiments/e177_a3_followup', 'src/experiments/e163_first_error']
import anatomy as A
import flip_band as F
from repair_mirror import rep
from j5 import comps
from diag import classify
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues
OPS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In, exp.Between)


def ckeys(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    out = set()
    for w in t.find_all(exp.Where):
        for n in w.find_all(*OPS):
            cols = tuple(sorted(c.name.lower() for c in n.find_all(exp.Column)))
            vals = tuple(sorted(str(l.this).lower().strip() for l in n.find_all(exp.Literal)))
            if cols: out.add((type(n).__name__, cols, vals))
    return frozenset(out)


V = {'A1': 'e176_opfirst_a1', 'A3': 'e176_opfirst_a3', 'B': 'e175_opsfirst'}
F.VARIANTS = {v: (rn, A.NM[0], None) for v, rn in V.items()}
keys, OK, SIG, FORM = F.load_train()
_, META, SQL, _ = A.load('train')
S = {}
for v, rn in V.items():
    d = {}
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
    with ProcessPoolExecutor(max_workers=16) as ex:
        S[v] = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
    if v == 'A3': RESP = {k: re.sub(r'(?s)<think>.*?</think>', '', d[k].get('response') or '') for k in keys}
for n in ('e055首轮池', '链式改写v2'): S[n] = {k: SQL[(n, k)] for k in keys}
mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); Dl = load_dialogues('sparc', 'train')
Q = {k: Dl[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
uk = [k for k in keys if k[1] > 0]
print('## ① 继承条件丢失(上一轮本链正确;gold 本轮保留了上一轮 gold 的条件)')
for n in S:
    tot = drop = 0
    for k in uk:
        p = (k[0], k[1] - 1)
        if not OK[(n, p)]: continue
        g, gp, pr = ckeys(META[k]['gold']), ckeys(META[p]['gold']), ckeys(S[n][k])
        if not g or not gp or pr is None: continue
        inh = g & gp
        if not inh: continue
        tot += 1; drop += bool(inh - pr)
    print(f'  {n:<12} 需继承条件 {tot},丢了至少一条 {drop}({100*drop/max(tot,1):.1f}%)')
print('## ② 追问"操作错"(非级联)中,相对 gold 缺 / 多的成分')
for n in ('A3', 'B', '链式改写v2'):
    miss = Counter(); extra = Counter(); m = 0
    for k in uk:
        if OK[(n, k)] or not OK[(n, (k[0], k[1] - 1))]: continue
        cp, cg = comps(S[n][k]), comps(META[k]['gold'])
        if cp is None or cg is None or cp == cg: continue
        m += 1; miss.update(cg - cp); extra.update(cp - cg)
    print(f'  {n:<10} {m} 轮;缺:' + ' '.join(f'{a}{b}' for a, b in miss.most_common(7)) + ' | 多:' + ' '.join(f'{a}{b}' for a, b in extra.most_common(7)))
print('## ③ A3 "同结构同对象却错"的例子')
ex = [k for k in uk if not OK[('A3', k)] and classify(S['A3'][k], META[k]['gold'], OK[('A3', (k[0], k[1] - 1))]) == '其他(同结构同对象)']
for k in ex[:14]:
    print(f'  Q: {Q[k][:90]}\n     GOLD: {META[k]["gold"][:150]}\n     A3  : {S["A3"][k][:150]}\n     B 对={OK[("B", k)]}')
