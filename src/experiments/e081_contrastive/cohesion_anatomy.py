#!/usr/bin/env python3
"""Q1:执行签名内聚度 93.9%,AST 内聚度只有 66.9% —— 为什么差这么多?

先厘清"内聚度"的定义:**一轮里所有 TS 正确的候选是否落在同一个等价类**。
两个关系粗细不同:AST 类几乎必然是执行签名的**细分**(同 AST ⇒ 同结果),所以
**细关系的内聚度在数学上不可能高于粗关系**;66.9 ≤ 93.9 是定义决定的,不是矛盾。
真正要回答的是:那 27pp 的差额具体是什么?本脚本拆开:
  a) 93.9% 的 6.1% 缺口来自哪里(执行失败/空 vs 真的不同签名)
  b) 正确候选的 AST 类数分布,以及它们的差异类型(是格式差异还是真的不同写法)
"""
import json, os, re, sys, hashlib
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
import sqlglot
from sqlglot import exp
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]


def ast_key(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return 'FAIL:' + re.sub(r'\s+', ' ', (sql or '').strip().lower())
    alias = {}
    for tb in t.find_all(exp.Table):
        if tb.alias: alias[tb.alias.lower()] = tb.name.lower()
    for col in t.find_all(exp.Column):
        tq = col.args.get('table')
        if tq is not None:
            nm = tq.name.lower(); col.set('table', exp.to_identifier(alias.get(nm, nm)))
    for tb in t.find_all(exp.Table): tb.set('alias', None)
    for w in list(t.find_all(exp.Where)):
        conj = []
        def flat(n):
            if isinstance(n, exp.And): flat(n.left); flat(n.right)
            else: conj.append(n)
        flat(w.this)
        if len(conj) > 1:
            conj.sort(key=lambda n: n.sql(dialect='sqlite').lower())
            cur = conj[0]
            for n in conj[1:]: cur = exp.And(this=cur, expression=n)
            w.set('this', cur)
    try: s = t.sql(dialect='sqlite', normalize=True, comments=False)
    except Exception: s = t.sql()
    return re.sub(r'\s+', ' ', s.strip().lower())


for r in R:
    for c in r['cands']:
        c['ast'] = ast_key(c['sql'] or '')

# ---------- a) 执行签名内聚度的 6.1% 缺口 ----------
print('=== a) 执行签名内聚度 93.9% 的缺口拆解(正确候选 ≥2 的轮)===')
tot = ok = by_none = by_diff = 0
diff_cases = []
for r in R:
    cor = [i for i in range(8) if r['cands'][i]['ts']]
    if len(cor) < 2: continue
    tot += 1
    sigs = {r['cands'][i]['sig'] for i in cor}
    if len(sigs) == 1: ok += 1
    elif None in sigs and len({s for s in sigs if s is not None}) <= 1: by_none += 1
    else:
        by_diff += 1; diff_cases.append(r)
print(f'  轮数 {tot}:同签名 {ok} ({100*ok/tot:.1f}%)  '
      f'因某个正确候选在 dev 库执行失败/空而无签名 {by_none} ({100*by_none/tot:.1f}%)  '
      f'真的落到不同签名 {by_diff} ({100*by_diff/tot:.1f}%)')
if diff_cases:
    r = diff_cases[0]
    cor = [i for i in range(8) if r['cands'][i]['ts']]
    print(f'\n  例(真不同签名):{r["question"][:60]}')
    for i in cor[:3]:
        e = executor.run(r['cands'][i]['sql'], r['db_id'])
        print(f'    [{NAMES[i]:22s}] {e.n_rows:4d}行 {len(e.columns)}列  {r["cands"][i]["sql"][:78]}')

# ---------- b) 正确候选的 AST 类数 ----------
print('\n=== b) 正确候选的 AST 类数分布(同上那批轮)===')
cnt = Counter(); pairs_kind = Counter()
for r in R:
    cor = [i for i in range(8) if r['cands'][i]['ts']]
    if len(cor) < 2: continue
    ks = {r['cands'][i]['ast'] for i in cor}
    cnt[len(ks)] += 1
print('  ' + '  '.join(f'{k}类 {cnt[k]}轮({100*cnt[k]/tot:.0f}%)' for k in sorted(cnt)))
print(f'  ⇒ 1 类 = {100*cnt[1]/tot:.1f}% 就是 AST 内聚度;'
      f'**AST 类是执行签名的细分,细关系内聚度不可能更高**')

# 差异类型:同签名但不同 AST 的正确候选对,差在哪
def struct(s):
    t = re.sub(r'\s+', ' ', (s or '').lower())
    return (int(t.count('select') > 1), int(' join ' in t), int(' in (' in t),
            int('exists' in t), int('distinct' in t), int(bool(re.search(r'\bgroup by\b', t))),
            len(re.findall(r'(?:from|join)\s+[a-z_]', t)))
LAB = ('子查询', 'JOIN', 'IN', 'EXISTS', 'DISTINCT', 'GROUP BY', '表数')
kinds = Counter(); n_pairs = 0
for r in R:
    cor = [i for i in range(8) if r['cands'][i]['ts']]
    if len(cor) < 2: continue
    for a in range(len(cor)):
        for b in range(a + 1, len(cor)):
            i, j = cor[a], cor[b]
            if r['cands'][i]['ast'] == r['cands'][j]['ast']: continue
            n_pairs += 1
            sa, sb = struct(r['cands'][i]['sql']), struct(r['cands'][j]['sql'])
            d = [LAB[k] for k in range(len(LAB)) if sa[k] != sb[k]]
            kinds['(仅措辞/列限定/顺序)' if not d else '+'.join(d)] += 1
print(f'\n=== 同轮两个正确候选 AST 不同时,差在哪({n_pairs} 对)===')
for k, v in kinds.most_common(10):
    print(f'  {k:34s} {v:5d}  {100*v/n_pairs:5.1f}%')
