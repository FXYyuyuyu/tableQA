#!/usr/bin/env python3
"""e167-D:换上 e057+形状 后,train 可翻盘带内仍错、且池有正解的轮:胜出簇与正解簇的投影差是什么(多列 / 少列 / 换列),
多出的列是什么(聚合 / id / 名称 / 其他),以及哪些链站在错的一边。零 GPU。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror', 'src/experiments/e164_flip_band']
import anatomy as A
import flip_band as F
import sqlglot
from sqlglot import exp

F.VARIANTS = {'e057+形状': ('e160_shape', 'e057首轮池', None)}


def proj(sql):
    try:
        t = sqlglot.parse_one(sql, read='sqlite'); s = t if isinstance(t, exp.Select) else t.find(exp.Select)
        return [e for e in s.expressions]
    except Exception: return None


def kind(e):
    if isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)): return '*'
    if e.find(exp.AggFunc): return '聚合'
    n = (e.alias_or_name or '').lower()
    if re.search(r'(^|_)id$|^id|code$', n): return 'id/代码'
    if 'name' in n: return '名称'
    return '其他属性'


def main():
    keys, OK, SIG, FORM = F.load_train()
    _, META, SQL, _ = A.load('train')
    pool = ['e057+形状' if n == 'e057首轮池' else n for n in A.NM]
    B = []
    for k in keys:
        c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
        if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.append(k)
    S = {}
    for l in open('src/runs/e160_shape/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); S[(str(t['dialog_id']), int(t['turn_id']))] = t['pred_sql']
    rel = Counter(); extra = Counter(); miss = Counter(); side = Counter(); first = Counter(); n = 0
    for k in B:
        if F.vote(pool, k, OK, SIG, FORM) or not any(OK[(m, k)] for m in pool): continue
        n += 1
        g = defaultdict(list)
        for m in pool:
            if SIG[(m, k)] is not None: g[SIG[(m, k)]].append(m)
        best = max(g, key=lambda s: (len(g[s]), -min(pool.index(m) for m in g[s])))
        right = max((s for s in g if any(OK[(m, k)] for m in g[s])), key=lambda s: len(g[s]))
        sq = lambda m: S[k] if m == 'e057+形状' else SQL[(m, k)]
        pw, pr = proj(sq(g[best][0])), proj(sq(g[right][0]))
        for m in g[best]: side[m] += 1
        first['首轮' if k[1] == 0 else '追问'] += 1
        if pw is None or pr is None: rel['无法解析'] += 1; continue
        kw, kr = Counter(kind(e) for e in pw), Counter(kind(e) for e in pr)
        if len(pw) > len(pr): rel['错方多列'] += 1; extra.update(kw - kr)
        elif len(pw) < len(pr): rel['错方少列'] += 1; miss.update(kr - kw)
        elif kw != kr: rel['同列数换类型'] += 1
        else: rel['投影同形(差在行)'] += 1
    print(f'换上 e057+形状 后 train 带内 错且池有正解 {n} 轮;首轮/追问 {dict(first)}')
    print('  投影关系:' + ' / '.join(f'{a} {b}' for a, b in rel.most_common()))
    print('  错方多出的列类型:' + ' / '.join(f'{a} {b}' for a, b in extra.most_common()))
    print('  错方缺的列类型:' + ' / '.join(f'{a} {b}' for a, b in miss.most_common()))
    print('  出现在错误胜出簇里的链:' + ' / '.join(f'{a} {b}' for a, b in side.most_common()))


if __name__ == '__main__':
    main()
