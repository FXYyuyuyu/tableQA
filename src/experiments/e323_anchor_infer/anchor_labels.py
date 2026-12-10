#!/usr/bin/env python3
"""e323 步骤 1a:gold 锚点标签(与之前各轮 gold 的 表+列 Jaccard 最大者;<0.2 = 无依赖)在 CoSQL / SParC train、dev 上的分布,
另给"结构基底"口径(之前哪一轮 gold 与当前 gold 组件差最小)对照，并抽样打印 CoSQL train 的"更早轮"。"""
import json, os, sys, random, re
from collections import Counter
sys.path[:0] = ['src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp


def feat(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return set()
    return {'T:' + t.name.lower() for t in a.find_all(exp.Table)} | {'C:' + c.name.lower() for c in a.find_all(exp.Column)}


def comps(sql):
    """子句级组件集合(去别名的规范串),用于"结构基底"距离。"""
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return set()
    out = set()
    for k in ('expressions', 'where', 'group', 'order', 'having', 'limit'):
        v = a.args.get(k)
        if v is None: continue
        for e in (v if isinstance(v, list) else [v]):
            s = re.sub(r'\b[tT]\d+\.', '', e.sql().lower()); out.add(k + ':' + s)
    out |= {'T:' + t.name.lower() for t in a.find_all(exp.Table)}
    return out


J = lambda a, b: len(a & b) / max(1, len(a | b))


def label(gs, j):
    g = feat(gs[j]); s = [J(g, feat(gs[h])) for h in range(j)]
    mx = max(s)
    return '无依赖' if mx < 0.2 else ('上一轮' if s[-1] >= mx - 1e-9 else '更早轮'), s


def label_struct(gs, j):
    g = comps(gs[j]); s = [J(g, comps(gs[h])) for h in range(j)]
    mx = max(s)
    return '无依赖' if mx < 0.2 else ('上一轮' if s[-1] >= mx - 1e-9 else '更早轮')


if __name__ == '__main__':
    random.seed(0); ex = []
    for ds in ('sparc', 'cosql'):
        for sp in ('train', 'dev'):
            D = load_dialogues(ds, sp); c = Counter(); agree = 0; n = 0
            for d in D:
                gs = [t['query'] for t in d['interaction']]
                for j in range(1, len(gs)):
                    a, s = label(gs, j); b = label_struct(gs, j); c[a] += 1; n += 1; agree += a == b
                    if ds == 'cosql' and sp == 'train' and a == '更早轮': ex.append((d, j, s))
            print(f'{ds} {sp}: 追问 {n} | ' + ' '.join(f'{k} {100*v/n:.1f}%' for k, v in c.most_common()) + f' | 与结构基底口径一致 {100*agree/n:.1f}%')
    print('\n=== CoSQL train 更早轮抽样 ===')
    for d, j, s in random.sample(ex, 12):
        print(f'--- db={d["database_id"]} j={j} Jaccard={[round(x,2) for x in s]}')
        for h in range(j + 1):
            t = d['interaction'][h]; print(f'  [{h}] {t["utterance"][:110]}\n      {t["query"][:150]}')
