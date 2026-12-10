#!/usr/bin/env python3
"""e202-3 J5:借用状态编译链(e201_stcomp)的连接结构。胜出组代表与状态编译 SQL 除 FROM / JOIN(表与连接)外其余成分
(投影列名 / 聚合、WHERE 条件指纹、GROUP、ORDER、LIMIT、DISTINCT)都相同 → 可借用连接;统计借用后 对→错 / 错→对 与执行成功率。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e191_change_select']
import j5 as J
import change_vote as CV


def core(sql):
    c = CV.comps(sql)
    if c is None or 'setop' in c: return None
    fp = lambda xs: frozenset(CV._fp(x).split('#', 1)[1] + '#' + CV._fp(x).split('#')[0] for x in xs)
    return (frozenset(x.split('.')[-1] for x in CV.comps(sql)['sel']), fp(c['where']), frozenset(x.split('.')[-1] for x in c['group']),
            tuple(o for o, _ in c['order']), c['limit'])


d = J.build('train')
ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
SC = {}
for l in open('src/runs/e201_stcomp/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); SC[(str(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
c = Counter()
for k in d['keys']:
    P = d['P']; gr = defaultdict(list)
    for n in P:
        if d['SIG'][(n, k)] is not None: gr[d['SIG'][(n, k)]].append(n)
    if not gr: continue
    win = max(gr, key=lambda s: (len(gr[s]), -min(P.index(n) for n in gr[s])))
    rep = max(gr[win], key=lambda n: (d['FORM'][(n, k)], -P.index(n)))
    a = d['SQ'][(rep, k)]; b = SC.get(k, '')
    ca, cb = core(a), core(b)
    if ca is None or cb is None or ca != cb: continue
    if CV.comps(a)['tab'] == CV.comps(b)['tab'] and a.lower().count(' join ') == b.lower().count(' join '): continue
    wok = d['lab'](rep, k); sok = ND.get(f'e201_stcomp|{k[0]}|{k[1]}', False)
    c['仅连接不同'] += 1; c['胜出对'] += wok; c['状态编译对'] += sok
    c['借用 错→对'] += sok and not wok; c['借用 对→错'] += wok and not sok
print(dict(c))
