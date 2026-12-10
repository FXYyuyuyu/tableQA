#!/usr/bin/env python3
"""e187-L(用户第 5 点的收窄版,零 GPU):只用问句里"字面明说"的答案要求,不让模型解读。
线索(只看最后一问):count('how many' / 'number of' / 'count',排除 phone/id number)→ SELECT 含 COUNT;
avg('average' / 'mean',排除 above/below/than average)→ SELECT 含 AVG;each('for each' / 'each' / 'per' 且同时有统计线索)→ 有 GROUP BY;
topk('top N' / 'N highest…')→ LIMIT N;order('sort' / 'order' / 'ascending' / 'descending' / 'alphabetical')→ 有 ORDER BY。
先报每条线索在 gold 上的有效率(带线索时 gold 满足的比例);再在争议轮上模拟:胜出组违反某线索、票差 ≤ g 的组满足全部线索 → 改选。
用法:python lexical.py train|dev"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
from upper import load
import sqlglot
from sqlglot import exp

NUM = {'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}


def cues(q):
    q = ' ' + re.sub(r'\s+', ' ', q.lower()) + ' '
    c = {}
    if re.search(r'\bhow many\b|\bcount\b|(?<!phone )(?<!id )(?<!zip )\bnumber of\b', q): c['count'] = True
    if re.search(r'\baverage\b|\bmean\b', q) and not re.search(r'(above|below|than|over|under) (the )?(average|mean)', q): c['avg'] = True
    if ('count' in c or 'avg' in c) and re.search(r'\bfor each\b|\beach\b|\bper\b|\bevery\b', q): c['each'] = True
    m = re.search(r'\btop (\d+|' + '|'.join(NUM) + r')\b|\b(\d+|' + '|'.join(NUM) + r') (highest|lowest|largest|smallest|most|least|oldest|youngest|best|biggest)', q)
    if m:
        v = m.group(1) or m.group(2); c['topk'] = int(v) if v.isdigit() else NUM[v]
    if re.search(r'\bsort|\bsorted\b|\border(ed)? (by|them|the|it|in)\b|\bascending\b|\bdescending\b|\balphabetical', q): c['order'] = True
    return c


_C = {}
def sat(sql):
    if sql in _C: return _C[sql]
    try: t = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: t = None
    s = None if t is None else (t if isinstance(t, exp.Select) else t.find(exp.Select))
    if s is None: _C[sql] = None; return None
    sel = s.expressions
    lim = s.args.get('limit')
    try: lv = int(lim.expression.sql()) if lim is not None and lim.expression is not None else None
    except Exception: lv = -1
    v = dict(count=any(e.find(exp.Count) for e in sel), avg=any(e.find(exp.Avg) for e in sel), each=bool(s.args.get('group')),
             limit=lv, order=bool(s.args.get('order')))
    _C[sql] = v
    return v


def ok_with(c, f):
    if f is None: return None
    bad = []
    for k, val in c.items():
        if k == 'topk':
            if f['limit'] != val: bad.append(k)
        elif not f[k]: bad.append(k)
    return bad


def main():
    split = sys.argv[1]
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    Q = {}
    fn = 'answers_train_think_v2.jsonl' if split == 'train' else 'answers_dev_nothink.jsonl'
    for l in open(f'src/experiments/e187_answer_type/{fn}', encoding='utf-8'):
        t = json.loads(l); Q[(t['key'][0], int(t['key'][1]))] = t['q']
    # 1) 线索在 gold 上的有效率
    val = Counter()
    for k in keys:
        c = cues(Q[k]); f = sat(META[k]['gold'])
        if f is None: continue
        bad = ok_with(c, f)
        for cc in c: val[(cc, 'n')] += 1; val[(cc, 'ok')] += cc not in bad
    print(f'## {split}:线索在 gold 上的有效率(带线索的轮中 gold 满足的比例)')
    for cc in ('count', 'avg', 'each', 'topk', 'order'):
        print(f'   {cc:<6} 出现 {val[(cc, "n")]:>4} 轮,gold 满足 {100*val[(cc, "ok")]/max(val[(cc, "n")], 1):.1f}%')
    # 2) 争议轮改选模拟
    def groups(k):
        g = defaultdict(list)
        for n in pool:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        return g
    rep = lambda g, s, k: max(g[s], key=lambda n: (FORM[(n, k)], -pool.index(n)))
    for use in (('count',), ('avg',), ('each',), ('topk',), ('order',), ('count', 'avg', 'each', 'topk'), ('count', 'avg', 'each', 'topk', 'order')):
        for gmax in (1, 2, 8):
            w = l = fire = 0; ex = []
            for k in keys:
                g = groups(k)
                if len(g) < 2: continue
                c = {a: b for a, b in cues(Q[k]).items() if a in use}
                if not c: continue
                order_ = sorted(g, key=lambda s: (-len(g[s]), min(pool.index(n) for n in g[s])))
                win = order_[0]
                bw = ok_with(c, sat(SQ[(rep(g, win, k), k)]))
                if not bw: continue
                alts = [s for s in order_[1:] if len(g[win]) - len(g[s]) <= gmax and ok_with(c, sat(SQ[(rep(g, s, k), k)])) == []]
                if not alts: continue
                fire += 1; old = OK[(rep(g, win, k), k)]; new = OK[(rep(g, alts[0], k), k)]
                w += new and not old; l += old and not new
                if old != new: ex.append(('改对' if new else '改错', k, Q[k], SQ[(rep(g, win, k), k)], SQ[(rep(g, alts[0], k), k)]))
            print(f'   线索 {"+".join(use):<28} 票差≤{gmax}:开火 {fire:>3} 改对 {w:>3} / 改错 {l:>3}  净 {w-l:+d}({100*(w-l)/len(keys):+.2f}pp)')
            if gmax == 8 and len(use) == 5:
                for e in ex[:14]: print(f'      {e[0]} {e[1]} Q: {e[2]}\n         原: {e[3]}\n         新: {e[4]}')


if __name__ == '__main__':
    main()
