#!/usr/bin/env python3
"""e281 用户问题 1:集合运算与排序方向的写法习惯 —— 生成端是否有空间(train = 自造测试库口径;dev = 官方)。
(A) gold 用 INTERSECT/EXCEPT/UNION 的轮:候选写成集合运算 vs 不是,测试库正确率;gold 不用时反过来;
(B) 问句线索 → gold 用集合运算的比例 vs 候选用集合运算的比例;
(C) gold 有 ORDER BY 且问句无方向词时 gold 升序的比例、候选写 DESC 的比例及其正确率。"""
import json, os, re, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train')]
import sel as S
import sqlglot
from sqlglot import exp


def setop(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    return bool(a.find(exp.Intersect) or a.find(exp.Except) or a.find(exp.Union)) if a is not None else None


def order_dir(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    o = a.find(exp.Order) if a is not None else None
    if o is None: return None
    return 'DESC' if any(x.args.get('desc') for x in o.expressions) else 'ASC'


CUE = {'both': r'\bboth\b', 'also/as well/too': r'\b(also|as well|too)\b', 'but not/except/without': r'\b(but not|except|without|other than|excluding)\b',
       'not/never/no': r"\b(not|never|n't|no)\b", 'or': r'\bor\b', 'and': r'\band\b'}
DIRW = r'\b(desc|descending|asc|ascending|most|least|highest|lowest|largest|smallest|biggest|greatest|top|bottom|maximum|minimum|max|min|fewest|latest|earliest|oldest|youngest|newest|longest|shortest|first|last|alphabetical|alphabetically|reverse|increasing|decreasing|best|worst|more|less|fewer|rank)\b'


def load(split):
    T = S.prepare('train') if split == 'train' else S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    if split == 'train':
        TS = json.load(open(os.path.join(REPO, 'src/experiments/e278_train_testsuite/ts_labels_train.json')))
        for t in T:
            for c in t['cands']: c['ok'] = bool(c['sql']) and bool(TS.get('\x1f'.join((c['sql'], t['gold'], t['db'])), 0))
    return T


for sp in ('train', 'dev'):
    T = load(sp); A = Counter(); B = defaultdict(Counter); C = Counter()
    for t in T:
        gs = setop(t['gold']); q = ' ' + t['q'].lower() + ' '
        for c in t['cands']:
            if not c['sql']: continue
            cs = setop(c['sql'])
            A[(('gold 集合运算' if gs else 'gold 非集合运算'), ('候选集合运算' if cs else '候选非集合运算'), c['ok'])] += 1
        for nm, rx in CUE.items():
            if re.search(rx, q):
                B[nm]['n'] += 1; B[nm]['gold'] += bool(gs); B[nm]['cand'] += sum(bool(setop(c['sql'])) for c in t['cands'] if c['sql']) / 8
        gd = order_dir(t['gold'])
        if gd and not re.search(DIRW, q) and re.search(r'\b(order|sort|sorted|ordered|arrange|rank)\b', q):
            C['n'] += 1; C['gold ASC'] += gd == 'ASC'
            for c in t['cands']:
                d = order_dir(c['sql'])
                if d: C[f'候选 {d}'] += 1; C[f'候选 {d} 对'] += c['ok']
    print(f'== {sp}')
    for g in ('gold 集合运算', 'gold 非集合运算'):
        for cf in ('候选集合运算', '候选非集合运算'):
            n = A[(g, cf, True)] + A[(g, cf, False)]
            if n: print(f'   {g} · {cf}:{n} 个候选,测试库对 {100*A[(g, cf, True)]/n:.1f}%')
    for nm, v in B.items(): print(f'   线索 {nm:<22} n={v["n"]:>4} gold 用集合运算 {100*v["gold"]/v["n"]:.1f}% | 候选平均 {100*v["cand"]/v["n"]:.1f}%')
    if C['n']:
        nd, na = C['候选 DESC'], C['候选 ASC']
        print(f'   有 order/sort 但无方向词:{C["n"]} 轮,gold 升序 {100*C["gold ASC"]/C["n"]:.1f}% | 候选 DESC {nd}(对 {100*C["候选 DESC 对"]/max(nd,1):.1f}%)/ ASC {na}(对 {100*C["候选 ASC 对"]/max(na,1):.1f}%)')
