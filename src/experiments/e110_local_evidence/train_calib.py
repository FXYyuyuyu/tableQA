#!/usr/bin/env python3
"""训练集 gold 上标定局部证据的可靠度(不看 dev)。
(1) 否定:问句否定线索 → gold 是否含否定(NOT IN / EXCEPT / != / NOT LIKE / NOT EXISTS;不含 IS NOT NULL)
(2) 条件继承:追问线索类别 → 当前 gold 是否继承上一轮 gold 的 WHERE 条件;"同列换值"能否识别替换
(3) 条件取值落地:gold WHERE 中的字面量能否在当前或之前的问句里找到
AST 解析沿用 e109(已修正 FROM 键名)。"""
import json, os, re, sys, io, contextlib
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
SRC = 'src/experiments/e109_logic_divergence/logic_divergence.py'
src = open(SRC, encoding='utf-8').read()
assert "sel.args.get('from') or sel.args.get('from_')" in src
head = src[:src.index('# ------------------------------------------------------------------ 部署选择')]
g = {'__name__': 'e109_head', '__file__': SRC}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(head, 'e109_head', 'exec'), g)
import sqlglot
from sqlglot import exp
resolve, flat_and = g['resolve'], g['flat_and']

NEG_CUES = {'not': r"\bnot\b", "n't": r"n't\b", 'never': r"\bnever\b", 'no': r"\bno\b", 'none': r"\bnone\b",
            'without': r"\bwithout\b", 'except': r"\bexcept\b", 'exclude': r"\bexclud(e|es|ed|ing)\b",
            'other than': r"\bother than\b", 'neither/nor': r"\b(neither|nor)\b"}
REPLACE = r"\b(what|how) about\b|\binstead\b"
REFINE_SUB = {'of/among/from those': r"\b(of|among|from|within|for) (those|these|them|that one|the above)\b",
              'which of': r"\bwhich (one )?of (those|these|them)\b",
              'also': r"\balso\b", 'only/just': r"\b(only|just)\b"}
ANAPH = r"\b(it|its|they|them|their|theirs|those|these|ones|he|she|his|her)\b"


def cue_class(q):
    q = q.lower()
    if re.search(REPLACE, q): return 'replace'
    for k, p in REFINE_SUB.items():
        if re.search(p, q): return 'refine:' + k
    if re.search(ANAPH, q): return 'anaphor'
    return 'none'


def feats(sql, db):
    try:
        ast = resolve(sqlglot.parse_one(sql, read='sqlite'), db)
    except Exception:
        return None
    if ast is None: return None
    neg = (any(not isinstance(n.this, exp.Is) for n in ast.find_all(exp.Not))
           or ast.find(exp.NEQ) is not None or ast.find(exp.Except) is not None)
    atoms, akey = set(), {}
    for w in ast.find_all(exp.Where):
        for a in flat_and(w.this):
            s = a.sql(); atoms.add(s)
            akey[s] = frozenset(f'{c.table}.{c.name}' for c in a.find_all(exp.Column))
    lits = []
    for w in ast.find_all(exp.Where):
        for l in w.find_all(exp.Literal):
            lits.append((bool(l.is_string), str(l.this)))
    return dict(neg=neg, atoms=atoms, akey=akey, lits=lits)


D = json.load(open('data/sparc/train.json', encoding='utf-8'))
negc = defaultdict(Counter)            # cue -> Counter(gold_neg True/False)
neg_ctx = defaultdict(Counter)         # (q_neg, prev_neg, cue_class) -> gold_neg
inh = defaultdict(Counter)             # cue_class -> {all, none, partial}
inh_rep = defaultdict(Counter)         # (cue_class, same_col_replace) -> {all, none, partial}
ground = Counter()
nturn = nfail = 0
for d in D:
    db = d['database_id']; turns = d['interaction']; prevF = None; qs = []
    for j, t in enumerate(turns):
        q = t['utterance']; ql = q.lower(); qs.append(ql)
        F = feats(t['query'], db); nturn += 1
        if F is None:
            nfail += 1; prevF = None; continue
        hits = [k for k, p in NEG_CUES.items() if re.search(p, ql)]
        for k in hits: negc[k][F['neg']] += 1
        negc['(任一线索)' if hits else '(无线索)'][F['neg']] += 1
        cc = cue_class(q)
        if j > 0 and prevF is not None:
            neg_ctx[(bool(hits), prevF['neg'], cc.split(':')[0])][F['neg']] += 1
            if prevF['atoms']:
                P, C = prevF['atoms'], F['atoms']
                kind = 'all' if P <= C else ('none' if not (P & C) else 'partial')
                pkeys = {prevF['akey'][a] for a in P}
                rep = any(F['akey'][a] in pkeys and a not in P for a in C)
                inh[cc][kind] += 1; inh[cc.split(':')[0] + '(合计)'][kind] += 1
                inh_rep[(cc.split(':')[0], rep)][kind] += 1
        for is_str, v in F['lits']:
            vv = v.lower().strip('%').strip()
            if not vv: continue
            hit_cur = vv in ql
            hit_any = any(vv in x for x in qs)
            ground[('字符串' if is_str else '数值', '当前问句' if hit_cur else ('之前问句' if hit_any else '找不到'))] += 1
        prevF = F

print(f'训练集轮次 {nturn},解析失败 {nfail}\n')
print('=' * 80); print('(1) 否定线索 → gold 含否定的比例'); print('=' * 80)
print(f"{'线索':<14}{'n':>6}{'gold 含否定':>12}")
for k in list(NEG_CUES) + ['(任一线索)', '(无线索)']:
    c = negc[k]; n = sum(c.values())
    if n: print(f'{k:<14}{n:>6}{100*c[True]/n:>11.1f}%')
print('\n  追问轮:问句线索 × 上一轮 gold 否定 × 追问类别 → 本轮 gold 含否定')
print(f"  {'问句有否定线索':<10}{'前轮含否定':<8}{'追问类别':<10}{'n':>6}{'本轮含否定':>10}")
for key in sorted(neg_ctx, key=lambda k: (not k[0], not k[1], k[2])):
    c = neg_ctx[key]; n = sum(c.values())
    if n >= 15: print(f'  {str(key[0]):<14}{str(key[1]):<10}{key[2]:<12}{n:>6}{100*c[True]/n:>9.1f}%')

print('\n' + '=' * 80); print('(2) 追问类别 → 是否继承上一轮 gold 的全部 WHERE 条件(上一轮有 WHERE 的轮次)'); print('=' * 80)
print(f"{'追问类别':<26}{'n':>6}{'全部继承':>9}{'全部丢弃':>9}{'部分':>7}")
for k in sorted(inh, key=lambda k: (k.endswith('(合计)'), k)):
    c = inh[k]; n = sum(c.values())
    print(f"{k:<26}{n:>6}{100*c['all']/n:>8.1f}%{100*c['none']/n:>8.1f}%{100*c['partial']/n:>6.1f}%")
print('\n  按"同列换值"(本轮在上一轮约束过的列上出现了新取值)拆开:')
print(f"  {'类别':<10}{'同列换值':<8}{'n':>6}{'全部继承':>9}{'全部丢弃':>9}{'部分':>7}")
for k in sorted(inh_rep):
    c = inh_rep[k]; n = sum(c.values())
    print(f"  {k[0]:<12}{str(k[1]):<8}{n:>6}{100*c['all']/n:>8.1f}%{100*c['none']/n:>8.1f}%{100*c['partial']/n:>6.1f}%")

print('\n' + '=' * 80); print('(3) gold WHERE 字面量能否在问句中找到'); print('=' * 80)
for typ in ('字符串', '数值'):
    tot = sum(v for (a, b), v in ground.items() if a == typ)
    if tot:
        print(f'  {typ}(n={tot}):' + ' / '.join(f"{b} {100*ground[(typ, b)]/tot:.1f}%" for b in ('当前问句', '之前问句', '找不到')))

json.dump(dict(neg={k: dict(v) for k, v in negc.items()},
               neg_ctx=[[list(k), dict(v)] for k, v in neg_ctx.items()],
               inherit={k: dict(v) for k, v in inh.items()},
               inherit_rep=[[list(k), dict(v)] for k, v in inh_rep.items()],
               ground=[[list(k), v] for k, v in ground.items()]),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_calib.json'), 'w'), ensure_ascii=False, indent=1)
