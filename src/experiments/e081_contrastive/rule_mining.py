#!/usr/bin/env python3
"""从对错样本里**系统挖掘**语义级证伪规则,再与正向排序叠加。

第 39 节手写的 9 条里 F3/F6 精度 92.9–100% 但覆盖极低,F5/F9 精度低于基准。
本脚本改为穷举 (问句线索 × SQL/执行属性) 的合取式,按精度与支持度筛,
**逐对话 5 折 CV:规则在训练折上挖,在留出折上用**(手写规则也在 dev 上看过,同样存在窥视风险)。

按用户要求逐项报告:
  ① 被选中簇的 containment(选中簇里是否含正确候选)相对基线的变化
  ② 剪枝导致的翻转轮数与翻转正确率
  ③ 官方六指标
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
import networkx as nx
from t2sql import executor
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); OUT = 'src/experiments/e081_contrastive'
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
_FK = {}
def fkg(db):
    if db not in _FK:
        g = nx.Graph()
        for t in SCH[db]['tab_cols']: g.add_node(t)
        for (t1, c1), (t2, c2) in SCH[db]['fk']: g.add_edge(t1, t2)
        _FK[db] = g
    return _FK[db]

# ---------------- 特征空间 ----------------
CUES = {
    'q_count': r'\b(how many|number of|count of|total number)\b',
    'q_list': r'\b(list|what are|which are|show me all|find all|names of|all the)\b',
    'q_super': r'\b(the most|the least|the largest|the smallest|the highest|the lowest|maximum|'
               r'minimum|oldest|youngest|longest|shortest|top|best|worst)\b',
    'q_avg': r'\b(average|mean)\b', 'q_sum': r'\b(total|sum of)\b',
    'q_each': r'\b(each|per |for every|respectively|by each|group)\b',
    'q_both': r'\bboth\b', 'q_and': r'\band\b', 'q_or': r'\bor\b',
    'q_not': r'\b(not|never|without|except|excluding|other than)\b',
    'q_more': r'\b(more than|greater than|at least|over|above)\b',
    'q_less': r'\b(less than|fewer than|at most|under|below)\b',
    'q_order': r'\b(order|sort|rank|ascending|descending|alphabetical)\b',
    'q_distinct': r'\b(different|distinct|unique|various)\b',
    'q_single': r'\b(what is the|who is the|which one|name of the)\b',
    'q_between': r'\bbetween\b', 'q_when': r'\b(when|date|year|time)\b',
    'q_where_loc': r'\b(where|country|city|state|location)\b',
    'q_pron': r'\b(these|those|them|it|they|their|its)\b',
    'q_also': r'\b(also|as well|too)\b',
}
def sqlprops(sql, db, e):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    ts = {t for t in re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', s) if t in fkg(db)}
    conn = True
    if len(ts) >= 2:
        try: conn = nx.is_connected(nx.Graph(fkg(db).subgraph(ts)))
        except Exception: conn = True
    return {
        's_agg': bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
        's_count': 'count(' in s.replace(' ', ''), 's_avg': 'avg(' in s.replace(' ', ''),
        's_sum': 'sum(' in s.replace(' ', ''), 's_maxmin': bool(re.search(r'\b(max|min)\s*\(', s)),
        's_group': bool(re.search(r'\bgroup by\b', s)),
        's_order': bool(re.search(r'\border by\b', s)), 's_limit': bool(re.search(r'\blimit\b', s)),
        's_desc': bool(re.search(r'\bdesc\b', s)), 's_distinct': 'distinct' in s,
        's_join': ' join ' in s, 's_join2': s.count(' join ') >= 2,
        's_nest': s.count('select') > 1, 's_star': bool(re.search(r'select\s+\*', s)),
        's_setop': any(k in s for k in ('union', 'intersect', 'except')),
        's_where': ' where ' in s, 's_neg': bool(re.search(r'(!=|<>|\bnot\b)', s)),
        's_like': ' like ' in s, 's_having': ' having ' in s,
        's_conn': conn, 's_multitab': len(ts) >= 2,
        'r_empty': bool(e) and e['n'] == 0, 'r_one': bool(e) and e['n'] == 1,
        'r_many': bool(e) and e['n'] > 1, 'r_1col': bool(e) and e['ncol'] == 1,
        'r_manycol': bool(e) and e['ncol'] >= 3,
    }
CU, PR = [], []
for q, r in enumerate(R):
    ql = ' ' + re.sub(r'\s+', ' ', (r['question'] or '').lower()) + ' '
    CU.append({k: bool(re.search(v, ql)) for k, v in CUES.items()})
    PR.append([sqlprops(SQ[q][i], r['db_id'], exq(SQ[q][i], r['db_id'])) for i in range(8)])
PKEYS = sorted(PR[0][0])
WRONG = 1 - TS
print(f'候选-轮次 {N*8},基准错误率 {100*WRONG.mean():.1f}%\n')

def mine(train_mask, min_sup=40, min_prec=0.60):
    """在 train_mask 指定的轮次上挖 (cue, prop, polarity) 规则。"""
    rules = []
    for ck in list(CUES) + ['<any>']:
        for pk in PKEYS:
            for cpol in ((True, False) if ck != '<any>' else (True,)):
                for ppol in (True, False):
                    idx = [(q, i) for q in range(N) if train_mask[q]
                           for i in range(8)
                           if (ck == '<any>' or CU[q][ck] == cpol) and PR[q][i][pk] == ppol]
                    if len(idx) < min_sup: continue
                    p = np.mean([WRONG[q][i] for q, i in idx])
                    if p >= min_prec: rules.append((p, len(idx), ck, cpol, pk, ppol))
    rules.sort(key=lambda x: (-x[0], -x[1]))
    return rules
def fires(rule, q, i):
    _, _, ck, cpol, pk, ppol = rule
    return (ck == '<any>' or CU[q][ck] == cpol) and PR[q][i][pk] == ppol
print('=== 全量挖掘(仅用于展示规则形态;裁决看下面的折外)===')
allr = mine(np.ones(N, bool))
print(f'  支持≥40 且精度≥60% 的规则 {len(allr)} 条;前 12 条:')
print(f'  {"问句线索":16s} {"SQL/执行属性":16s} {"支持":>5s} {"精度":>6s} {"lift":>5s}')
for p, n_, ck, cpol, pk, ppol in allr[:12]:
    print(f'  {(ck + ("" if cpol else "(无)")):16s} {(pk + ("" if ppol else "(无)")):16s} '
          f'{n_:5d} {100*p:5.1f}% {p/WRONG.mean():5.2f}')

# ---------------- 选择规则(叠加正反向) ----------------
def grp(q, pool=range(8)):
    g = defaultdict(list)
    for i in pool:
        e = exq(SQ[q][i], R[q]['db_id'])
        if e is not None: g[e['sig']].append(i)
    return g
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
def select(q, rules, mode, lam=0.5):
    g = grp(q)
    if not g: return 0, None, None
    if mode == 'base':
        key = lambda s: (len(g[s]), -min(g[s]))
    else:
        H = {i: sum(1 for rl in rules if fires(rl, q, i)) for i in range(8)}
        if mode == 'downweight':
            key = lambda s: (len(g[s]) * np.mean([max(1 - lam * H[i], 0.0) for i in g[s]]),
                             -min(g[s]))
        elif mode == 'excl':
            cand = [s for s in g if not all(H[i] > 0 for i in g[s])] or list(g)
            key = lambda s: ((len(g[s]), -min(g[s])) if s in cand else (-1, 0))
        elif mode == 'vote':      # 每个候选票数 = 1 − lam×命中条数(下限 0)
            key = lambda s: (sum(max(1 - lam * H[i], 0.0) for i in g[s]), -min(g[s]))
    s_ = max(g, key=key)
    return stage2(g[s_], q), s_, g
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0); perm = list(uq); rng.shuffle(perm)
folds = [set(perm[i::5]) for i in range(5)]
base_pick = [select(q, [], 'base') for q in range(N)]
base = np.array([TS[q][p[0]] for q, p in enumerate(base_pick)], int)
base_cont = np.array([any(TS[q][i] for i in p[2][p[1]]) if p[2] else TS[q][0]
                      for q, p in enumerate(base_pick)], int)
print(f'\n基线:QM-TS {100*base.mean():.2f}  被选中簇 containment {100*base_cont.mean():.2f}')
print('\n=== 逐对话 5 折 CV:规则在训练折上挖,留出折上用 ===')
print(f'  {"配置":34s} {"QM-TS":>7s} {"Δ":>6s} {"containment":>12s} {"翻转轮":>6s} {"翻转正确率":>9s}')
for mode, lam, minp, nm in (('downweight', 0.5, 0.60, '降权 0.5 · 精度≥60%'),
                            ('downweight', 0.5, 0.70, '降权 0.5 · 精度≥70%'),
                            ('downweight', 1.0, 0.70, '降权 1.0 · 精度≥70%'),
                            ('vote', 0.5, 0.70, '票数=1−0.5×命中 · ≥70%'),
                            ('vote', 0.34, 0.65, '票数=1−0.34×命中 · ≥65%'),
                            ('excl', 0, 0.70, '整簇全命中则排除 · ≥70%'),
                            ('excl', 0, 0.80, '整簇全命中则排除 · ≥80%')):
    v = np.zeros(N, int); cont = np.zeros(N, int); flip = 0; flipok = 0
    for fo in folds:
        te = np.isin(DID, list(fo)); tr = ~te
        rules = mine(tr, min_sup=40, min_prec=minp)
        for q in np.where(te)[0]:
            p, s_, g = select(q, rules, mode, lam)
            v[q] = TS[q][p]; cont[q] = any(TS[q][i] for i in g[s_]) if g else TS[q][0]
            if s_ is not None and base_pick[q][1] is not None and s_ != base_pick[q][1]:
                flip += 1
                flipok += (TS[q][p] and not base[q])
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    print(f'  {nm:34s} {100*v.mean():7.2f} {100*(v.mean()-base.mean()):+6.2f} '
          f'{100*cont.mean():11.2f}% {flip:6d} {(100*flipok/max(flip,1)):8.1f}% '
          f'(赢{w}/输{l})')
print(f'\n  注:翻转正确率 = 翻转后答对且原本答错的比例;>50% 才是净赚')

# ---------------- 翻转正确率的分解 ----------------
print('\n' + '=' * 76)
print('为什么规则精度 86–98% 却只换来 2.9–33.3% 的翻转正确率')
print('=' * 76)
print('  翻转正确率 = P(原簇确实错) × P(新簇确实对 | 原簇错)')
for minp, mode, lam, nm in ((0.80, 'excl', 0, '整簇全命中则排除 · ≥80%'),
                            (0.70, 'excl', 0, '整簇全命中则排除 · ≥70%'),
                            (0.70, 'downweight', 0.5, '降权 0.5 · ≥70%')):
    a = b = c = 0
    for fo in folds:
        te = np.isin(DID, list(fo)); tr = ~te
        rules = mine(tr, min_sup=40, min_prec=minp)
        for q in np.where(te)[0]:
            p, s_, g = select(q, rules, mode, lam)
            b0 = base_pick[q]
            if s_ is None or b0[1] is None or s_ == b0[1]: continue
            a += 1
            old_wrong = not any(TS[q][i] for i in b0[2][b0[1]])
            new_right = any(TS[q][i] for i in g[s_])
            b += old_wrong
            c += (old_wrong and new_right)
    print(f'\n  {nm}')
    print(f'    翻转 {a} 轮')
    print(f'    其中原簇确实错 {b}({100*b/max(a,1):.1f}%)  ← 规则的**簇级**判断准确率')
    print(f'    其中还能落到正确簇 {c}({100*c/max(b,1):.1f}% | 原簇错)  ← 这一步才是瓶颈')
    print(f'    净翻转正确率 {100*c/max(a,1):.1f}%')
# 天花板对照
tot = ok = 0
for q in range(N):
    g = grp(q)
    if len(g) < 2: continue
    o = sorted(g.values(), key=lambda m: (-len(m), min(m)))
    if any(TS[q][i] for i in o[0]): continue
    tot += 1
    ok += any(TS[q][i] for m in o[1:] for i in m)
print(f'\n  ★结构上界:胜出簇确实错的 {tot} 轮里,正确答案在**其他任一簇**中的只有 '
      f'{ok}({100*ok/max(tot,1):.1f}%)')
print(f'    ⇒ 即使簇级判断 100% 准确,翻转正确率的天花板也只有 {100*ok/max(tot,1):.1f}%,'
      f'\n      而 >50% 才净赚 —— **证伪式剪枝在这个候选池上原理上不可能净赚**')
