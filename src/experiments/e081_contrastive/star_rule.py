#!/usr/bin/env python3
"""SELECT * 投影约定的条件式簇间规则。

依据(`struct_headroom.py`,基线 = 配置 F):
  gold 用 SELECT * 的 152 轮:F 命中 58.6%,**池内有候选写对的 80.9%** ⇒ 可及空间 +22.4%
  (折合全量 +2.83pp,是全表最大的一块);过度应用率 1.33%
注意:SELECT * 与具名列的**结果列数不同 ⇒ 执行签名不同 ⇒ 分属不同簇**,
所以这是**簇间**规则,不是簇内代表选择。

方法学约束(本轮教训):线索必须在 **train** 上挖(dev 422 段只覆盖 20 个库,挡不住库级过拟合)。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    s1, _, _ = repair_join(sql, SCH[db], FS[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    return s2 or sql
OUT = 'src/experiments/e081_contrastive'
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
def star(s): return bool(re.search(r'select\s+\*', norm(s)))
# ---------- 1. train 上挖"整体性问句"线索 ----------
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020',
         'e038c_train_e005', 'e031_e014_train']
tq, tg = [], []
seen = set()
for rn in TRUNS:
    p = f'src/runs/{rn}/traces.jsonl'
    if not os.path.exists(p): continue
    for l in open(p, encoding='utf-8'):
        if l.strip():
            t = json.loads(l)
            k = (t['dialog_id'], t['turn_id'])
            if k in seen: continue
            seen.add(k); tq.append(t['question']); tg.append(t['gold'])
G = np.array([star(g) for g in tg])
print(f'train 去重轮次 {len(tq)},gold 用 SELECT * 的 {int(G.sum())}({100*G.mean():.1f}%)')
PATS = {
 'what_are_all': r'^\s*what are all (of )?the\b', 'list_all': r'^\s*(list|show)( me)? (all|the)\b',
 'what_are': r'^\s*what are\b', 'show_all': r'\ball (the |of the )?\w+\s*\?*\s*$',
 'give_info': r'\b(give|show|tell) me (all |the )?(information|details|data)\b',
 'everything': r'\b(everything|all information|all details|all data|all columns)\b',
 'entity_plural': r'^\s*(what|which) (are|is) the \w+s\s*\?*\s*$',
 'no_attr': r'^\s*(what|which|list|show)[^,]*\b(are|is)\b[^,]*$',
 'of_these': r'^\s*(of (these|those|them)|among (these|those))\b',
 'find_all': r'^\s*find (all|the)\b',
}
print(f'\n=== train 上各线索预测 "gold 用 SELECT *" 的精度 ===')
print(f'  {"线索":16s} {"命中轮":>6s} {"精度":>6s} {"lift":>5s} {"覆盖 SELECT * 的":>13s}')
GOOD = []
for nm, pat in PATS.items():
    m = np.array([bool(re.search(pat, norm(q))) for q in tq])
    if m.sum() < 20: continue
    p = G[m].mean()
    print(f'  {nm:16s} {int(m.sum()):6d} {100*p:5.1f}% {p/max(G.mean(),1e-9):5.2f} '
          f'{100*(m & G).sum()/max(G.sum(),1):12.1f}%')
    if p >= 0.55: GOOD.append((nm, pat, p, int(m.sum())))
print(f'  ⇒ 精度 ≥55% 的线索:' + (', '.join(n for n, _, _, _ in GOOD) or '无'))
# ---------- 2. dev 上应用 ----------
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
def cue(q):
    ql = norm(q)
    return any(re.search(pat, ql) for _, pat, _, _ in GOOD)
CUE = np.array([cue(R[q]['question']) for q in range(N)])
GS = np.array([star(R[q]['gold']) for q in range(N)])
print(f'\n=== dev 上的触发面与精度(线索来自 train)===')
print(f'  触发 {int(CUE.sum())} 轮({100*CUE.mean():.1f}%),其中 gold 用 SELECT * 的 '
      f'{int((CUE & GS).sum())}({100*GS[CUE].mean():.1f}%);全量基准 {100*GS.mean():.1f}%')
print(f'  覆盖了全部 {int(GS.sum())} 个 SELECT * 轮中的 {int((CUE & GS).sum())}'
      f'({100*(CUE & GS).sum()/max(GS.sum(),1):.1f}%)')
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
RULES = json.load(open(f'{OUT}/_train_rules.json'))
ns2 = {}; exec(open(f'{OUT}/rule_search2.py').read().split('# ---------- train ----------')[0], ns2)
cue_vec, prop_vec, CN, PROPN = ns2['cue_vec'], ns2['prop_vec'], list(ns2['CUES']), ns2['PROPN']
DC = np.array([cue_vec(r['question']) for r in R], bool)
def hit(q, i):
    e = exq(SQ[q][i], R[q]['db_id'])
    pv = prop_vec(SQ[q][i], R[q]['db_id'], 0 if not e else len(e['sig'][0]),
                  0 if not e else len(e['cols']), e is not None)
    def gp(n_):
        inv = n_.endswith('(无)'); n2 = n_[:-3] if inv else n_
        v = pv[PROPN.index(n2)]; return (not v) if inv else v
    def gc(n_):
        if n_ == '<any>': return True
        inv = n_.endswith('(无)'); n2 = n_[:-3] if inv else n_
        v = DC[q, CN.index(n2)]; return (not v) if inv else v
    return any(gc(cn) and gp(p1) and (p2 is None or gp(p2)) for p, n_, cn, p1, p2 in RULES)
def select(q, use_star, prune=True):
    g = defaultdict(list)
    for i in range(8):
        e = exq(SQ[q][i], R[q]['db_id'])
        if e is not None: g[e['sig']].append(i)
    if not g: return 0
    if prune and len(g) >= 2:
        H = {i: hit(q, i) for i in range(8)}
        surv = [s for s in g if not all(H[i] for i in g[s])]
        if surv: g = {s: g[s] for s in surv}
    if use_star and CUE[q] and len(g) >= 2:
        cand = [s for s in g if any(star(SQ[q][i]) for i in g[s])]
        if cand: g = {s: g[s] for s in cand}
    return stage2(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))], q)
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
def official(sel, tag):
    by = defaultdict(dict)
    for q, r in enumerate(R): by[int(r['dialog_id'])][r['turn_id']] = SQ[q][sel[q]] or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by)+1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{t}_{tag}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{t}_{tag}.txt')
        m[f'QM-{t.upper()}'] = 100*qm; m[f'IM-{t.upper()}'] = 100*im
        m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    return m
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
s0 = np.array([select(q, False) for q in range(N)])
s1 = np.array([select(q, True) for q in range(N)])
t0 = np.array([TS[q][s0[q]] for q in range(N)], int); t1 = np.array([TS[q][s1[q]] for q in range(N)], int)
ch = int((s0 != s1).sum())
w = int(((t1 == 1) & (t0 == 0)).sum()); l = int(((t1 == 0) & (t0 == 1)).sum())
print(f'\n=== 端到端(基线 = 8候选 + train 剪枝)===')
print(f'  改变选择 {ch} 轮;QM-TS {100*t0.mean():.2f} -> {100*t1.mean():.2f} '
      f'(Δ{100*(t1.mean()-t0.mean()):+.2f}) 赢{w}/输{l}')
print(f'  gold 用 SELECT * 的 {int(GS.sum())} 轮上:{100*t0[GS].mean():.2f} -> {100*t1[GS].mean():.2f}')
print(f'  其余 {int((~GS).sum())} 轮:{100*t0[~GS].mean():.2f} -> {100*t1[~GS].mean():.2f}')
m0 = official(s0, 'star0'); m1 = official(s1, 'star1')
print(f'\n  {"配置":26s} ' + ' '.join(f'{c:>7s}' for c in cols))
print(f'  {"基线(剪枝,无 star 规则)":26s} ' + ' '.join(f'{m0[c]:7.2f}' for c in cols))
print(f'  {"+ SELECT * 条件簇间规则":26s} ' + ' '.join(f'{m1[c]:7.2f}' for c in cols))
print(f'  {"Δ":26s} ' + ' '.join(f'{m1[c]-m0[c]:+7.2f}' for c in cols))
