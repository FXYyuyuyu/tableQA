#!/usr/bin/env python3
"""投影修订的信号上限扫描(J5:先算,够线才实现)。
设计:第一级沿用部署的执行投票(body 决策不变,避免 body 投票丢掉执行一致性信号);
第二级只在"与胜出簇 body 相同、执行结果不同"的投影变体之间决定是否改选。
每次改选:胜出错→变体对 = 修好;胜出对→变体错 = 改坏。决定性精度 > 50% 才净正。"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from analyze_error_types import split_elements
import sqlglot
from sqlglot import exp
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
NL = NAMES.index('NL_only'); NOTHINK = {NAMES.index('e005_full_qwen'), NAMES.index('e007_mult_qwen')}
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def ex_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else \
            (tuple(sorted(e.rows)), len(e.columns), tuple(c.lower() for c in e.columns))
    return _EX[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def body_key(sql):
    s = split_elements(sql)
    if s is None: return None
    t = ' ' + re.sub(r'\s+', ' ', sql.lower()) + ' '
    struct = (int('group by' in t), int('order by' in t), int('having' in t), int('limit' in t),
              int(bool(re.search(r'except|intersect|union', t))), t.count('select'))
    return (tuple(sorted(s['tables'])), tuple(sorted(s['body_cols'])), struct)


AGG = ((exp.Count, 'COUNT'), (exp.Sum, 'SUM'), (exp.Avg, 'AVG'), (exp.Max, 'MAX'), (exp.Min, 'MIN'))


def proj(sql):
    try: ast = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: return None
    node = ast
    while isinstance(node, (exp.Union, exp.Except, exp.Intersect)): node = node.this
    if not isinstance(node, exp.Select): return None
    star, names, aggs = False, [], set()
    for e in node.selects:
        if isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)):
            star = True; continue
        for cls, nm in AGG:
            if e.find(cls) is not None: aggs.add(nm)
        names += [c.name.lower() for c in e.find_all(exp.Column) if c.name and c.name != '*']
    return dict(star=star, n=len(node.selects), names=names, aggs=frozenset(aggs),
                shape='*' if star else str(len(node.selects)))


STOP = set('the a an of in on for to and or is are was were what which who whom whose how many much '
           'show list give find me all each their its that this those these with by from as at be do '
           'does did there than also please tell display return them they it'.split())


def nt(w): return w[:-1] if len(w) > 3 and w.endswith('s') else w
def qtoks(q): return {nt(w) for w in re.findall(r'[a-z]+', q.lower()) if w not in STOP}
def ctoks(names): return {nt(w) for n in names for w in re.findall(r'[a-z]+', n)}


def cue(q):
    q = q.lower(); c = set()
    if re.search(r'\bhow many\b|\bnumber of\b|\bcount\b', q): c.add('COUNT')
    if re.search(r'\baverage\b|\bmean\b', q): c.add('AVG')
    if re.search(r'\btotal\b|\bsum\b', q): c.add('SUM')
    if re.search(r'\bmaximum\b|\bhighest\b|\blargest\b|\bbiggest\b|\boldest\b', q): c.add('MAX')
    if re.search(r'\bminimum\b|\blowest\b|\bsmallest\b|\byoungest\b', q): c.add('MIN')
    return frozenset(c)


SIG, COL, FRM, TS, BK, PJ = [], [], [], [], [], []
for r in R:
    db = r['db_id']; row = [[], [], [], [], [], []]
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        row[0].append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
        row[1].append(None if e is None else e[2]); row[2].append(float(SIGN @ form(c['sql'])))
        row[3].append(bool(c['ts'])); row[4].append(body_key(c['sql'])); row[5].append(proj(c['sql']))
    for L, v in zip((SIG, COL, FRM, TS, BK, PJ), row): L.append(v)


def rep(mem, t):
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def clusters(t):
    g = defaultdict(list)
    for i in range(8):
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    return g


P = []
for t in range(len(R)):
    g = clusters(t)
    P.append(rep(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))], t) if g else 0)
OK = np.array([TS[t][P[t]] for t in range(len(R))])
print(f'部署 QM-TS {100*OK.mean():.2f}')
prev = {}
for t, r in enumerate(R): prev[(r['dialog_id'], r['turn_id'])] = t

# ---------- 基率(J5) ----------
VAR = {}
for t in range(len(R)):
    W = P[t]; bw = BK[t][W]
    if bw is None or SIG[t][W] is None: continue
    g = clusters(t)
    vs = [(s, mem) for s, mem in g.items() if s != SIG[t][W] and any(BK[t][i] == bw for i in mem)]
    if vs:
        VAR[t] = [(s, [i for i in mem if BK[t][i] == bw] or mem, len(mem)) for s, mem in vs]
gain = [t for t in VAR if not OK[t] and any(TS[t][i] for _, mem, _ in VAR[t] for i in mem)]
risk = [t for t in VAR if OK[t]]
dead = [t for t in VAR if not OK[t] and t not in set(gain)]
print('\n=== 基率 ===')
print(f'  存在同 body 投影变体的轮次 {len(VAR)} = {100*len(VAR)/len(R):.1f}%')
print(f'    胜出错、变体里有对的(可修)   {len(gain):>4} = 全量 {100*len(gain)/len(R):.2f}pp')
print(f'    胜出本来就对(改选即风险)     {len(risk):>4}')
print(f'    胜出错、变体也全错(修不了)   {len(dead):>4}')
print(f'  ⇒ 可修:风险 = 1 : {len(risk)/max(len(gain),1):.1f};'
      f'规则若在这些轮上随机开火,决定性精度 ≈ {100*len(gain)/(len(gain)+len(risk)):.1f}%(盈亏线 50%)')


def evaluate(name, rule):
    fire = fix = brk = 0; ok_new = OK.copy()
    for t, vs in VAR.items():
        W = P[t]
        ch = rule(t, W, vs)
        if ch is None: continue
        fire += 1
        if TS[t][ch] and not OK[t]: fix += 1
        elif OK[t] and not TS[t][ch]: brk += 1
        ok_new[t] = TS[t][ch]
    dp = 100 * fix / max(fix + brk, 1)
    print(f'  {name:<34}开火 {fire:>4}  修好 {fix:>3}  改坏 {brk:>3}  净 {100*(fix-brk)/len(R):+.2f}pp'
          f'  决定性精度 {dp:>5.1f}%  QM-TS {100*ok_new.mean():.2f}')
    return dict(name=name, fire=fire, fix=fix, brk=brk, net_pp=100*(fix-brk)/len(R), prec=dp)


def best_variant(t, vs, key):
    cand = [(key(t, rep(mem, t), sz), rep(mem, t), sz) for _, mem, sz in vs]
    cand = [c for c in cand if c[0] is not None]
    return max(cand, key=lambda x: (x[0], x[2])) if cand else None


res = []
print('\n=== 第二级信号(均为轮内随候选变化的量,满足 J1)===')
res.append(evaluate('上限:完美改选', lambda t, W, vs: next(
    (rep(mem, t) if TS[t][rep(mem, t)] else next(i for i in mem if TS[t][i])
     for _, mem, _ in vs if not OK[t] and any(TS[t][i] for i in mem)), None)))


def r_fewer(t, W, vs):
    pw = PJ[t][W]
    if pw is None: return None
    b = best_variant(t, vs, lambda t, i, sz: (-PJ[t][i]['n'] if PJ[t][i] and PJ[t][i]['n'] < pw['n'] else None))
    return b[1] if b else None


def r_more(t, W, vs):
    pw = PJ[t][W]
    if pw is None: return None
    b = best_variant(t, vs, lambda t, i, sz: (PJ[t][i]['n'] if PJ[t][i] and PJ[t][i]['n'] > pw['n'] else None))
    return b[1] if b else None


def lex(t, i, norm=False):
    p = PJ[t][i]
    if p is None or p['star']: return 0.0
    ct = ctoks(p['names']); ov = len(qtoks(R[t]['question']) & ct)
    return ov / max(len(ct), 1) if norm else float(ov)


def r_lex(norm):
    def f(t, W, vs):
        sw = lex(t, W, norm)
        b = best_variant(t, vs, lambda t, i, sz: lex(t, i, norm))
        return b[1] if b and b[0] > sw else None
    return f


def r_agg(t, W, vs):
    c = cue(R[t]['question'])
    if not c or PJ[t][W] is None or PJ[t][W]['aggs'] == c: return None
    b = best_variant(t, vs, lambda t, i, sz: (1 if PJ[t][i] and PJ[t][i]['aggs'] == c else None))
    return b[1] if b else None


def r_route(src):
    def f(t, W, vs):
        wmem = clusters(t)[SIG[t][W]]
        if any(i in src for i in wmem): return None
        b = best_variant(t, vs, lambda t, i, sz: (sz if any(j in src for j in clusters(t)[SIG[t][i]]) else None))
        return b[1] if b else None
    return f


def r_prev(t, W, vs):
    d, k = R[t]['dialog_id'], R[t]['turn_id']
    if (d, k - 1) not in prev: return None
    tp = prev[(d, k - 1)]; ps = PJ[tp][P[tp]]
    if ps is None or PJ[t][W] is None or PJ[t][W]['shape'] == ps['shape']: return None
    b = best_variant(t, vs, lambda t, i, sz: (sz if PJ[t][i] and PJ[t][i]['shape'] == ps['shape'] else None))
    return b[1] if b else None


def r_near(inner):
    def f(t, W, vs):
        wsz = len(clusters(t)[SIG[t][W]])
        vs2 = [v for v in vs if v[2] >= wsz - 1]
        return inner(t, W, vs2) if vs2 else None
    return f


res.append(evaluate('列数更少的变体', r_fewer))
res.append(evaluate('列数更多的变体', r_more))
res.append(evaluate('投影列名与问句词面重叠更多', r_lex(False)))
res.append(evaluate('词面重叠(按投影列数归一)', r_lex(True)))
res.append(evaluate('聚合词线索与投影聚合一致', r_agg))
res.append(evaluate('变体含"仅问句历史"候选', r_route({NL})))
res.append(evaluate('变体含"无think"候选', r_route(NOTHINK)))
res.append(evaluate('与前一轮已提交投影形状一致', r_prev))
res.append(evaluate('近并列(变体规模≥胜出−1)+词面', r_near(r_lex(False))))
res.append(evaluate('近并列 + 聚合词线索', r_near(r_agg)))
res.append(evaluate('近并列 + 列数更少', r_near(r_fewer)))

# 开火面诊断:可修轮上各信号指向正确变体的比例
print('\n=== 可修轮上的召回(规则改选且选对 / 可修轮数)===')
gs = set(gain)
for name, rule in (('列数更少', r_fewer), ('列数更多', r_more), ('词面重叠', r_lex(False)),
                   ('聚合词线索', r_agg), ('仅问句历史', r_route({NL})), ('前一轮形状', r_prev)):
    hit = sum(1 for t in gain if (lambda c: c is not None and TS[t][c])(rule(t, P[t], VAR[t])))
    print(f'  {name:<12}{hit:>4} / {len(gain)}')

# 可修轮里,正确变体相对胜出的投影差异类型
print('\n=== 可修轮:正确变体与胜出候选的投影差在哪 ===')
kind = Counter()
for t in gain:
    W = P[t]; pw = PJ[t][W]
    cor = next(i for _, mem, _ in VAR[t] for i in mem if TS[t][i]); pc = PJ[t][cor]
    if pw is None or pc is None: kind['解析失败'] += 1
    elif pw['star'] != pc['star']: kind['* 与具名列'] += 1
    elif pw['aggs'] != pc['aggs']: kind['聚合函数不同'] += 1
    elif pc['n'] < pw['n']: kind['正确的少一/多列(更少)'] += 1
    elif pc['n'] > pw['n']: kind['正确的多列(更多)'] += 1
    else: kind['列数相同、列不同'] += 1
for k, v in kind.most_common(): print(f'  {k:<22}{v}')
json.dump(dict(n_var=len(VAR), gain=len(gain), risk=len(risk), dead=len(dead), rules=res,
               gain_kind=dict(kind)),
          open(os.path.join(os.path.dirname(__file__), 'proj_revision.json'), 'w'), ensure_ascii=False, indent=1)

# ================= 失败诊断 =================
print('\n' + '=' * 80)
print('诊断 1:最接近盈亏线的"列数更少"规则,修好与改坏各是什么情形')
print('=' * 80)
def diffkind(t, a, b):
    pa, pb = PJ[t][a], PJ[t][b]
    if pa is None or pb is None: return '解析失败'
    if pa['star'] != pb['star']: return '* 与具名列'
    if pa['aggs'] != pb['aggs']: return '聚合函数不同'
    return '去掉一列/多列具名列'
fx, bk = Counter(), Counter()
for t, vs in VAR.items():
    ch = r_fewer(t, P[t], vs)
    if ch is None: continue
    k = diffkind(t, P[t], ch)
    if TS[t][ch] and not OK[t]: fx[k] += 1
    elif OK[t] and not TS[t][ch]: bk[k] += 1
for k in sorted(set(fx) | set(bk)):
    print(f'  {k:<18} 修好 {fx[k]:>3}  改坏 {bk[k]:>3}')

print('\n' + '=' * 80)
print('诊断 2(J5 纸面筛查):可修轮最大的子类是"* 与具名列"(22/43),若写"改选 * 变体"规则')
print('=' * 80)
has_star_var = [t for t, vs in VAR.items()
                if PJ[t][P[t]] and not PJ[t][P[t]]['star']
                and any(PJ[t][rep(mem, t)] and PJ[t][rep(mem, t)]['star'] for _, mem, _ in vs)]
w_right = sum(1 for t in has_star_var if OK[t])
s_right = sum(1 for t in has_star_var if not OK[t] and any(
    TS[t][i] for _, mem, _ in VAR[t] for i in mem if PJ[t][i] and PJ[t][i]['star']))
print(f'  胜出为具名列、同 body 存在 * 变体的轮次 {len(has_star_var)}')
print(f'    胜出本来就对 {w_right}    * 变体才对 {s_right}')
print(f'  ⇒ 该规则决定性精度上限 {100*s_right/max(s_right+w_right,1):.1f}%(盈亏线 50%),纸面即可否决,不实现')

print('\n' + '=' * 80)
print('诊断 3:可修的 43 轮,胜出簇与正确变体簇的规模对比')
print('=' * 80)
sz = Counter()
for t in gain:
    g = clusters(t); wsz = len(g[SIG[t][P[t]]])
    csz = max(len(g[s]) for s, mem, _ in VAR[t] if any(TS[t][i] for i in g[s]))
    sz[(wsz, csz)] += 1
for (a, b), v in sorted(sz.items(), key=lambda kv: -kv[1]):
    print(f'  胜出簇 {a} 票 vs 正确变体簇 {b} 票:{v} 轮')
tie = sum(v for (a, b), v in sz.items() if b >= a - 1)
print(f'  正确变体与胜出只差 ≤1 票的 {tie} / {len(gain)} 轮')
