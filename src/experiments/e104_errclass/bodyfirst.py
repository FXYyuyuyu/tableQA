#!/usr/bin/env python3
"""投影在两层都是主因 => 先算"先定 body、再定投影"这个两级架构有没有面。
不实施,只测上限:
  现状 = 按完整执行结果聚类投票
  假想 = 先按 body(去掉外层 SELECT 列表)聚类投票选出 body,再在该 body 内决定投影
若两级架构的 body 选对率显著高于现状的整体正确率,才值得设计第二级规则。"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from analyze_error_types import build_schema, split_elements
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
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
    """body = 除外层 SELECT 列表以外的一切(表/条件/分组/排序/子查询)。"""
    s = split_elements(sql)
    if s is None: return None
    t = ' ' + re.sub(r'\s+', ' ', sql.lower()) + ' '
    struct = (int('group by' in t), int('order by' in t), int('having' in t),
              int('limit' in t), int(bool(re.search(r'except|intersect|union', t))),
              t.count('select'))
    return (tuple(sorted(s['tables'])), tuple(sorted(s['body_cols'])), struct)


SIG, COL, FRM, TS, BK = [], [], [], [], []
for r in R:
    db = r['db_id']; ss, cc, ff, tt, bb = [], [], [], [], []
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        ss.append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
        cc.append(None if e is None else e[2]); ff.append(float(SIGN @ form(c['sql'])))
        tt.append(bool(c['ts'])); bb.append(body_key(c['sql']))
    SIG.append(ss); COL.append(cc); FRM.append(ff); TS.append(tt); BK.append(bb)
TSA = np.array(TS)


def rep(mem, t):
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def pick_exec(t):
    g = defaultdict(list)
    for i in range(8):
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return None
    return rep(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))], t)


P = [pick_exec(t) for t in range(len(R))]
OK = np.array([TS[t][P[t]] for t in range(len(R))])
print(f'现状(按完整执行结果投票):QM-TS {100*OK.mean():.2f}\n')

print('=' * 88)
print('两级架构的上限:第一级按 body 投票,第二级在该 body 内决定投影')
print('=' * 88)
body_has, body_only1, cur_ok_bodybad = 0, 0, 0
gain_pool = []
for t in range(len(R)):
    g = defaultdict(list)
    for i in range(8):
        if BK[t][i] is not None and SIG[t][i] is not None: g[BK[t][i]].append(i)
    if not g: continue
    win = g[max(g, key=lambda k: (len(g[k]), -min(g[k])))]
    if any(TS[t][i] for i in win):
        body_has += 1
        if not OK[t]: gain_pool.append(t)
        if len({SIG[t][i] for i in win}) == 1: body_only1 += 1
    elif OK[t]:
        cur_ok_bodybad += 1
n = len(R)
print(f'  第一级(body 投票)选中的 body 组里**存在**正确候选:{body_has} 轮 = {100*body_has/n:.2f}%')
print(f'    -> 这是两级架构的**天花板**(第二级完美时的 QM-TS)')
print(f'  其中该 body 组内只有一种执行结果(第二级无须决策):{body_only1} 轮')
print(f'  现状答对但 body 投票会选错 body 的:{cur_ok_bodybad} 轮 = {100*cur_ok_bodybad/n:.2f}pp 的风险敞口')
print(f'\n  相对现状 {100*OK.mean():.2f} 的潜在净空间:'
      f'{100*body_has/n - 100*OK.mean():+.2f}pp')

def _g(t):
    g = defaultdict(list)
    for i in range(8):
        if BK[t][i] is not None and SIG[t][i] is not None: g[BK[t][i]].append(i)
    return g


print('\n  第二级要做的决策规模:')
multi = [t for t in range(len(R)) if _g(t) and
         len({SIG[t][i] for i in _g(t)[max(_g(t), key=lambda k: (len(_g(t)[k]), -min(_g(t)[k])))]}) > 1]
print(f'  body 选定后仍需在多种投影间抉择的轮次:{len(multi)} 轮 = {100*len(multi)/n:.1f}%')
corr = [t for t in multi if any(TS[t][i] for i in _g(t)[max(_g(t), key=lambda k: (len(_g(t)[k]), -min(_g(t)[k])))])]
print(f'    其中正确投影确实在该 body 组内:{len(corr)} 轮 = {100*len(corr)/max(len(multi),1):.1f}%')
now = sum(1 for t in corr if OK[t])
print(f'    这些轮现状已答对 {now},第二级完美可再得 {len(corr)-now} 轮 = {100*(len(corr)-now)/n:+.2f}pp')

# ---------- 第二级的真实盈亏线,以及最朴素实现的端到端 ----------
print('\n' + '=' * 88)
print('第二级的盈亏线(在已选定的 body 组内部选投影)')
print('=' * 88)
cur_on_multi = sum(1 for t in multi if OK[t])
print(f'  需要决策的 {len(multi)} 轮上:现状答对 {cur_on_multi} = {100*cur_on_multi/len(multi):.1f}%')
print(f'                              完美第二级 {len(corr)} = {100*len(corr)/len(multi):.1f}%')
print(f'  ★第二级规则只需 > {100*cur_on_multi/len(multi):.1f}% 精度即可超过现状,'
      f'而不是跨 body 推翻多数所需的 92.5%')
print('  原因:第二级不推翻多数,它只在"body 已达成共识"之后决定输出粒度。')

print('\n' + '=' * 88)
print('最朴素实现:第一级 body 多数票 -> 第二级沿用现有簇内规则(列名多数票+形式规则)')
print('=' * 88)


def pick_body(t, proj_rule='colname'):
    g = _g(t)
    if not g: return None
    win = g[max(g, key=lambda k: (len(g[k]), -min(g[k])))]
    if proj_rule == 'exec':                       # 组内再按执行结果多数
        h = defaultdict(list)
        for i in win: h[SIG[t][i]].append(i)
        win = h[max(h, key=lambda s: (len(h[s]), -min(h[s])))]
    return rep(win, t)


for nm, rule in (('B1  body投票 + 列名多数票', 'colname'),
                 ('B2  body投票 + 组内执行结果多数票', 'exec')):
    v = []
    for t in range(len(R)):
        i = pick_body(t, rule)
        v.append(TS[t][i] if i is not None else False)
    v = np.array(v)
    w = int((v & ~OK).sum()); l = int((~v & OK).sum())
    d = defaultdict(list)
    for x, y, g_ in zip(v, OK, [int(r['dialog_id']) for r in R]): d[g_].append((x, y))
    im_new = np.mean([all(a for a, _ in u) for u in d.values()])
    im_old = np.mean([all(b for _, b in u) for u in d.values()])
    print(f'  {nm:<34} QM-TS {100*v.mean():>6.2f} ({100*v.mean()-100*OK.mean():+.2f})'
          f'  IM-TS {100*im_new:>6.2f} ({100*im_new-100*im_old:+.2f})   赢 {w} 输 {l}')
