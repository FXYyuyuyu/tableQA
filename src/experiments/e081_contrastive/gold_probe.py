#!/usr/bin/env python3
"""两问:
  Q1  e088 入池 -0.50 是簇间(最大簇被改变)还是簇内(同簇换了代表)造成的?
  Q2  把 **gold SQL** 当第 9 个候选放进池子,当前选择规则能不能把它选出来?

Q2 是选择层的上界探针:它把"正确答案在不在池里"这个变量彻底去掉——正确答案不但在池里,还是
逐字正确的。选不出来的部分就是选择规则**原理上**够不到的,再多再好的候选也救不了。
失败按已有的四类分解:
  簇间  gold 所在执行签名簇不是被选中的簇(需要簇级判别)
  簇内  被选簇 == gold 所在簇,但代表选成了另一个 TS 错的成员
        (同 dev 库签名相同而 TS 不同 —— 执行证据原理上不可辨)
  gold执行异常  gold 在 dev 库上报错或返回空,拿不到签名,被非空过滤器丢弃
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}


def repair(sql, db):
    if db not in _FSUP: _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    if s2: sql = s2
    return sql


LOADED = {}
for l in open('src/runs/e088_plansoft3/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); LOADED[(str(t['dialog_id']), t['turn_id'])] = t


def work(args):
    k, db, gold = args
    raw = (LOADED.get(k) or {}).get('pred_sql', '') or ''
    try: sql = repair(raw, db) if raw else ''
    except Exception: sql = raw
    ex = executor.run(sql or '', db)
    e88 = {'name': 'e088', 'sql': sql, 'status': ex.status, 'n_rows': ex.n_rows,
           'ts': bool(ex_correct(sql, gold, db)) if sql else False}
    # gold goes in RAW - no repair, no snapping: it is the reference answer by definition
    eg = executor.run(gold, db)
    g = {'name': 'GOLD', 'sql': gold, 'status': eg.status, 'n_rows': eg.n_rows, 'ts': True}
    return [e88, g]


R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
with ProcessPoolExecutor(max_workers=20) as ex:
    outs = list(ex.map(work, [((r['dialog_id'], r['turn_id']), r['db_id'], r['gold']) for r in R],
                       chunksize=8))
for r, o in zip(R, outs):
    cs = r['cands'] + o
    sigs = {}
    for c in cs:
        c['sig'] = None
        if c['status'] == 'ok' and c['n_rows'] > 0:
            e = executor.run(c['sql'] or '', r['db_id'])
            c['sig'] = sigs.setdefault((tuple(sorted(e.rows)), len(e.columns)), len(sigs))
    r['cands'] = cs
IDX = {c['name']: i for i, c in enumerate(R[0]['cands'])}
B8 = list(range(8)); E = IDX['e088']; G = IDX['GOLD']
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}


def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def groups(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def pick(r, pool):
    g = groups(r, pool)
    if not g: return pool[0]
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


# ---------------- Q1 ----------------
print('=== Q1  e088 入池 −0.50 的归因 ===')
pb = [pick(r, B8) for r in R]; pe = [pick(r, B8 + [E]) for r in R]
base = np.array([r['cands'][i]['ts'] for r, i in zip(R, pb)], int)
new = np.array([r['cands'][i]['ts'] for r, i in zip(R, pe)], int)
print(f'  基线 {100*base.mean():.2f} → 加 e088 {100*new.mean():.2f}  (Δ{100*(new.mean()-base.mean()):+.2f})')
chg = [i for i in range(len(R)) if pb[i] != pe[i]]
print(f'  被选候选发生改变的轮:{len(chg)}')


def kind(r, a, b):
    sa, sb = r['cands'][a]['sig'], r['cands'][b]['sig']
    return '簇间' if sa != sb else '簇内'


tab = defaultdict(lambda: [0, 0, 0])   # kind -> [变好, 变坏, 无变化]
for i in chg:
    k = kind(R[i], pb[i], pe[i])
    tab[k][0 if new[i] > base[i] else 1 if new[i] < base[i] else 2] += 1
print(f'  {"":6s} {"变好":>5s} {"变坏":>5s} {"无变化":>7s} {"净":>5s}')
for k in ('簇间', '簇内'):
    w, l, s = tab[k]
    print(f'  {k:6s} {w:5d} {l:5d} {s:7d} {w-l:+5d}')
w, l, _ = tab['簇间']; w2, l2, _ = tab['簇内']
print(f'  ⇒ 净 −{(l+l2)-(w+w2)} 轮 = {100*((l+l2)-(w+w2))/len(R):.2f}pp,'
      f'簇间贡献 {l-w:+d} 轮,簇内贡献 {l2-w2:+d} 轮')
# how does e088 enter the picture at all
jn = sum(1 for r in R if r['cands'][E]['sig'] is not None and
         r['cands'][E]['sig'] in {r['cands'][j]['sig'] for j in B8})
print(f'  e088 的签名与池中至少一个成员相同:{jn} 轮 ({100*jn/len(R):.1f}%);'
      f'独占新签名 {sum(1 for r in R if r["cands"][E]["sig"] is not None) - jn} 轮')

# ---------------- Q2 ----------------
print('\n=== Q2  gold 入池(第 9 个候选),规则能否选出来 ===')
P9 = B8 + [G]
p9 = [pick(r, P9) for r in R]
v9 = np.array([r['cands'][i]['ts'] for r, i in zip(R, p9)], int)
hit = np.array([i == G for i in p9], int)
print(f'  QM-TS  {100*base.mean():.2f}(8候选) → {100*v9.mean():.2f}(8+gold)  Δ{100*(v9.mean()-base.mean()):+.2f}')
print(f'  规则恰好选中 gold 本身:{hit.sum()} 轮 ({100*hit.mean():.2f}%)')
print(f'  选到 TS 正确的候选:{v9.sum()} 轮 ({100*v9.mean():.2f}%)  ⇒ 仍失手 {len(R)-v9.sum()} 轮')

fail = defaultdict(list)
for i, r in enumerate(R):
    if v9[i]: continue
    g = groups(r, P9)
    gs = r['cands'][G]['sig']
    if gs is None:
        fail['gold执行异常'].append(i); continue
    ps = r['cands'][p9[i]]['sig']
    fail['簇间' if ps != gs else '簇内'].append(i)
print(f'\n  失手 {len(R)-v9.sum()} 轮分解:')
for k in ('簇间', '簇内', 'gold执行异常'):
    n = len(fail[k])
    print(f'    {k:12s} {n:4d} 轮  {100*n/len(R):5.2f}pp')
# how big is gold's cluster vs the winning one, in the 簇间 failures
if fail['簇间']:
    sz_g, sz_w = [], []
    for i in fail['簇间']:
        r = R[i]; g = groups(r, P9)
        sz_g.append(len(g[r['cands'][G]['sig']])); sz_w.append(len(g[r['cands'][p9[i]]['sig']]))
    print(f'    簇间失手时:gold 簇平均 {np.mean(sz_g):.2f} 票 vs 胜出簇 {np.mean(sz_w):.2f} 票;'
          f'gold 是唯一成员的占 {100*np.mean([s == 1 for s in sz_g]):.0f}%')
print(f'\n  对照:gold 执行异常(dev 库报错或空结果)总计 '
      f'{sum(1 for r in R if r["cands"][G]["sig"] is None)} 轮')

# what if gold gets an equal-size slot instead of an extra one
print('\n  等规模替换(拿掉一个候选换 gold):')
SH = ['e055', 'e054', 'e056', 'e057', 'e005', 'e007', 'e020', 'NL']
for o, on in enumerate(SH):
    p = [pick(r, [j for j in B8 if j != o] + [G]) for r in R]
    v = np.array([r['cands'][i]['ts'] for r, i in zip(R, p)], int)
    print(f'    {on:6s} → gold   QM-TS {100*v.mean():6.2f}   选中gold {100*np.mean([i == G for i in p]):5.2f}%')

# ---------------- Q2b: gold 要多少张票才能赢 ----------------
print('\n=== Q2b  在 261 轮簇间失手上,gold 还差几票 ===')
need = []
for i in fail['簇间']:
    r = R[i]; g = groups(r, P9)
    gs = r['cands'][G]['sig']
    # largest-cluster tie-break prefers the group containing the smallest index, so a tie is
    # not always enough; require strictly more votes to be safe
    need.append(len(g[r['cands'][p9[i]]['sig']]) - len(g[gs]) + 1)
need = np.array(need)
print(f'  还差票数分布:' + '  '.join(f'{k}票 {int((need == k).sum())}轮'
                                 for k in range(1, int(need.max()) + 1)))
cum = 0
for k in range(1, 8):
    cum += int((need == k).sum())
    print(f'  若能再造 {k} 个"与 gold 同签名"的独立候选 → 追回 {cum:3d} 轮 '
          f'(+{100*cum/len(R):.2f}pp,QM-TS 上界 {100*(v9.sum()+cum)/len(R):.2f})')
print(f'  中位数 {int(np.median(need))} 票,均值 {need.mean():.2f} 票')

# ---------------- Q2c: "还差几票"其实等价于什么 ----------------
print('\n=== Q2c  这 261 轮上,8 候选里本来有几个是对的 ===')
nc = np.array([sum(r['cands'][j]['ts'] for j in B8) for r in R])
sel = np.array(fail['簇间'])
print(f'  全体 1203 轮平均 {nc.mean():.2f}/8 个候选正确')
print(f'  这 261 轮平均 {nc[sel].mean():.2f}/8 个正确;'
      f'其中 8 个全错 {int((nc[sel] == 0).sum())} 轮 ({100*(nc[sel] == 0).mean():.0f}%)')
print('  分布:' + '  '.join(f'{k}个对 {int((nc[sel] == k).sum())}轮' for k in range(0, 5)))
print(f'\n  ⇒ 正确候选与正确候选必然同签名(都对=同一答案),所以"再造 k 个与 gold 同签名的独立候选"'
      f'\n    就等于"让这些轮上再多 k 个候选答对" —— 共识规则要求**正确答案成为众数**,'
      f'\n    而这 261 轮上正确者平均只有 {nc[sel].mean():.2f}/8。这不是聚合方式问题,是准确率问题。')
