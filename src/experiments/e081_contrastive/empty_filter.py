#!/usr/bin/env python3
"""Q2:正确答案有可能是空集,不过滤空结果对最终指标有何影响?

当前规则给候选取执行签名的条件是 `status=='ok' and n_rows>0`;拿不到签名的候选**完全不参与
聚类**,永远不可能被选中(除非全池都没签名才回退 pool[0])。gold 探针显示 gold 自己在 dev 库上
就有 57 轮拿不到签名 —— 那些轮里正确答案被这道过滤器直接扔掉。

四档:
  A 当前     空/报错都排除
  B 收空     空结果作正常签名((), n_cols),报错仍排除
  C 全收     空作正常签名,报错并入一个 'ERR' 桶参与投票
  D 收空但殿后  空结果参与聚类,但最大簇并列时优先非空簇(空只在没有非空簇时胜出)
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from t2sql.genutil import ex_correct

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]


def sigwork(r):
    """Recompute per-candidate execution facts with the empty/error distinction kept."""
    out = []
    for c in r['cands']:
        e = executor.run(c['sql'] or '', r['db_id'])
        out.append({'status': e.status, 'n_rows': e.n_rows,
                    'key': (tuple(sorted(e.rows)), len(e.columns)) if e.status == 'ok' else None})
    g = executor.run(r['gold'], r['db_id'])
    return out, {'status': g.status, 'n_rows': g.n_rows}


with ProcessPoolExecutor(max_workers=20) as ex:
    facts = list(ex.map(sigwork, R, chunksize=8))
for r, (cf, gf) in zip(R, facts):
    for c, f in zip(r['cands'], cf): c.update(f)
    r['gold_status'], r['gold_rows'] = gf['status'], gf['n_rows']

ge = sum(1 for r in R if r['gold_status'] == 'ok' and r['gold_rows'] == 0)
gx = sum(1 for r in R if r['gold_status'] != 'ok')
print(f'gold 在 dev 库上:空结果 {ge} 轮 ({100*ge/len(R):.2f}%),执行报错 {gx} 轮 '
      f'⇒ 共 {ge+gx} 轮的正确答案拿不到签名')

SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}
def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db); _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def sig_of(c, mode):
    if c['status'] == 'ok' and c['n_rows'] > 0: return c['key']
    if c['status'] == 'ok' and c['n_rows'] == 0: return c['key'] if mode in ('B', 'C', 'D') else None
    return 'ERR' if mode == 'C' else None


def pick(r, mode):
    g = defaultdict(list)
    for i in range(8):
        s = sig_of(r['cands'][i], mode)
        if s is not None: g[s].append(i)
    if not g: return 0
    if mode == 'D':   # non-empty clusters win ties
        key = lambda s: (len(g[s]), s != 'ERR' and s[0] != (), -min(g[s]))
    else:
        key = lambda s: (len(g[s]), -min(g[s]))
    mem = g[max(g, key=key)]
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


V = {}
for mode, name in (('A', '当前:空/错都排除'), ('B', '收空,错仍排除'), ('C', '空+错全收'),
                   ('D', '收空但非空优先')):
    p = [pick(r, mode) for r in R]
    V[mode] = np.array([r['cands'][i]['ts'] for r, i in zip(R, p)], int)
    w = int(((V[mode] == 1) & (V['A'] == 0)).sum()); l = int(((V[mode] == 0) & (V['A'] == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    tag = '' if mode == 'A' else f'  Δ{100*(V[mode].mean()-V["A"].mean()):+5.2f}  赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}'
    print(f'  {mode} {name:18s} QM-TS {100*V[mode].mean():6.2f}{tag}')

# where it matters: turns whose gold is empty
m = np.array([r['gold_status'] == 'ok' and r['gold_rows'] == 0 for r in R])
print(f'\n=== 只看 gold 为空的 {m.sum()} 轮 ===')
for mode in 'ABCD':
    print(f'  {mode}  TS {100*V[mode][m].mean():6.2f}  ({int(V[mode][m].sum())}/{m.sum()})')
print(f'\n=== 只看 gold 非空的 {(~m).sum()} 轮 ===')
for mode in 'ABCD':
    print(f'  {mode}  TS {100*V[mode][~m].mean():6.2f}')
# how often does a候选 return empty at all
ce = np.mean([[c['status'] == 'ok' and c['n_rows'] == 0 for c in r['cands']] for r in R])
cx = np.mean([[c['status'] != 'ok' for c in r['cands']] for r in R])
print(f'\n候选层面:空结果占 {100*ce:.2f}%,执行报错占 {100*cx:.2f}%')
# among empty-returning candidates, how often are they TS-correct
tot = cor = 0
for r in R:
    for c in r['cands']:
        if c['status'] == 'ok' and c['n_rows'] == 0:
            tot += 1; cor += c['ts']
print(f'返回空的候选里 TS 正确的占 {100*cor/max(tot,1):.1f}% ({cor}/{tot});'
      f'  非空候选的正确率 {100*np.mean([c["ts"] for r in R for c in r["cands"] if c["n_rows"]>0]):.1f}%')

# ---------------- 边界:空簇要多大票才该赢 ----------------
print('\n=== 空簇胜出的票差门槛(空簇需 ≥ 最佳非空簇 + m 票)===')
def pick_m(r, m):
    g = defaultdict(list)
    for i in range(8):
        c = r['cands'][i]
        if c['status'] != 'ok': continue
        g[c['key']].append(i)
    if not g: return 0
    emp = {s: v for s, v in g.items() if s[0] == ()}
    non = {s: v for s, v in g.items() if s[0] != ()}
    best_non = max(non, key=lambda s: (len(non[s]), -min(non[s]))) if non else None
    best_emp = max(emp, key=lambda s: (len(emp[s]), -min(emp[s]))) if emp else None
    if best_emp is not None and (best_non is None or
                                 len(emp[best_emp]) >= len(non[best_non]) + m):
        mem = emp[best_emp]
    elif best_non is not None:
        mem = non[best_non]
    else:
        return 0
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))

GE = np.array([r['gold_status'] == 'ok' and r['gold_rows'] == 0 for r in R])
for m in range(0, 6):
    p = [pick_m(r, m) for r in R]
    v = np.array([r['cands'][i]['ts'] for r, i in zip(R, p)], int)
    w = int(((v == 1) & (V['A'] == 0)).sum()); l = int(((v == 0) & (V['A'] == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  m={m}  QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-V["A"].mean()):+5.2f})  '
          f'gold空的53轮 {100*v[GE].mean():5.2f}  其余 {100*v[~GE].mean():5.2f}  '
          f'赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi>3.84 else ""}')
print('  (m=99 等价于当前 A;m=0 等价于 B)')
