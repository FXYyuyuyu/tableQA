#!/usr/bin/env python3
"""用户指出的问题:多轮 IM 指标差、多轮机制不突出。

QM-TS 71.40 但 IM-TS 49.10 —— IM 要求**整段对话每一轮都对**,所以它对"最弱一环"极度敏感。
本脚本把 IM 的损失拆开,回答:
  1. 49.10 相对"各轮独立"的期望是高还是低?(即多轮误差是**相关的**还是独立的)
  2. 断在哪一轮?
  3. 有多少段对话是"只差一轮"?(=IM 的可及边际)
  4. 级联:某轮答错后,后续轮的正确率掉多少?这是多轮机制唯一能作用的地方
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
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
def sig_of(sql, db):
    e = executor.run(sql or '', db)
    if e.status != 'ok': return None
    return (tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), tuple(c.lower() for c in e.columns))
def pick(r):
    g = defaultdict(list)
    for i in range(8):
        s = sig_of(r['cands'][i]['sql'], r['db_id'])
        if s is not None: g[s].append(i)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))

ok = np.array([r['cands'][pick(r)]['ts'] for r in R], int)
dlg = defaultdict(list)
for r, o in zip(R, ok): dlg[str(r['dialog_id'])].append((r['turn_id'], bool(o)))
for d in dlg: dlg[d].sort()
Ls = np.array([len(v) for v in dlg.values()])
IM = np.array([all(o for _, o in v) for v in dlg.values()])
print(f'QM-TS {100*ok.mean():.2f}  |  IM-TS {100*IM.mean():.2f}  |  {len(dlg)} 段对话,'
      f'平均 {Ls.mean():.2f} 轮')

print('\n=== 1. 多轮误差是相关的还是独立的 ===')
p = ok.mean()
exp_ind = np.mean([p ** len(v) for v in dlg.values()])
print(f'  若各轮独立(每轮 p={100*p:.2f}%):IM 期望 {100*exp_ind:.2f}')
print(f'  实测 IM {100*IM.mean():.2f}  ⇒ {"高于" if IM.mean() > exp_ind else "低于"}独立期望 '
      f'{100*abs(IM.mean()-exp_ind):.2f}pp')
print(f'  ⇒ 误差在对话内是**{"正相关(错误扎堆,IM 比独立情形好)" if IM.mean() > exp_ind else "负相关"}**')
print(f'\n  按对话长度:')
print(f'  {"轮数":>4s} {"对话数":>5s} {"IM":>7s} {"独立期望":>8s} {"逐轮QM":>7s}')
for L in sorted(set(Ls.tolist())):
    m = Ls == L
    ks = [v for v in dlg.values() if len(v) == L]
    qm = np.mean([o for v in ks for _, o in v])
    print(f'  {L:4d} {m.sum():5d} {100*IM[m].mean():7.2f} {100*qm**L:8.2f} {100*qm:7.2f}')

print('\n=== 2. 断在哪一轮 ===')
first_bad = [next((t for t, o in v if not o), None) for v in dlg.values()]
c = Counter(x for x in first_bad if x is not None)
print('  首个错误轮的位置:' + '  '.join(f'turn{k} {c[k]}段({100*c[k]/len(dlg):.1f}%)'
                                   for k in sorted(c)))
print(f'  全对 {int(IM.sum())} 段({100*IM.mean():.1f}%)')

print('\n=== 3. "只差一轮"的对话 = IM 的可及边际 ===')
nbad = np.array([sum(1 for _, o in v if not o) for v in dlg.values()])
print('  错误轮数分布:' + '  '.join(f'{k}轮错 {int((nbad==k).sum())}段' for k in range(0, 6)))
one = int((nbad == 1).sum())
print(f'  ⇒ **只错一轮的有 {one} 段({100*one/len(dlg):.1f}%)**;若这些全修好,'
      f'IM 从 {100*IM.mean():.2f} → {100*(IM.sum()+one)/len(dlg):.2f}(+{100*one/len(dlg):.2f})')
print(f'    而这只需要修对 {one} 轮 = 全部 {int(nbad.sum())} 个错误轮的 {100*one/nbad.sum():.1f}%')

print('\n=== 4. 级联:前一轮答错对本轮的影响 ===')
aft_ok, aft_bad = [], []
for v in dlg.values():
    for i in range(1, len(v)):
        (aft_ok if v[i-1][1] else aft_bad).append(v[i][1])
print(f'  前轮对 → 本轮正确率 {100*np.mean(aft_ok):.2f}  (n={len(aft_ok)})')
print(f'  前轮错 → 本轮正确率 {100*np.mean(aft_bad):.2f}  (n={len(aft_bad)})')
print(f'  **级联代价 {100*(np.mean(aft_ok)-np.mean(aft_bad)):.2f}pp**')
# 控制轮深(深轮本来就难,且更可能前轮错)
print(f'\n  控制轮深后:')
print(f'  {"轮深":6s} {"前轮对":>8s} {"前轮错":>8s} {"差":>7s} {"n对/n错":>10s}')
for d in (1, 2, 3):
    a, b = [], []
    for v in dlg.values():
        if len(v) > d:
            (a if v[d-1][1] else b).append(v[d][1])
    if a and b:
        print(f'  turn{d:<2d} {100*np.mean(a):8.2f} {100*np.mean(b):8.2f} '
              f'{100*(np.mean(a)-np.mean(b)):7.2f} {len(a):5d}/{len(b):<4d}')

# ================= 5. IM 的杠杆在哪一轮 =================
print('\n=== 5. IM 的杠杆:把某一轮深全部改对,IM 能到多少 ===')
def im_if_fix(depths):
    """把指定轮深的所有轮当作答对,重算 IM。"""
    return np.mean([all(o or (min(t, 3) in depths) for t, o in v) for v in dlg.values()])
n_at = Counter(min(t, 3) for v in dlg.values() for t, _ in v)
bad_at = Counter(min(t, 3) for v in dlg.values() for t, o in v if not o)
print(f'  {"轮深":6s} {"该深总轮数":>9s} {"错误轮":>6s} {"全修对后IM":>10s} {"ΔIM":>7s} {"每修1轮换IM":>11s}')
for d in range(4):
    im2 = im_if_fix({d})
    d_im = 100 * (im2 - IM.mean())
    per = d_im / max(bad_at[d], 1) * len(dlg) / 100
    lab = f'turn{d}' if d < 3 else 'turn3+'
    print(f'  {lab:6s} {n_at[d]:9d} {bad_at[d]:6d} {100*im2:10.2f} '
          f'{d_im:+7.2f} {d_im/max(bad_at[d],1):11.3f}pp/轮')
print(f'  对照:每修 1 轮对 QM 的贡献恒为 {100/len(R):.3f}pp/轮(与轮深无关)')
print(f'\n  ⇒ **turn0 每修对一轮换来的 IM 是最深轮的 '
      f'{(100*(im_if_fix({0})-IM.mean())/max(bad_at[0],1)) / max(100*(im_if_fix({3})-IM.mean())/max(bad_at[3],1), 1e-9):.1f} 倍**')

# ================= 6. 按轮深分配算力(用户提案 3 的可测替代) =================
print('\n=== 6. 算力分配:全池只用在部分轮深,其余轮退回单候选 e055 ===')
BEST = 0   # e055 在 cands 中的下标
sel = {(r['dialog_id'], r['turn_id']): pick(r) for r in R}
def eval_alloc(full_depths):
    """full_depths 内的轮用 8 候选选择,其余轮直接用主候选 e055。"""
    o = []
    for r in R:
        d = min(r['turn_id'], 3)
        i = sel[(r['dialog_id'], r['turn_id'])] if d in full_depths else BEST
        o.append(r['cands'][i]['ts'])
    o = np.array(o, int)
    dd = defaultdict(list)
    for r, x in zip(R, o): dd[str(r['dialog_id'])].append((r['turn_id'], bool(x)))
    im = np.mean([all(y for _, y in sorted(v)) for v in dd.values()])
    cost = np.mean([8 if min(r['turn_id'], 3) in full_depths else 1 for r in R])
    return 100 * o.mean(), 100 * im, cost
print(f'  {"配置":26s} {"QM-TS":>7s} {"IM-TS":>7s} {"平均候选数":>9s}')
for nm, ds in (('全轮 8 候选(现部署)', {0,1,2,3}), ('只 turn0 用 8 候选', {0}),
               ('只 turn0-1 用 8 候选', {0,1}), ('只 turn1+ 用 8 候选(不投 turn0)', {1,2,3}),
               ('只 turn2+ 用 8 候选', {2,3}), ('全轮单候选 e055', set())):
    q, i, c = eval_alloc(ds)
    print(f'  {nm:26s} {q:7.2f} {i:7.2f} {c:9.2f}')
