#!/usr/bin/env python3
"""e329 步骤 1:选择端逐条留一(复刻栈 sel.select 不剪枝无路由 + 现役 U/IX/NOJ2),四缓存(CoSQL/SParC × train/dev,TS 口径)。
每条规则去掉后:QM/IM 变化、轮赢/输、段赢/输(赢 = 去掉后变对 ⇒ 该规则有害)。另报投票 vs 最强单链按胜簇票数分档的净收益。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES
from repr_rule import metr
_GC = S._GC
SIGN0 = S.SIGN.copy()
FN = ['嵌套 −', 'DISTINCT +', '≥2 连接 +(已去)', 'GROUP BY −', '聚合 −', 'AS tN 别名 +']


def stage2(cands, db, rep_mode='form', ctx=None, F=None):
    F = F or {}
    if not F.get('no_r4'):
        un = [c for c in cands if not c['r4']]
        if un: cands = un
    if len(cands) < 2: return cands[0]
    if not F.get('no_cols'):
        cc = Counter(S.exq(c['sql'], db)['cols'] for c in cands if S.exq(c['sql'], db))
        if cc:
            t = max(cc.items(), key=lambda kv: kv[1])[0]
            cands = [c for c in cands if S.exq(c['sql'], db) and S.exq(c['sql'], db)['cols'] == t] or cands
    sg = F.get('sign', SIGN0)
    u = (lambda c: -_GC.UG(c['sql'], ctx)[0]) if (ctx is not None and not F.get('no_u')) else (lambda c: 0)
    ix = (lambda c: _GC.ix(c['sql'])) if not F.get('no_ix') else (lambda c: 0)
    return max(cands, key=lambda c: (u(c), ix(c), float(sg @ S.form(c['sql'])), -c['slot']))


def run(T, F):
    S.stage2 = lambda cands, db, rep_mode='form', ctx=None: stage2(cands, db, rep_mode, ctx, F)
    ck = None
    if F.get('tie_rev'): ck = lambda t, g, cands, s: (len(g[s]), min(cands[j]['slot'] for j in g[s]))
    return [S.select(t, prune=False, use_route=False, fb=not F.get('no_fb'), cluster_key=ck) for t in T]


V = {'R4 降级': dict(no_r4=1), '输出列多数': dict(no_cols=1), 'U 依据': dict(no_u=1), 'INTERSECT 优先': dict(no_ix=1),
     '空结果回退': dict(no_fb=1), '平票按槽序(→反序)': dict(tie_rev=1), '写法先验整体': dict(sign=np.zeros(6))}
for k in (0, 1, 3, 4, 5):
    s = SIGN0.copy(); s[k] = 0; V['先验:' + FN[k]] = dict(sign=s)
s = SIGN0.copy(); s[2] = 1; V['加回 ≥2 连接 +'] = dict(sign=s)

if __name__ == '__main__':
    for nm in CACHES:
        T = S.set_ctx(CACHES[nm]()); B = run(T, {}); q0, i0, D0 = metr(T, [b['ok'] for b in B])
        # 最强单链 / 投票分档
        by = defaultdict(list)
        for i, t in enumerate(T): by[t['did']].append(i)
        sc = [metr(T, [t['cands'][k]['ok'] for t in T])[:2] for k in range(8)]; kb = max(range(8), key=lambda k: sc[k][0])
        orc = metr(T, [any(c['ok'] for c in t['cands']) for t in T])[:2]
        print(f'===== {nm}: 现役 {q0:.2f}/{i0:.2f} | 最强单链 槽{kb} {sc[kb][0]:.2f}/{sc[kb][1]:.2f} | 单链均值 {np.mean([s[0] for s in sc]):.2f}/{np.mean([s[1] for s in sc]):.2f} | pass@8 {orc[0]:.2f}/{orc[1]:.2f}')
        lv = defaultdict(Counter)
        for t, b in zip(T, B):
            v = sum(1 for c in t['cands'] if c['sql'] and S.exq(c['sql'], t['db']) and S.exq(b['sql'], t['db']) and S.exq(c['sql'], t['db'])['sig'] == S.exq(b['sql'], t['db'])['sig'])
            k = '8' if v == 8 else ('6-7' if v >= 6 else ('4-5' if v >= 4 else '≤3')); x = t['cands'][kb]
            lv[k]['n'] += 1; lv[k]['投票对单链错'] += b['ok'] and not x['ok']; lv[k]['单链对投票错'] += x['ok'] and not b['ok']
        print('   胜簇票数档 n / 投票对·最强单链错 / 最强单链对·投票错: ' + ' | '.join(f"{k}: {lv[k]['n']} {lv[k]['投票对单链错']}/{lv[k]['单链对投票错']}" for k in ('8', '6-7', '4-5', '≤3')))
        for vn, F in V.items():
            X = run(T, F); q, im, DX = metr(T, [x['ok'] for x in X])
            w = sum(x['ok'] and not b['ok'] for x, b in zip(X, B)); l = sum(b['ok'] and not x['ok'] for x, b in zip(X, B))
            dw = sum(all(DX[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(DX[d]) for d in D0)
            print(f'   去掉 {vn:18s} Δ {q-q0:+.2f}/{im-i0:+.2f} 轮 {w}/{l} 段 {dw}/{dl}' + ('  ← 去掉更好' if w > l else ''), flush=True)
