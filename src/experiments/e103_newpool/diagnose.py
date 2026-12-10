#!/usr/bin/env python3
"""重组池诊断:多样性、选择规则下的池成绩、逐路线留一贡献 —— 与旧池 8B 同口径并列。

选择规则与部署一致:收空签名(非空=(行集,列数);空=((),列名)) + 最大簇 + 簇内列名多数票
+ 形式规则打破平局 + 候选优先序兜底。
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)


def form_v(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def norm_form(s):
    s = (s or '').strip().rstrip(';').replace('"', "'").replace('`', '')
    return re.sub(r'\s+', ' ', s).strip().lower()


def load(path, sig_from_cache):
    """返回 NAMES, SIG(逐轮逐候选签名/None), COL, FRM, TXT, TS, DLG"""
    R = [json.loads(l) for l in open(path, encoding='utf-8')]
    NAMES = [c['name'] for c in R[0]['cands']]
    SIG, COL, FRM, TXT, TS = [], [], [], [], []
    for r in R:
        ss, cc, ff, xx, tt = [], [], [], [], []
        for c in r['cands']:
            if sig_from_cache:                       # 旧池缓存:已存 sig id(仅非空结果)
                ok = c['status'] == 'ok'
                s = ('SIG', c['sig']) if (ok and c.get('sig') is not None) else \
                    (('EMPTY', c['n_cols']) if ok else None)
                cols = None
            else:                                    # 新池缓存:存了列名,可用收空签名
                cols = tuple(c['cols']) if c['cols'] is not None else None
                # 执行签名(与部署一致):非空 = (排序后行集, 列数),以 rhash 代表行集;空 = ((), 列名)
                # 更正:此前误用 SQL 文本作非空签名,等于按写法聚类(见 patch_sig.py)
                s = None if cols is None else (
                    ('EMPTY', cols) if c['n_rows'] == 0 else ('ROWS', c['rhash'], c['n_cols']))
            ss.append(s); cc.append(cols)
            ff.append(float(SIGN @ form_v(c['sql']))); xx.append(norm_form(c['sql']))
            tt.append(bool(c['ts']))
        SIG.append(ss); COL.append(cc); FRM.append(ff); TXT.append(xx); TS.append(tt)
    return NAMES, SIG, COL, FRM, TXT, np.array(TS), np.array([int(r['dialog_id']) for r in R])


def make_pick(SIG, COL, FRM):
    def pick(t, idxs):
        g = defaultdict(list)
        for i in idxs:
            if SIG[t][i] is not None:
                g[SIG[t][i]].append(i)
        if not g:
            return idxs[0]
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) < 2:
            return min(mem)
        lv = [i for i in mem if COL[t][i] is not None]
        if len(lv) >= 2:
            cc = Counter(COL[t][i] for i in lv)
            top = max(cc.items(), key=lambda kv: kv[1])[0]
            lv = [i for i in lv if COL[t][i] == top] or mem
        else:
            lv = mem
        return max(lv, key=lambda i: (FRM[t][i], -i))
    return pick


def profile(tag, NAMES, SIG, COL, FRM, TXT, TS, DLG, idxs=None):
    NT, NC = TS.shape
    idxs = list(range(NC)) if idxs is None else sorted(idxs)
    pick = make_pick(SIG, COL, FRM)
    ok = np.array([TS[t][pick(t, idxs)] for t in range(NT)])
    byd = defaultdict(list)
    for v, g in zip(ok, DLG):
        byd[g].append(v)
    im = float(np.mean([all(v) for v in byd.values()]))
    orc = 100 * TS[:, idxs].any(1).mean()
    ea = []
    for a, b in itertools.combinations(idxs, 2):
        bw = ((~TS[:, a]) & (~TS[:, b])).sum(); aw = ((~TS[:, a]) | (~TS[:, b])).sum()
        ea.append(bw / max(aw, 1))
    nden = np.mean([len({SIG[t][i] if SIG[t][i] is not None else ('ERR', i) for i in idxs})
                    for t in range(NT)])
    nfrm = np.mean([len({TXT[t][i] for i in idxs}) for t in range(NT)])
    return dict(tag=tag, k=len(idxs), qm=100 * ok.mean(), im=100 * im, oracle=orc,
                err_agree=100 * float(np.mean(ea)), n_den=float(nden), n_form=float(nfrm),
                strength=float(np.mean([100 * TS[:, i].mean() for i in idxs])), ok=ok)


def show(p):
    print(f'  {p["tag"]:<26} QM-TS {p["qm"]:5.2f} | IM-TS {p["im"]:5.2f} | 池含正解 {p["oracle"]:5.2f} '
          f'| 错误一致率 {p["err_agree"]:5.1f}% | 执行结果种数 {p["n_den"]:4.2f} '
          f'| 写法种数 {p["n_form"]:4.2f} | 均强 {p["strength"]:5.2f}')


NEW = load(os.path.join(HERE, 'cache27.jsonl'), sig_from_cache=False)
OLD = load('src/experiments/e081_contrastive/cache.jsonl', sig_from_cache=True)

print('=' * 108)
print('【单条路线】')
for tag, (NAMES, _, _, _, _, TS, _) in (('新池 27B', NEW), ('旧池 8B', OLD)):
    print(f'  {tag}:')
    for i, n in enumerate(NAMES):
        print(f'      {n:<26} {100*TS[:, i].mean():5.2f}')

print('\n' + '=' * 108)
print('【池整体 —— 与部署一致的选择规则】')
pn = profile('新池 6 条路线 (27B)', *NEW); show(pn)
po8 = profile('旧池 8 候选 (8B)', *OLD); show(po8)
OLD_SIX = [0, 3, 4, 5, 6, 7]
po6 = profile('旧池 6 条路线 (8B)', *OLD, idxs=OLD_SIX); show(po6)

print('\n' + '=' * 108)
print('【留一:移除单条路线的代价 / 仅它答对的轮数】(新池)')
NAMES, SIG, COL, FRM, TXT, TS, DLG = NEW
full = pn['qm']
rows = []
for i, n in enumerate(NAMES):
    rest = [j for j in range(len(NAMES)) if j != i]
    q = profile('loo', NAMES, SIG, COL, FRM, TXT, TS, DLG, idxs=rest)['qm']
    only = int((TS[:, i] & ~TS[:, rest].any(1)).sum())
    rows.append((n, 100 * TS[:, i].mean(), q - full, only))
for n, solo, d, only in sorted(rows, key=lambda r: r[2]):
    print(f'  {n:<26} 单独 {solo:5.2f} | 留一 Δ {d:+5.2f} | 仅它答对 {only:3d} 轮')

print('\n' + '=' * 108)
print('【选择层失败形态】(池中有正解却没选中)')
for tag, P, D in (('新池 27B', pn, NEW), ('旧池 8B', po8, OLD)):
    NAMES, SIG, COL, FRM, TXT, TS, DLG = D
    NT = TS.shape[0]
    pick = make_pick(SIG, COL, FRM)
    idxs = list(range(TS.shape[1]))
    lost, nclu, winn, corrn = 0, [], [], []
    for t in range(NT):
        if not TS[t].any():
            continue
        p = pick(t, idxs)
        cnt = Counter(SIG[t][i] for i in idxs if SIG[t][i] is not None)
        if not TS[t][p]:
            lost += 1
            nclu.append(len(cnt))
            winn.append(cnt[SIG[t][p]] if SIG[t][p] is not None else 0)
            cs = [cnt[SIG[t][i]] for i in idxs if TS[t][i] and SIG[t][i] is not None]
            corrn.append(max(cs) if cs else 0)
    k = TS.shape[1]
    print(f'  {tag}: 选择层失败 {lost} 轮 = {100*lost/NT:.2f}pp | 这些轮平均 {np.mean(nclu):.2f} 个执行结果 '
          f'| 胜出(错)簇 {np.mean(winn):.2f}/{k} 票 | 正解簇 {np.mean(corrn):.2f}/{k} 票')
