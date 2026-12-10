#!/usr/bin/env python3
"""e309 用户第 2 问:剪枝规则是否剪掉大量正确票。复刻栈(e273 sel)逐轮比较 不剪枝 vs 剪枝:
剪枝改变决定的轮,按被剪掉的那个原多数簇的票数分层,报 改对 / 改错;另报"票数感知剪枝"(只剪票数 ≤k 的簇)的 QM / 整段。
train 自造测试库口径(em_class.load),dev 官方测试库口径。"""
import os, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e286_em_select')]


def select_va(S, t, k):
    """同 sel.select(prune=True, fb=True, rep_mode='form', use_route=True),但剪枝只剪票数 ≤ k 的簇(k=None 即原规则,k=0 即不剪)。"""
    db = t['db']; cands = [dict(c) for c in t['cands']]
    if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
    g = defaultdict(list)
    for j, c in enumerate(cands):
        e = S.exq(c['sql'], db)
        if e is not None: g[e['sig']].append(j)
    if not g: return cands[0], None
    if k != 0 and len(g) >= 2:
        H = {j: S.hit(t['q'], cands[j]['sql'], db) for j in range(len(cands))}
        surv = [s for s in g if not (all(H[j] for j in g[s]) and (k is None or len(g[s]) <= k))]
        if surv: g = {s: g[s] for s in surv}
    s_ = max(g, key=lambda s: (len(g[s]), -min(cands[j]['slot'] for j in g[s]))); mem = g[s_]
    if s_[0] == ():
        h = defaultdict(list)
        for j, c in enumerate(cands):
            e = S.exq(c['sql'], db)
            if e is not None: h[(e['sig'], S.K_p4(c['sql'], db))].append(j)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), -min(cands[j]['slot'] for j in h[s])))]
    return S.stage2([cands[j] for j in mem], db), len(g.get(s_, [])) if s_ in g else None


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        D = defaultdict(list)
        for i, t in enumerate(T): D[t['did']].append(i)
        res = {}
        for k in (0, 2, 3, 4, None):
            res[k] = [select_va(S, t, k)[0]['ok'] for t in T]
        base = res[0]; pr = res[None]
        c = Counter()
        for i, t in enumerate(T):
            if base[i] == pr[i]: continue
            # 被剪掉的 = 不剪枝时的胜出簇;取其票数
            info = {}; S.select(t, prune=False, info=info)
            v = len(info['groups'][info['win']]) if 'win' in info else 0
            band = '1–3 票' if v <= 3 else ('4–5 票' if v <= 5 else '6–8 票')
            c[(band, 'gain' if pr[i] and not base[i] else 'loss')] += 1
        im = lambda o: sum(all(o[i] for i in v) for v in D.values())
        print(f'== {sp}:{len(T)} 轮 / {len(D)} 段')
        print('   剪枝改变决定的轮(按被剪掉的原多数簇票数):' + ';'.join(f'{b} 改对/改错 {c[(b, "gain")]}/{c[(b, "loss")]}' for b in ('1–3 票', '4–5 票', '6–8 票')))
        for k, nm in ((0, '不剪枝'), (2, '只剪 ≤2 票'), (3, '只剪 ≤3 票'), (4, '只剪 ≤4 票'), (None, '现役剪枝(不限票数)')):
            o = res[k]
            print(f'   {nm:<16} QM {100*sum(o)/len(o):.2f}  整段 {100*im(o)/len(D):.2f}  对现役 赢/输 {sum(a and not b for a, b in zip(o, pr))}/{sum(b and not a for a, b in zip(o, pr))}')


def deploy(k, tag):
    """dev:复刻栈在"剪枝只剪 ≤k 票"(k=0 不剪)下与现役选择不同的轮,把 e286 提交换成新选择,写 pred_<tag>_X.sql(之后走 e307b 写法改写链)。"""
    import em_class as EC, json
    S, T = EC.load('dev')
    R = [json.loads(l) for l in open(os.path.join(REPO, 'src/experiments/e081_contrastive/cache.jsonl'))]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open(os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_X.sql'), encoding='utf-8')]
    it = iter(lines); sub = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): sub.append(next(it))
    n = 0
    for q, t in enumerate(T):
        a, b = select_va(S, t, None)[0], select_va(S, t, k)[0]
        if a['sql'] != b['sql'] and S.exq(a['sql'], t['db']) != S.exq(b['sql'], t['db']): sub[q] = b['sql']; n += 1
    it = iter(sub)
    with open(os.path.join(REPO, f'src/experiments/e309_prune_tables/pred_{tag}_X.sql'), 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(next(it) + '\n')
    print(f'{tag}:换选 {n} 轮')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'deploy':
        deploy(0, 'noprune'); deploy(3, 'prune3')
    else:
        main()
