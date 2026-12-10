#!/usr/bin/env python3
"""e317 D1(J5 先算作用面,只看 train;dev 留到配置冻结后跑一次):
1. 复刻栈 / 朴素 SC / pass@8;丢分轮分类(胜簇含正解 = 代表挑错;正解在别的簇;池内无解)。
2. 分级共识的作用面:两簇对决时对称相似度翻不动多数(差 = (n_A − n_B)(1 − s)),只有 ≥3 簇的轮可能改选 ⇒ 数 ≥3 簇轮里可修 / 风险。
3. 先行后列:按"同一批行、投影不同"(执行结果投影包含)把簇连成行组;行组票数 vs 簇票数 ⇒ 可修 / 风险(按投影变体换选)。"""
import sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L


def rowgroups(t, cl):
    """簇间"同一批行"关系的连通分量 → 每簇所属组号。"""
    R = [L.res(t['cands'][m[0]]['sql'], t['db']) for _, m in cl]
    par = list(range(len(cl)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i in range(len(cl)):
        for j in range(i + 1, len(cl)):
            if L.same_rows(R[i], R[j]): par[f(i)] = f(j)
    return [f(i) for i in range(len(cl))]


def main(name):
    T = L.load(name)
    ok = np.array([[c['ok'] for c in t['cands']] for t in T])
    b = np.array([L.base_pick(t)['ok'] for t in T]); sc = np.array([L.sc_pick(t)['ok'] for t in T])
    print(f'== {name}  轮 {len(T)}  复刻栈 {L.fmt(L.metr(T, b))} | 朴素 SC {L.fmt(L.metr(T, sc))} | pass@8 {100 * ok.any(1).mean():.2f}')
    cat = Counter(); ncl = Counter(); fix = Counter(); risk = Counter(); rg_tab = Counter()
    for i, t in enumerate(T):
        cl = L.clusters(t)
        if not cl: cat['全报错'] += 1; continue
        cok = [any(t['cands'][j]['ok'] for j in m) for _, m in cl]
        pick = L.base_pick(t); win = next((k for k, (_, m) in enumerate(cl) if any(t['cands'][j] is pick or t['cands'][j]['sql'] == pick['sql'] for j in m)), 0)
        k = '≥3簇' if len(cl) >= 3 else f'{len(cl)}簇'
        if b[i]: cat['答对'] += 1; ncl[('答对', k)] += 1
        elif cok[win]: cat['胜簇含正解(代表挑错)'] += 1; ncl[('代表', k)] += 1
        elif any(cok): cat['正解在别簇'] += 1; ncl[('别簇', k)] += 1
        else: cat['池内无解'] += 1; ncl[('无解', k)] += 1
        # 行组
        g = rowgroups(t, cl); gv = Counter()
        for k2, (_, m) in enumerate(cl): gv[g[k2]] += len(m)
        top = max(gv.values()); tg = [x for x in gv if gv[x] == top]
        wg = g[win]
        if len(set(g)) < len(cl):                      # 存在"同行不同投影"的簇对
            merged = gv[wg] > len(cl[win][1])
            # 行组投票会换组吗?
            switch_grp = wg not in tg
            corr_grp = {g[k2] for k2 in range(len(cl)) if cok[k2]}
            if b[i]:
                rg_tab['胜簇对 · 行组投票会换组(风险)' if switch_grp else '胜簇对 · 不换组'] += 1
            else:
                if any(cok):
                    if switch_grp and any(x in corr_grp for x in tg): rg_tab['胜簇错 · 换到含正解的组(可修)'] += 1
                    elif switch_grp: rg_tab['胜簇错 · 换组但新组无正解'] += 1
                    elif wg in corr_grp: rg_tab['胜簇错 · 正解在胜簇同组(投影变体)'] += 1
                    else: rg_tab['胜簇错 · 正解在别组且不换'] += 1
                else: rg_tab['胜簇错 · 池内无解'] += 1
            rg_tab['有同行簇对的轮'] += 1
    n = len(T)
    print('丢分分类:', ', '.join(f'{k} {v} ({100 * v / n:.1f}%)' for k, v in cat.most_common()))
    print('按簇数:', ', '.join(f'{a}/{k} {v}' for (a, k), v in sorted(ncl.items())))
    print('行组(执行投影包含):', ', '.join(f'{k} {v}' for k, v in rg_tab.most_common()))


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['train']: main(nm)
