#!/usr/bin/env python3
"""e317 D2:子句层面的错误相关性(解释按子句拼接为什么拼不出池外正解)。
gold 与候选同样规范化(别名 → 表名),逐子句比较规范化键(键相同是"写法相同",比执行等价更严,故"成员写对"偏低估)。
按轮类别(复刻栈答对 / 选错 / 池内无解)报:各子句"多数取值 = gold"比例、"至少一个成员 = gold"比例,
以及"每个子句都有成员写对、但没有成员全对"的轮数(= 子句拼接在写法层面可能救的面)。"""
import sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
import syn as Y
CL = ('from',) + Y.CLAUSES


def main(name):
    T = L.load(name)
    stat = defaultdict(lambda: defaultdict(list)); n_comb = Counter(); n_cat = Counter(); n_wrong = defaultdict(list)
    for t in T:
        b = L.base_pick(t)['ok']; anyok = any(c['ok'] for c in t['cands'])
        cat = '答对' if b else ('选错' if anyok else '池内无解')
        g = Y.normalize(t['gold'], t['db'])
        P = Y.parsed(t)
        if g is None or not P: continue
        gk = Y.keys(g)
        if gk['from'][0] == 'SETOP' or any(k['from'][0] == 'SETOP' for _, _, k in P): continue
        n_cat[cat] += 1
        allhit = True; nw = 0
        for c in CL:
            vals = Counter(k[c] for _, _, k in P)
            maj = vals.most_common(1)[0][0]
            stat[cat][c].append((maj == gk[c], gk[c] in vals))
            allhit &= gk[c] in vals; nw += maj != gk[c]
        n_wrong[cat].append(nw)
        if allhit and not any(all(k[c] == gk[c] for c in CL) for _, _, k in P): n_comb[cat] += 1
    print(f'== {name}(非集合运算轮)')
    for cat in ('答对', '选错', '池内无解'):
        s = stat[cat]
        line = '  '.join(f'{c} {100 * np.mean([a for a, _ in s[c]]):.0f}/{100 * np.mean([b for _, b in s[c]]):.0f}' for c in CL)
        print(f'  {cat} {n_cat[cat]} 轮 | 多数=gold% / 有成员=gold%:{line}')
        print(f'     多数取值与 gold 不同的子句数 均值 {np.mean(n_wrong[cat]):.2f},分布 {sorted(Counter(n_wrong[cat]).items())};'
              f'每子句都有成员写对但无成员全对 {n_comb[cat]} 轮')


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['train']: main(nm)
