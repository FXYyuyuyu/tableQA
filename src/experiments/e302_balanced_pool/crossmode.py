#!/usr/bin/env python3
"""e302 J5:均衡池上"跨推理模式一致"能否作选择信号(train 自造测试库口径)。P1 槽 0–3 展开、4–7 不展开。
有分歧的轮:胜出簇 W vs 次大簇 R;条件 = R 同时得到两种模式支持而 W 只来自一种模式(另加票差约束),改选 R 的 改对 / 改错。
另报 按簇的模式覆盖分层的簇正确率。"""
import os, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path.insert(0, os.path.join(REPO, 'src/experiments/e302_balanced_pool'))
sys.path.insert(0, os.path.join(REPO, 'src/experiments/e289_new_chains'))
import eval_slot as ES
import evaluate as EV
S = ES.S
mode = lambda slots: ('双模式' if {s < 4 for s in slots} == {True, False} else ('仅展开' if all(s < 4 for s in slots) else '仅不展开'))


def main():
    P = ES.label(S.prepare('train', runs=EV.P1, tag='e302_p1'))
    acc = Counter(); c = Counter()
    for t in P:
        info = {}; ch = S.select(t, info=info); g = info.get('groups', {})
        for k, mem in g.items():
            m = mode([t['cands'][j]['slot'] for j in mem]); acc[(m, 'n')] += 1; acc[(m, 'ok')] += any(t['cands'][j]['ok'] for j in mem)
        if len(g) < 2 or 'win' not in info: continue
        w = info['win']; r = sorted([k for k in g if k != w], key=lambda k: (-len(g[k]), min(t['cands'][j]['slot'] for j in g[k])))[0]
        mw, mr = mode([t['cands'][j]['slot'] for j in g[w]]), mode([t['cands'][j]['slot'] for j in g[r]])
        rok = any(t['cands'][j]['ok'] for j in g[r])
        for nm, cond in (('R 双模式、W 单模式', mr == '双模式' and mw != '双模式'),
                         ('R 双模式、W 单模式、票差 ≤1', mr == '双模式' and mw != '双模式' and len(g[w]) - len(g[r]) <= 1),
                         ('R 双模式、W 单模式、票差 ≤2', mr == '双模式' and mw != '双模式' and len(g[w]) - len(g[r]) <= 2)):
            if cond: c[(nm, 'n')] += 1; c[(nm, 'w')] += rok and not ch['ok']; c[(nm, 'l')] += ch['ok'] and not rok
    print('簇正确率(有分歧与无分歧轮的全部簇):', {m: f'{100*acc[(m, "ok")]/acc[(m, "n")]:.1f}%({acc[(m, "n")]})' for m in ('双模式', '仅展开', '仅不展开')})
    for nm in ('R 双模式、W 单模式', 'R 双模式、W 单模式、票差 ≤1', 'R 双模式、W 单模式、票差 ≤2'):
        print(f'   {nm}:开火 {c[(nm, "n")]},改对/改错 {c[(nm, "w")]}/{c[(nm, "l")]}')


if __name__ == '__main__':
    main()
