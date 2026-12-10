#!/usr/bin/env python3
"""e161-A:单链变强为什么换不成池分(dev,零 GPU;TS = chan_eval 官方标签,聚类 = 原库执行规范形)。

对每条换成形状版的链 c(e057 / e005 / e055):
  新答对轮 G(形状版对、原版错)与新答错轮 L(原版对、形状版错),按**现役池(原 8 条)**在该轮的状态分:
    池本已对 / 池错但池内有正解 / 池内无正解;
  再看"只把 c 换掉"后该轮池投票是否翻转(决定性)。
另:池错但池内有正解的轮("多数票错"轮)上,答对的链数分布,以及三条换成形状版后答对链数的变化。
"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from transform_probe import canon, run

CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
T = len(R)
Y = ['e139_e055fp', 'e139_plan2', 'e139_edit', 'e138a_full_hist', 'e139_e005', 'e139_e007', 'e142_chainrw_bankv2', 'e137_bi_compedit']
SW = {'e138a_full_hist': 'e160d_shape', 'e139_e005': 'e160d_shape_e005', 'e139_e055fp': 'e160d_shape_e055fp'}
ts = lambda c, t: bool(CH[c]['ts'].get(str(t), False))
sql = lambda c, t: CH[c]['sql'].get(str(t), '') or ''


def main():
    chans = Y + list(SW.values())
    jobs = sorted({(sql(c, t), R[t]['db_id']) for c in chans for t in range(T)})
    with ProcessPoolExecutor(max_workers=20) as ex: CAN = {a: canon(r) for a, r in ex.map(run, jobs, chunksize=64)}
    sig = lambda c, t: CAN.get((sql(c, t), R[t]['db_id']))

    def vote(pool, t):
        g = defaultdict(list)
        for c in pool:
            s = sig(c, t)
            if s is not None: g[s].append(c)
        if not g: return False
        best = max(g, key=lambda s: (len(g[s]), -min(pool.index(c) for c in g[s])))
        r = max(g[best], key=lambda c: (float(A.E.SIGN @ A.E.form(sql(c, t))), -pool.index(c)))
        return ts(r, t)
    base = {t: vote(Y, t) for t in range(T)}
    orc = {t: any(ts(c, t) for c in Y) for t in range(T)}
    state = lambda t: '池本已对' if base[t] else ('池错·池内有正解' if orc[t] else '池内无正解')
    print(f'dev {T} 轮;现役 8 条(简化数票)QM-TS {100*sum(base.values())/T:.2f};"多数票错但池内有正解" {sum(orc[t] and not base[t] for t in range(T))} 轮')
    for old, new in SW.items():
        pool = [new if c == old else c for c in Y]
        G = [t for t in range(T) if ts(new, t) and not ts(old, t)]
        L = [t for t in range(T) if ts(old, t) and not ts(new, t)]
        nv = {t: vote(pool, t) for t in range(T)}
        print(f'\n{old} → {new}:单链新答对 {len(G)} / 新答错 {len(L)}(净 {len(G)-len(L):+d})')
        for lab, S in (('新答对', G), ('新答错', L)):
            c = Counter(state(t) for t in S)
            flip = sum(1 for t in S if nv[t] != base[t])
            print(f'  {lab}:' + ' / '.join(f'{k} {v}({100*v/max(len(S),1):.0f}%)' for k, v in c.most_common()) + f';其中使池投票翻转 {flip}')
    # 多数票错轮上的答对链数
    M = [t for t in range(T) if orc[t] and not base[t]]
    pool3 = [SW.get(c, c) for c in Y]
    k0 = Counter(sum(ts(c, t) for c in Y) for t in M); k1 = Counter(sum(ts(c, t) for c in pool3) for t in M)
    win = lambda t, pool: max(Counter(sig(c, t) for c in pool if sig(c, t) is not None).values())
    print(f'\n"多数票错但池内有正解" {len(M)} 轮上,答对的链数分布(现役 → 三槽换形状):')
    for k in range(1, 9): print(f'  {k} 条答对:{k0[k]:>3} → {k1[k]:>3}')
    gap = Counter(win(t, Y) - sum(ts(c, t) for c in Y) for t in M)
    print('  胜出(错)簇票数 − 答对链数(= 至少还需翻几条才能翻盘的下界):' + ' / '.join(f'{d}:{v}' for d, v in sorted(gap.items())))


if __name__ == '__main__':
    main()
