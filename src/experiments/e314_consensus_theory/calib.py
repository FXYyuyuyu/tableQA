#!/usr/bin/env python3
"""e314 共识纠偏阈值的依据(零 GPU):按上一轮多数簇票数 v 分层,统计
  P(多数对 | v)、P(偏离链自己对 | v)(替换带来的单链收益 = 两者之差)、
  P(多数错且至少一条偏离链对 | v)(替换会抹掉的"对冲",即少数派正确的情形)。
数据:复刻栈候选(train 自造测试库口径 / dev 官方口径),执行签名按修复后 SQL 分簇。"""
import os, sys
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e286_em_select')]


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        st = defaultdict(lambda: [0, 0, 0, 0, 0])   # 轮数, 多数对, 偏离链数, 偏离链对, 多数错且有偏离链对
        for t in T:
            g = defaultdict(list)
            for c in t['cands']:
                e = S.exq(c['sql'], t['db'])
                if e is not None: g[e['sig']].append(c)
            if not g: continue
            w = max(g, key=lambda s: (len(g[s]), -min(c['slot'] for c in g[s])))
            v = len(g[w]); dev = [c for s in g if s != w for c in g[s]]
            mok = any(c['ok'] for c in g[w])
            r = st[v]; r[0] += 1; r[1] += mok; r[2] += len(dev); r[3] += sum(c['ok'] for c in dev); r[4] += (not mok) and any(c['ok'] for c in dev)
        print(f'== {sp}')
        print(f'   {"票数 v":<8}{"轮数":>6}{"P(多数对)":>11}{"P(偏离链对)":>12}{"替换单链收益":>12}{"多数错且有偏离链对":>18}')
        for v in sorted(st):
            n, m, d, dk, h = st[v]
            if n < 5: continue
            print(f'   {v:<8}{n:>6}{100*m/n:>10.1f}%{(100*dk/d if d else float("nan")):>11.1f}%{(100*(m/n - dk/d) if d else float("nan")):>+11.1f}{100*h/n:>17.1f}%')


if __name__ == '__main__':
    main()
