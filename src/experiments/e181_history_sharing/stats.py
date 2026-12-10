#!/usr/bin/env python3
"""e181:各自历史 vs 共享历史的取舍(用户第 4 点),用现役 8 链已有输出量化(零 GPU)。
H1 有效多样性:各轮"本链上一轮答对"(站在正确历史上)的链数分布;其中本轮答对的比例。
H2 选择信号不回流 / 拼接轨迹:本轮选中簇里是否有链,其上一轮答案 = 上一轮选中答案(自洽);自洽与否的本轮正确率。
H3 各自历史对选择器错误的保护:上一轮选错但池里有链答对时,站在正确历史上的链本轮表现。
H4 条件共享(只在上一轮多数派足够大时,把落单链的历史换成多数派):按多数派票数 θ 统计
    落单链"上一轮本就答对"(换掉会伤)与"多数派答对"(换了有望救)的数量。
选择 = 简化多数投票(最大执行簇 → 写法先验 → 位置)。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
from blocs import load


def groups(k, SIG):
    g = defaultdict(list)
    for n in A.NM:
        if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
    return g


def pick(k, SIG, FORM):
    g = groups(k, SIG)
    if not g: return None, [], g
    best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
    return best, g[best], g


for split in ('train', 'dev'):
    keys, OK, SIG, FORM = load(split)
    sel = {}; selok = {}
    for k in keys:
        s, mem, g = pick(k, SIG, FORM)
        sel[k] = s
        rep = max(mem, key=lambda n: (FORM[(n, k)], -A.NM.index(n))) if mem else A.NM[0]
        selok[k] = OK[(rep, k)]
    uk = [k for k in keys if k[1] > 0]
    prev = lambda k: (k[0], k[1] - 1)
    print(f'\n######## {split}')
    # H1
    print('## H1 站在正确历史上的链数(本链上一轮答对)')
    for d in (1, 2, 3):
        ks = [k for k in uk if min(k[1], 3) == d]
        c = [sum(OK[(n, prev(k))] for n in A.NM) for k in ks]
        on = [OK[(n, k)] for k in ks for n in A.NM if OK[(n, prev(k))]]
        off = [OK[(n, k)] for k in ks for n in A.NM if not OK[(n, prev(k))]]
        hist = Counter(min(x, 8) for x in c)
        print(f'  第{d + 1}轮{"+" if d == 3 else " "}:平均 {np.mean(c):.2f} / 8 条;0 条 {100*hist[0]/len(ks):.0f}%、1–3 条 {100*sum(hist[i] for i in (1,2,3))/len(ks):.0f}%、'
              f'8 条 {100*hist[8]/len(ks):.0f}%;本轮答对:站在正确历史上 {100*np.mean(on):.1f}% / 错误历史上 {100*np.mean(off):.1f}%')
    # H2
    cons = Counter(); acc = defaultdict(list)
    for k in uk:
        s, mem, g = pick(k, SIG, FORM)
        if not mem: continue
        ok_hist = any(SIG[(n, prev(k))] == sel[prev(k)] for n in mem)
        tag = '自洽' if ok_hist else '不自洽'
        cons[tag] += 1; acc[(tag, selok[prev(k)])].append(selok[k])
    print(f'## H2 拼接轨迹:选中簇里有链的上一轮 = 上一轮选中答案:自洽 {cons["自洽"]} / 不自洽 {cons["不自洽"]}({100*cons["不自洽"]/sum(cons.values()):.1f}%)')
    for tag in ('自洽', '不自洽'):
        for po in (True, False):
            v = acc[(tag, po)]
            if v: print(f'    {tag} · 上一轮选{"对" if po else "错"}:{len(v)} 轮,本轮选对 {100*np.mean(v):.1f}%')
    # H3
    ks = [k for k in uk if not selok[prev(k)] and any(OK[(n, prev(k))] for n in A.NM)]
    on = [k for k in ks]
    good = [OK[(n, k)] for k in ks for n in A.NM if OK[(n, prev(k))]]
    bad = [OK[(n, k)] for k in ks for n in A.NM if not OK[(n, prev(k))]]
    rescue = sum(selok[k] for k in ks)
    print(f'## H3 上一轮选错但池里有链答对:{len(ks)} 轮(占追问 {100*len(ks)/len(uk):.1f}%);'
          f'本轮:正确历史上的链答对 {100*np.mean(good):.1f}%,错误历史上的链 {100*np.mean(bad):.1f}%;本轮仍选对 {rescue}({100*rescue/len(ks):.1f}%)')
    # H4
    print('## H4 条件共享:上一轮多数派票数 ≥ θ 时,把落单链(不在多数派)的历史换成多数派答案')
    print(f'  {"θ":>3}{"开火轮":>7}{"落单链次":>9}{"多数派答对":>11}{"落单链本就答对(换了伤)":>24}{"落单链错且多数派对(有望救)":>28}')
    for th in (5, 6, 7):
        fire = 0; lone = 0; maj_ok = 0; lone_ok = 0; save = 0
        for k in uk:
            p = prev(k); s, mem, g = pick(p, SIG, FORM)
            if len(mem) < th: continue
            fire += 1
            mok = selok[p]; maj_ok += mok
            for n in A.NM:
                if n in mem: continue
                lone += 1; lone_ok += OK[(n, p)]; save += (not OK[(n, p)]) and mok
        print(f'  {th:>3}{fire:>7}{lone:>9}{100*maj_ok/max(fire,1):>10.1f}%{lone_ok:>24}{save:>28}')
