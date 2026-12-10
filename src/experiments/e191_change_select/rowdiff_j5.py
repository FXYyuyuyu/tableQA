#!/usr/bin/env python3
"""e191-3 差异行裁决 J5(零 GPU):票差 ≤g 的争议对(胜出组 vs 挑战组)中,结果"列数相同、只差行"的比例,
其中"一侧行集包含另一侧"(e111 判准 80% 的形态)的比例;按 胜出错·挑战对(W)/ 胜出对·挑战错(L)分开,给出盈亏判准 = L/(W+L)。"""
import ast, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
from upper import load


def ncol(sig):
    if not sig: return 0
    try: return len(ast.literal_eval(sig[0]))
    except Exception: return -1


for split in sys.argv[1:] or ['train']:
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    rep = lambda mem, k: max(mem, key=lambda n: (FORM[(n, k)], -pool.index(n)))
    for gmax in (1, 2, 8):
        c = Counter()
        for k in keys:
            g = defaultdict(list)
            for n in pool:
                if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
            if len(g) < 2: continue
            o = sorted(g, key=lambda s: (-len(g[s]), min(pool.index(n) for n in g[s])))
            w = o[0]; wok = OK[(rep(g[w], k), k)]
            for s in o[1:]:
                if len(g[w]) - len(g[s]) > gmax: continue
                sok = OK[(rep(g[s], k), k)]
                if wok == sok: continue
                t = 'W' if sok else 'L'
                A, B = set(w), set(s)
                same = ncol(w) == ncol(s) and ncol(w) > 0
                form = '只差行·一侧包含' if same and (A <= B or B <= A) else ('只差行·两侧各有' if same else '列/类型不同')
                c[(t, form)] += 1; c[(t, '合计')] += 1
        print(f'## {split} 票差≤{gmax}:决定性对 W(胜出错·挑战对){c[("W","合计")]} / L(胜出对·挑战错){c[("L","合计")]}')
        for f in ('只差行·一侧包含', '只差行·两侧各有', '列/类型不同'):
            W, L = c[('W', f)], c[('L', f)]
            print(f'   {f:<12} W {W:>3} / L {L:>3}  盈亏判准(TPR=1−FPR 时) {100*L/max(W+L,1):.0f}%;'
                  f'按 e111 形态判准 TPR 75%/FPR 14% 净 {0.75*W-0.14*L:+.1f} 轮')
