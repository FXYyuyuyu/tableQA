#!/usr/bin/env python3
"""e148-1:已有判官判准按"胜方票占比"分层。abstain 按保持计(部署语义)。
盈亏线:二选一里 不动 = 胜方正确率 p,判官 = 判准 a,故 break-even 是 a > p。"""
import json, math
from collections import defaultdict, Counter
B = lambda v: v if isinstance(v, bool) else str(v).lower() == 'true'
def wilson(k, n):
    if n == 0: return (0., 0.)
    z = 1.96; p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))
def report(tag, pairs_f, judge_f, npool):
    P = {json.loads(l)['key']: json.loads(l) for l in open(pairs_f, encoding='utf-8')}
    J = defaultdict(dict)
    for l in open(judge_f, encoding='utf-8'):
        d = json.loads(l); J[d['variant']][d['key']] = (d['decision'] == 'switch')   # abstain→保持
    dec = {k: v for k, v in P.items() if B(v['w_eq_gold']) != B(v['r_eq_gold'])}
    share = lambda k: int(P[k]['votes']) / float(P[k].get('n_exec', npool) or npool)
    print(f'\n===== {tag} =====')
    print(f'  配对 {len(P)},可判决(恰一方对) {len(dec)};票占比分布 '
          f'{dict(sorted(Counter(round(share(k),2) for k in dec).items()))}')
    BK = [('≤0.45', lambda s: s <= .45), ('0.46–0.65', lambda s: .45 < s <= .65), ('>0.65', lambda s: s > .65)]
    print(f'  {"变体":<6}{"票占比":<10}{"对数":>5}{"胜方正确率p":>12}{"判准a":>8}{"均衡":>7}{"改判率":>7}{"a−p":>8}   95%CI(a)')
    for var in sorted(J):
        keys = [k for k in dec if k in J[var]]
        if len(keys) < 20: continue
        for name, f in BK + [('全部', lambda s: True)]:
            ks = [k for k in keys if f(share(k))]
            if len(ks) < 5: continue
            kw = [k for k in ks if B(P[k]['w_eq_gold'])]; kr = [k for k in ks if not B(P[k]['w_eq_gold'])]
            sw = J[var]
            nc = sum(not sw[k] for k in kw) + sum(sw[k] for k in kr)
            a = nc / len(ks); p = len(kw) / len(ks)
            bal = .5 * (sum(not sw[k] for k in kw) / max(len(kw), 1) + sum(sw[k] for k in kr) / max(len(kr), 1))
            lo, hi = wilson(nc, len(ks))
            fl = '  ← 盈利(CI 过)' if lo > 100 * p else ('  (点估计盈利)' if a > p else '')
            print(f'  {var:<6}{name:<10}{len(ks):>5}{100*p:>11.1f}%{100*a:>7.1f}%{100*bal:>6.1f}%'
                  f'{100*sum(sw[k] for k in ks)/len(ks):>6.1f}%{100*(a-p):>+7.1f}  [{lo:.1f},{hi:.1f}]{fl}')
        print()
E = 'src/experiments/e111_judge_accuracy'
report('e111 train(镜像外 train 配对,5 路池)', f'{E}/pairs_train.jsonl', f'{E}/judge_v2_train.jsonl', 5)
report('e111 dev 锚池(6 路)', f'{E}/pairs_v2_anchor.jsonl', f'{E}/judge_v2_dev_anchor.jsonl', 6)
report('e111 dev 旧池(6 路)', f'{E}/pairs_v2_old.jsonl', f'{E}/judge_v2_dev_old.jsonl', 6)
