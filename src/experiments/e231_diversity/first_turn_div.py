#!/usr/bin/env python3
"""e231 首轮(无历史)候选多样性:单链正确率、两两同错率 P(B错|A错) 对独立基线 P(B错)、独有正解数、oracle;
按 gold 关系 / SQL 类型(嵌套 / 分组 / 排序 / 连接数)看各链"擅长"是否不同。dev,部署池 e224sboth 的 8 条链。"""
import json, itertools, sys, os
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
P = {'e055fp+经验': 'e215d_e055fp_lessonfirst', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e170+修正': 'e224d_e170_fix',
     'e005': 'e139_e005', 'A7': 'e179d_opfirst_a7', '链式改写': 'e142_chainrw_bankv2', '编辑词表+修正': 'e224d_compedit_fix'}
for nm, sel in (('首轮', lambda r: r['turn_id'] == 0), ('追问', lambda r: r['turn_id'] > 0)):
    ts = [str(t) for t, r in enumerate(R) if sel(r)]; n = len(ts)
    ok = {c: [bool(CH[r]['ts'].get(t, False)) for t in ts] for c, r in P.items()}
    print(f'## {nm} {n} 轮;oracle(至少一条对){100*sum(any(ok[c][i] for c in P) for i in range(n))/n:.1f}%;全错 {sum(not any(ok[c][i] for c in P) for i in range(n))};全对 {sum(all(ok[c][i] for c in P) for i in range(n))}')
    print('   单链:' + ' / '.join(f'{c} {100*sum(v)/n:.1f}' for c, v in ok.items()))
    ce = []; base = []
    for a, b in itertools.permutations(P, 2):
        wa = [i for i in range(n) if not ok[a][i]]
        ce.append(sum(not ok[b][i] for i in wa) / len(wa)); base.append(1 - sum(ok[b]) / n)
    print(f'   两两同错率 P(B错|A错) 平均 {100*sum(ce)/len(ce):.1f}%  vs 独立基线 P(B错) {100*sum(base)/len(base):.1f}%(越接近基线越独立)')
    uniq = {c: sum(ok[c][i] and sum(ok[d][i] for d in P) == 1 for i in range(n)) for c in P}
    print('   独有正解:' + ' / '.join(f'{c} {v}' for c, v in uniq.items()))
    # 擅长:按 gold SQL 类型分组的各链正确率
    def kind(sql):
        c = comps(sql)
        if not c: return '?'
        if c['SETOP'] or c['NEST']: return '嵌套/集合'
        if c['GROUP']: return '分组'
        if c['ORDER']: return '排序'
        return f'连接{min(len(c["FROM"]), 3)}表'
    K = defaultdict(list)
    for i, t in enumerate(ts): K[kind(R[int(t)]['gold'])].append(i)
    print('   按 gold 类型的单链正确率(每类最高者标 *):')
    for k, idx in sorted(K.items(), key=lambda x: -len(x[1])):
        accs = {c: 100 * sum(ok[c][i] for i in idx) / len(idx) for c in P}; best = max(accs.values())
        print(f'     {k:<8}({len(idx):>3}) ' + ' '.join(f'{c[:4]}{v:5.1f}{"*" if v == best else " "}' for c, v in accs.items()))
