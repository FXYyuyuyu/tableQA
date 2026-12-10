#!/usr/bin/env python3
"""e258 用户第 3 点:按轮次(Turn 1/2/3/4)逐列对比 EM/EX/TS,对 Rose-SQL 论文表 9(SParC dev,Qwen3-8B)。
TS / EX = 官方评测输出(compare_h1 生成的 dev_ts_* / dev_ex_*)中的执行失败列表;EM = 官方 Evaluator.eval_exact_match 逐轮重算(核对总数)。
用法:by_turn.py <显示名=compare_h1 前缀(含 _A/_B)> ...   例:8B部署=e247h1c_B"""
import json, os, re, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import anatomy as A
from eval.evaluation import Evaluator

OUT = 'src/experiments/e160_shape_values/out'
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
ROSE = {1: (77.3, 86.5, 82.9), 2: (63.3, 76.3, 69.2), 3: (54.8, 71.9, 64.1), 4: (55.7, 75.0, 68.2)}
EV = Evaluator()


def em(s, g, db):
    try: return bool(EV.eval_exact_match(A.parsed(s, db), A.parsed(g, db)))
    except Exception: return False


def load_pred(p):
    lines = [l.rstrip('\n') for l in open(p, encoding='utf-8')]; it = iter(lines); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    return out


def fails(p):
    return {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(p).read())}


def bucket(t): return min(t + 1, 5)


N = defaultdict(int)
for r in R: N[bucket(r['turn_id'])] += 1
hdr = ''.join(f'{"Turn " + str(t) + " (" + str(N[t]) + ")":>21}' for t in (1, 2, 3, 4))
print(f'{"":<24}{hdr}\n{"":<24}' + ''.join(f'{"EM":>7}{"EX":>7}{"TS":>7}' for _ in range(4)))
print(f'{"Rose-SQL 8B(论文表 9)":<24}' + ''.join(f'{ROSE[t][0]:7.1f}{ROSE[t][1]:7.1f}{ROSE[t][2]:7.1f}' for t in (1, 2, 3, 4)))
for arg in sys.argv[1:]:
    name, pre = arg.split('=')
    sq = load_pred(f'{OUT}/pred_{pre}.sql'); tsf = fails(f'{OUT}/dev_ts_{pre}.txt'); exf = fails(f'{OUT}/dev_ex_{pre}.txt')
    acc = defaultdict(lambda: [0, 0, 0, 0])
    for s, r in zip(sq, R):
        k = (int(r['dialog_id']), r['turn_id']); b = acc[bucket(r['turn_id'])]
        b[0] += em(s, r['gold'], r['db_id']); b[1] += k not in exf; b[2] += k not in tsf; b[3] += 1
    tot = [sum(acc[t][i] for t in acc) for i in range(4)]
    print(f'{name:<24}' + ''.join(f'{100*acc[t][0]/acc[t][3]:7.1f}{100*acc[t][1]/acc[t][3]:7.1f}{100*acc[t][2]/acc[t][3]:7.1f}' for t in (1, 2, 3, 4))
          + f'   | 总 EM {100*tot[0]/tot[3]:.2f} EX {100*tot[1]/tot[3]:.2f} TS {100*tot[2]/tot[3]:.2f}')
