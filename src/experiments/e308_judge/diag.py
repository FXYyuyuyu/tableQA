#!/usr/bin/env python3
"""e308 诊断:未解析回答的原因;按两条结果的差别形态(投影列数不同 / 行集合包含 / 一边为空 / 其他)拆分判别准确率(区分对,两种顺序)。"""
import json, os, re, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path.insert(0, os.path.join(REPO, 'src/experiments/e308_judge'))
import judge as J


def shape(it):
    a, ca = J.run_sql(it['W'], it['db']); b, cb = J.run_sql(it['R'], it['db'])
    if a is None or b is None: return '执行报错'
    if not a or not b: return '一边为空'
    if len(ca) != len(cb): return '列数不同(投影)'
    A, B = set(map(tuple, a)), set(map(tuple, b))
    if A < B or B < A: return '行集合包含(范围)'
    if A == B: return '同集合不同重数 / 顺序'
    return '其他'


def main(split):
    S, T, its = J.items(split)
    calls = list(map(json.loads, open(os.path.join(J.E, f'calls_{split}.jsonl'))))
    un = [x for x in calls if x['ans'] is None]
    why = Counter('无 </think>(推理被截断)' if '</think>' not in (x['content'] or '') else ('ERROR' if (x['content'] or '').startswith('ERROR') else '有结论但格式不符') for x in un)
    print(f'未解析 {len(un)}:', dict(why))
    for x in un[:2]:
        if '</think>' in (x['content'] or ''): print('   例:', re.sub(r'(?s)^.*</think>', '', x['content'])[-200:].replace('\n', ' | '))
    C = {(x['key'], x['order']): x['ans'] for x in calls}
    c = Counter()
    for it in its:
        if it['rok'] == it['wok']: continue
        sh = shape(it); right = 'R' if it['rok'] else 'W'
        for o, pickR in (('WR', 'B'), ('RW', 'A')):
            a = C.get((it['key'], o))
            if a is None: c[(sh, 'none')] += 1; continue
            c[(sh, 'n')] += 1; c[(sh, 'ok')] += ((a == pickR) == (right == 'R'))
            c[(sh, right + 'n')] += 1; c[(sh, right + 'ok')] += ((a == pickR) == (right == 'R'))
    print('区分对按结果差别形态(两种顺序合计):')
    for sh in sorted({k[0] for k in c}):
        n = c[(sh, 'n')]
        if not n: continue
        print(f'   {sh:<14} 判断 {n:>3} 次,准确 {100*c[(sh, "ok")]/n:5.1f}% | R 对时 {c[(sh, "Rok")]}/{c[(sh, "Rn")]} | W 对时 {c[(sh, "Wok")]}/{c[(sh, "Wn")]} | 未解析 {c[(sh, "none")]}')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'train')
