#!/usr/bin/env python3
"""e112-诊断二:分歧对(胜出簇代表 vs 第二大簇代表)能否被"一个条件决策"桥接(dev 8B,离线,描述性)。
对胜出 W 施加 one_edit 的单点编辑,看原库执行结果是否变成次簇 J 的结果;反方向同理。
"补前轮条件"用上一轮**已提交**SQL(不是 gold),与部署时可得信息一致。
对照:同一批分歧对上 e109 的语法差异标签,以及 e110 的语义决策标签。"""
import json, os, sys, io, contextlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import one_edit as M
E110 = os.path.join(os.path.dirname(HERE), 'e110')
PAIRS = json.load(open(os.path.join(E110, 'decision_pairs.json'), encoding='utf-8'))['pairs']
R = M.R
SRC = 'src/experiments/e109_logic_divergence/logic_divergence.py'
src = open(SRC, encoding='utf-8').read(); cut = src.index('# ================================================================== 视角一')
g = {'__name__': 'e109_core', '__file__': SRC}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:cut], 'e109_core', 'exec'), g)
P, POS = g['P'], g['POS']


def work(x):
    t = x['t']; r = R[t]; db = r['db_id']
    w, j = r['cands'][x['w']]['sql'], r['cands'][x['r2']]['sql']
    tp = POS.get((r['dialog_id'], r['turn_id'] - 1))
    prev = R[tp]['cands'][P[tp]]['sql'] if tp is not None else None
    qs = ' || '.join(M.DQ[r['dialog_id']][k].lower() for k in sorted(M.DQ[r['dialog_id']]) if k <= r['turn_id'])
    sw, sj = M.sig(w, db), M.sig(j, db)
    out = {'W→J': [], 'J→W': []}
    for name, a, target in (('W→J', w, sj), ('J→W', j, sw)):
        seen = set()
        for cat, info, e in M.edits(a, db, qs, prev):
            if e in seen or e == a: continue
            seen.add(e)
            if M.sig(e, db) == target: out[name].append((cat, info))
    return t, out


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=20) as ex:
        res = dict(ex.map(work, PAIRS, chunksize=2))
    ORDER = ['反连接', '表角色', '同表换列', '取值', '类型', '删条件', '补前轮条件']
    rows = []
    for x in PAIRS:
        o = res[x['t']]; cats = {c for v in o.values() for c, _ in v}
        cat = next((c for c in ORDER if c in cats), None)
        rows.append(dict(x, bridge=cat, bridge_detail=o))
    n = len(rows); br = [x for x in rows if x['bridge']]
    print(f'分歧对 {n};一个条件决策即可桥接(任一方向,原库结果)的 {len(br)}({100*len(br)/n:.1f}%)')
    print(f"\n{'桥接决策':<10}{'n':>5}{'胜出对':>7}{'次簇对':>7}{'都错':>6}{'都对':>6}")
    for c in ORDER + [None]:
        xs = [x for x in rows if x['bridge'] == c]
        if not xs: continue
        cc = Counter(x['out'] for x in xs)
        print(f"{str(c):<12}{len(xs):>5}{cc['胜出对']:>7}{cc['次簇对']:>7}{cc['都错']:>6}{cc['都对']:>6}")
    print('\n语法标签"条件落在不同列上"的分歧对,被哪个单一决策桥接:')
    xs = [x for x in rows if '条件落在不同列上' in x['labels'].get('条件范围', [])]
    print(f'  n={len(xs)}', dict(Counter(str(x['bridge']) for x in xs)))
    print('\n语义决策含"筛选范围"的分歧对:')
    xs = [x for x in rows if '筛选范围' in x['dec']]
    print(f'  n={len(xs)}', dict(Counter(str(x['bridge']) for x in xs)))
    print('  其中只涉及单一决策(dec 仅筛选范围):', dict(Counter(str(x['bridge']) for x in xs if x['dec'] == ['筛选范围'])))
    print('\n每对语法标签数 vs 桥接:')
    for k in sorted({len(x['old']) for x in rows}):
        xs = [x for x in rows if len(x['old']) == k]
        print(f"  语法维度 {k} 个: n={len(xs):<4} 被一个条件决策桥接 {sum(1 for x in xs if x['bridge'])}")
    json.dump([dict(t=x['t'], dialog=x['dialog'], turn=x['turn'], out=x['out'], dec=x['dec'], old=x['old'],
                    bridge=x['bridge'], detail=x['bridge_detail']) for x in rows],
              open(os.path.join(HERE, 'pair_bridge.json'), 'w'), ensure_ascii=False, indent=1)
