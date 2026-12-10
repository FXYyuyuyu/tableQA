#!/usr/bin/env python3
"""e147-C:(1) 池相对平均/最强单链与 oracle 的位置(train vs dev);(2) 错误类型是否跨划分稳定;
(3) 推理时可观察的"难"代理(簇数/最大簇票数/问句特征)能否替代 gold 难度做触发。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
import ev as E
from eval.evaluation import Evaluator
from eval.process_sql import get_schema, Schema, get_sql
import sqlglot
from sqlglot import exp
DD = dataset_dir('sparc'); EVA = Evaluator(); SCH = {}
def schema(db):
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    return SCH[db]
def hardness(gold, db):
    try: return EVA.eval_hardness(get_sql(schema(db), gold))
    except Exception: return 'unk'
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
def surface(q):
    q = ' ' + q.lower() + ' '; t = []
    if re.search(r"\b(not|never|without|except|no)\b", q): t.append('否定')
    if re.search(r'\b(most|least|highest|lowest|largest|smallest|max|min|top|oldest|youngest)\b', q): t.append('最高级')
    if re.search(r'\bhow many\b|\bnumber of\b|\bcount\b', q): t.append('计数')
    if re.search(r'\b(them|those|these|they|their|its|it|one)\b', q): t.append('指代')
    if re.search(r'\b(each|every|per|group)\b', q): t.append('分组词')
    return t or ['无特征词']
def build(split):
    if split == 'train':
        RUNS = {'e055首轮池': 'e147_e055fp', '两步规划': 'e147_plan2', '编辑式': 'e147_edit', 'e057首轮池': 'e147_e057fp',
                'e005': 'e147_e005', 'e007': 'e147_e007', '链式改写v2': 'e147_chainrw_v2', '编辑词表': 'e147_compedit'}
        TR = {}
        for n, r in RUNS.items():
            d = {}
            for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
            TR[n] = d
        NM = list(RUNS); keys = sorted(set.intersection(*[set(v) for v in TR.values()]))
        META = {k: dict(db=TR[NM[0]][k]['db_id'], gold=TR[NM[0]][k]['gold'], q=TR[NM[0]][k]['question'], turn=k[1]) for k in keys}
        SQL = {(n, k): (TR[n][k]['pred_sql'] or '').strip() for n in NM for k in keys}
    else:
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
        P = {'e055首轮池': 'e139_e055fp', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e057首轮池': 'e138a_full_hist',
             'e005': 'e139_e005', 'e007': 'e139_e007', '链式改写v2': 'e142_chainrw_bankv2', '编辑词表': 'e137_bi_compedit'}
        NM = list(P); keys = list(range(len(R)))
        META = {t: dict(db=R[t]['db_id'], gold=R[t]['gold'], q=R[t]['question'], turn=R[t]['turn_id']) for t in keys}
        SQL = {(n, t): (CH[P[n]]['sql'].get(str(t), '') or '') for n in NM for t in keys}
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
    return NM, keys, META, SQL, EXE
OUT = {}
for split in ('train', 'dev'):
    NM, keys, META, SQL, EXE = build(split)
    sig = lambda n, k: EXE[(SQL[(n, k)], META[k]['db'])][0]
    col = lambda n, k: EXE[(SQL[(n, k)], META[k]['db'])][1]
    gs = {k: EXE[(META[k]['gold'], META[k]['db'])][0] for k in keys}
    ok = lambda n, k: sig(n, k) is not None and sig(n, k) == gs[k]
    def pick(k, pool):
        g = defaultdict(list)
        for n in pool:
            if sig(n, k) is not None: g[sig(n, k)].append(n)
        if not g: return pool[0], 0, 1
        s = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s]))); mem = g[s]
        top, ncl = len(mem), len(g)
        if len(mem) >= 2:
            lv = [n for n in mem if col(n, k) is not None]
            if len(lv) >= 2:
                c = Counter(col(n, k) for n in lv).most_common(1)[0][0]; lv = [n for n in lv if col(n, k) == c]
            else: lv = mem
            return max(lv, key=lambda n: (float(E.SIGN @ E.form(SQL[(n, k)])), -pool.index(n))), top, ncl
        return mem[0], top, ncl
    N = len(keys)
    PK = {k: pick(k, NM) for k in keys}
    vote = 100 * sum(ok(PK[k][0], k) for k in keys) / N
    singles = {n: 100 * sum(ok(n, k) for k in keys) / N for n in NM}
    orc = 100 * sum(any(ok(n, k) for n in NM) for k in keys) / N
    OUT[split] = dict(N=N, vote=vote, singles=singles, orc=orc,
                      err={n: {k: not ok(n, k) for k in keys} for n in NM},
                      okd={(n, k): ok(n, k) for n in NM for k in keys},
                      meta=META, keys=keys, PK=PK, NM=NM,
                      ncand={k: sum(sig(n, k) is not None for n in NM) for k in keys})
    print(f'=== {split}({N} 轮):平均单链 {sum(singles.values())/len(singles):.2f} | 最强单链 {max(singles.values()):.2f} '
          f'| 数票 {vote:.2f} | pass@8 {orc:.2f}')
    print(f'    数票 − 平均单链 {vote-sum(singles.values())/len(singles):+.2f};数票 − 最强单链 {vote-max(singles.values()):+.2f};'
          f'未收割 {orc-vote:.2f}')
print('\n=== (2) 错误类型是否跨划分稳定 —— 各候选按类别的错误率相关性')
CATS = ['easy', 'medium', 'hard', 'extra', '首轮', '轮1', '轮2', '轮3+', '否定', '最高级', '计数', '指代', '分组词']
prof = {}
for split in ('train', 'dev'):
    o = OUT[split]; META = o['meta']
    hd = {k: hardness(META[k]['gold'], META[k]['db']) for k in o['keys']}
    prof[split] = {}
    for n in o['NM']:
        row = []
        for c in CATS:
            if c in ('easy', 'medium', 'hard', 'extra'): idx = [k for k in o['keys'] if hd[k] == c]
            elif c in ('首轮', '轮1', '轮2', '轮3+'): idx = [k for k in o['keys'] if ('首轮', '轮1', '轮2', '轮3+')[min(META[k]['turn'], 3)] == c]
            else: idx = [k for k in o['keys'] if c in surface(META[k]['q'])]
            row.append(100 * sum(o['err'][n][k] for k in idx) / max(len(idx), 1))
        prof[split][n] = row
import numpy as np
print(f'{"候选":<12}' + ''.join(f'{c:>7}' for c in CATS))
for split in ('train', 'dev'):
    print(f'  [{split}]')
    for n, row in prof[split].items(): print(f'  {n:<12}' + ''.join(f'{x:>7.1f}' for x in row))
A = np.array([prof['train'][n] for n in prof['train']]); B = np.array([prof['dev'][n] for n in prof['train']])
print(f'\n  每条候选的"类别错误率剖面"在 train 与 dev 的相关性:' +
      '  '.join(f'{n} {np.corrcoef(a,b)[0,1]:.2f}' for n, a, b in zip(prof['train'], A, B)))
print(f'  类别层面(把 8 条候选平均后)两划分相关性 {np.corrcoef(A.mean(0), B.mean(0))[0,1]:.2f}')
print('\n=== (3) 推理时可观察的"难"代理:按簇数与最大簇票数看数票可靠性')
for split in ('train', 'dev'):
    o = OUT[split]; okd = o['okd']; ok = lambda n, k: okd[(n, k)]; N = o['N']
    print(f'  [{split}]')
    by = defaultdict(lambda: [0, 0, 0])
    for k in o['keys']:
        n_, top, ncl = o['PK'][k]
        g = f'最大簇{min(top,5)}票/簇数{min(ncl,4)}'
        by[g][0] += ok(n_, k); by[g][1] += 1; by[g][2] += any(ok(m, k) for m in o['NM'])
    for g, (c, t, orc_) in sorted(by.items(), key=lambda kv: -kv[1][1])[:8]:
        print(f'    {g:<18}{t:>5} 轮({100*t/N:4.1f}%)  数票对 {100*c/t:5.1f}%  池内有正解 {100*orc_/t:5.1f}%')
