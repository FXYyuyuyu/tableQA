#!/usr/bin/env python3
"""e113 描述性补充(dev,用 gold 只做描述):
① 每个簇代表相对 gold 错在哪些分量;失败轮胜出候选的错误分量分布。
② 两侧都错的分歧对:错误分量是否互补("一侧条件对、另一侧输出对")。
③ 输出目标分量的细分:`*` 与具名列 / 聚合与明细 / 多少输出列 / 输出实体不同 / 同表不同属性。
④ 可靠门敏感性:把门槛放到 70% 时的覆盖分类(读 coverage.json)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dc as DC
E = DC.E
from t2sql.genutil import ex_correct


def sig_job(a):
    sql, db = a
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, dict(sig=(rows, len(cols)) if rows else ((), cols), cols=cols)


def ts_job(a): return a, bool(ex_correct(*a))


def side(sql, db):
    e = DC.ex(sql, db)
    return None if e is None else dict(sql=sql, rows=e[0], ncols=e[1], prov=DC.provenance(sql, db))


def o_detail(A, B, db):
    pa, pb = A['prov'], B['prov']
    if pa is None or pb is None: return '无法解析'
    sa, sb = bool((E.state(A['sql'], db) or {}).get('star')), bool((E.state(B['sql'], db) or {}).get('star'))
    if sa != sb: return '* 与具名列'
    aa, ab = any(p[0] == 'AGG' for p in pa), any(p[0] == 'AGG' for p in pb)
    if aa != ab: return '聚合与明细'
    oa, ob = set(pa), set(pb)
    if oa < ob or ob < oa: return '多 / 少输出列'
    ta = {p[1] for p in pa if p[0] == 'COL'}; tb = {p[1] for p in pb if p[0] == 'COL'}
    if ta != tb: return '输出实体(表)不同'
    return '同表不同属性 / 聚合对象不同'


def job(args):
    key, db, gold, sqls = args
    try:
        G = side(gold, db)
        if G is None: return key, None
        out = {}
        for i, s in sqls.items():
            X = side(s, db)
            if X is None: out[i] = None; continue
            c = DC.decompose(X, G)
            out[i] = dict(comps=c, o=o_detail(X, G, db) if 'O' in c else None)
        return key, out
    except Exception as e:
        return key, {'!': repr(e)[:80]}


R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
R4D = [[E.r4_repair(c['sql'] or '', r['db_id']) for c in r['cands']] for r in R]
jobs = sorted({(s, r['db_id']) for r, rs in zip(R, R4D) for s, _ in rs})
tj = sorted({(s, r['gold'], r['db_id']) for r, rs in zip(R, R4D) for s, ch in rs if ch})
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(sig_job, jobs, chunksize=32)); TSX = dict(ex.map(ts_job, tj, chunksize=4))

import coverage_pick as CP  # pool_pick 与 coverage.py 相同
TURN = {}
tasks = []
for i, r in enumerate(R):
    sq = [s for s, _ in R4D[i]]; rf = [ch for _, ch in R4D[i]]
    ts = [TSX[(s, r['gold'], r['db_id'])] if ch else bool(c['ts']) for (s, ch), c in zip(R4D[i], r['cands'])]
    reps = CP.pool_pick(sq, rf, r['db_id'], EX)
    if not reps: continue
    TURN[i] = dict(reps=[x for x, _ in reps], sizes=[n for _, n in reps], ts=ts, sq=sq, t=f"{r['dialog_id']}-{r['turn_id']}")
    tasks.append((i, r['db_id'], r['gold'], {x: sq[x] for x, _ in reps}))
with ProcessPoolExecutor(max_workers=20) as ex:
    GD = dict(ex.map(job, tasks, chunksize=4))

json.dump(dict(turn={str(i): dict(reps=T['reps'], sizes=T['sizes'], ts=T['ts'], sq=T['sq'], t=T['t']) for i, T in TURN.items()},
               gd={str(i): ({str(k): v for k, v in (g or {}).items()} if g else None) for i, g in GD.items()}),
          open(os.path.join(HERE, 'decomp_gold_cache.json'), 'w'), ensure_ascii=False, default=str)
print('写出 decomp_gold_cache.json', flush=True)

N = len(R)
fail = [i for i in TURN if not TURN[i]['ts'][TURN[i]['reps'][0]]]
has_ok = [i for i in fail if any(TURN[i]['ts'][x] for x in TURN[i]['reps'])]
print(f'dev 轮 {N};池选择错 {len(fail)} 轮,其中池中有对 {len(has_ok)} 轮')


def errset(i, x):
    d = (GD.get(i) or {}).get(x)
    if d is None: return None
    return frozenset(c for c in d['comps'] if c != '!')


print('\n① 胜出候选相对 gold 的错误分量(失败轮)')
for title, pop in (('池中有对', has_ok), ('池中无对', [i for i in fail if i not in has_ok])):
    cc = Counter(); mg = Counter(); od = Counter()
    for i in pop:
        w = TURN[i]['reps'][0]; es = errset(i, w)
        if es is None: cc['解析 / 执行失败'] += 1; continue
        cc['+'.join(sorted(es)) or '原库一致(仅 test-suite 不同)'] += 1
        for c in es: mg[c] += 1
        if 'O' in es: od[GD[i][w]['o']] += 1
    print(f'  [{title},n={len(pop)}] 组合:' + ';'.join(f'{k} {v}' for k, v in cc.most_common(12)))
    print(f'     单分量(多标签):' + ';'.join(f'{k} {v}' for k, v in mg.most_common()))
    print(f'     输出目标细分:' + ';'.join(f'{k} {v}' for k, v in od.most_common()))

print('\n② 两侧都错的分歧对(W vs 其他簇代表):错误分量是否互补')
for title, rank_ok in (('W vs 第二大簇', lambda r: r == 1), ('W vs 全部其他簇', lambda r: r >= 1)):
    cc = Counter(); ex_ = []
    for i, T in TURN.items():
        w = T['reps'][0]
        if T['ts'][w]: continue
        for r_, x in enumerate(T['reps'][1:], 1):
            if not rank_ok(r_) or T['ts'][x]: continue
            a, b = errset(i, w), errset(i, x)
            if a is None or b is None: cc['无法分解'] += 1; continue
            if not a or not b: cc['一侧原库与 gold 一致'] += 1; continue
            if a & b and a == b: k = '错在相同分量'
            elif a & b: k = '部分重叠'
            else:
                k = '互补(错误分量不相交)'
                if len(ex_) < 8: ex_.append((T['t'], sorted(a), sorted(b)))
            cc[k] += 1
    n = sum(cc.values())
    print(f'  [{title},n={n}] ' + ';'.join(f'{k} {v}({100*v/max(n,1):.1f}%)' for k, v in cc.most_common()))
    if ex_: print('     互补例:' + ';'.join(f'{t} W 错 {a} / 另一侧错 {b}' for t, a, b in ex_))

print('\n③ 失败轮 W vs 正确簇的输出目标分量细分')
od = Counter(); sd = Counter()
cov = json.load(open(os.path.join(HERE, 'coverage.json'), encoding='utf-8'))
for p in cov['pairs']:
    if p['key'][0] != 'dev' or p['cw'] or not p['cj']: continue
    i = p['key'][1]; T = TURN.get(i)
    if T is None: continue
    first = next(r_ for r_, x in enumerate(T['reps'][1:], 1) if T['ts'][x])
    if p['key'][3] != first: continue
    w, x = T['reps'][0], T['reps'][first]
    if 'O' in p['comps']:
        A = side(T['sq'][w], R[i]['db_id']); B = side(T['sq'][x], R[i]['db_id'])
        od[o_detail(A, B, R[i]['db_id'])] += 1
    if 'S' in p['comps']: sd[p['comps']['S']] += 1
print('  输出目标:' + ';'.join(f'{k} {v}' for k, v in od.most_common()))
print('  行范围(W 相对正确簇):' + ';'.join(f'{k} {v}' for k, v in sd.most_common()))

print('\n④ 可靠门敏感性(train 决定性精度 ≥ 70% 且 n ≥ 20)')
rel70 = sorted(n for n, s in cov['rel_train'].items() if s.get('决定性', 0) >= 20 and s.get('决定性·对', 0) / s['决定性'] >= 0.70)
print('  可靠集合:', rel70)
for title, cond in (('dev · W vs 第二大簇', lambda p: p['key'][0] == 'dev' and p['rank'] == 1),
                    ('dev · 失败轮 W vs 正确簇(全部正确簇)', lambda p: p['key'][0] == 'dev' and not p['cw'] and p['cj']),
                    ('train · W vs 第二大簇', lambda p: p['key'][0] == 'train' and p['rank'] == 1)):
    cc = defaultdict(Counter)
    for p in cov['pairs']:
        if not cond(p): continue
        cl = DC.classify(p['comps'], [tuple(v) for v in p['votes']], set(rel70))
        o = '胜出对' if p['cw'] and not p['cj'] else ('次簇对' if p['cj'] and not p['cw'] else ('都对' if p['cw'] else '都错'))
        cc[cl][o] += 1
    print(f'  [{title}] ' + ';'.join(f"{k} {sum(v.values())}(胜 {v['胜出对']} / 次 {v['次簇对']} / 都错 {v['都错']})" for k, v in cc.items()))
