#!/usr/bin/env python3
"""e116 train 标定:行范围探针作为选择端证据的可靠性(只看 train,5 路池,R4 已施加,原库口径)。

规则(两条,分开标定):
  A 一致性:恰有一侧的行范围 ⊆ 上一轮已提交 SQL 的行范围 → 投该侧
  B 更窄优先:两侧都 ⊆ 上一轮,且一侧严格 ⊂ 另一侧 → 投更窄的一侧
统计:开火数、决定性(两侧对错不同)精度、**逆胜出**决定性精度(改选时真正需要的),并按追问类别拆开。
"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import probe as P
E, DC = P.E, P.DC
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e113_divergence_coverage')
import coverage_pick as CP
from mtsql.data.loader import load_dialogues

TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
D = load_dialogues('sparc', 'train')


def sig_job(a):
    sql, db = a
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, dict(sig=(rows, len(cols)) if rows else ((), cols), cols=cols, rows=rows)


def pair_job(a):
    """(key, db, prev, W, J) → (key, 胜出关系, 次簇关系, 锚表)"""
    key, db, prev, W, J = a
    try:
        sp, tab = P.scope(prev, db)
        if sp is None: return key, None, None, None
        sw, tw = P.scope(W, db, anchor=tab); sj, tj = P.scope(J, db, anchor=tab)
        rw = P.relation(sw, sp) if (sw is not None and tw == tab) else None
        rj = P.relation(sj, sp) if (sj is not None and tj == tab) else None
        inc = None
        if sw is not None and sj is not None and tw == tab and tj == tab:
            inc = P.relation(sw, sj)
        return key, rw, rj, inc
    except Exception:
        return key, None, None, None


cand = {}
for rn in TRUNS:
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); cand[(rn, int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
R4 = {k: E.r4_repair(s, D[k[1]]['database_id']) for k, s in cand.items()}
jobs = {(t['query'], d['database_id']) for d in D for t in d['interaction']}
jobs |= {(R4[k][0], D[k[1]]['database_id']) for k in cand}
with ProcessPoolExecutor(max_workers=16) as ex:
    EX = dict(ex.map(sig_job, sorted(jobs), chunksize=64))
print(f'执行 {len(EX)} 条 SQL', flush=True)


def corr(s, gold, db):
    a, b = EX.get((s, db)), EX.get((gold, db))
    return a is not None and b is not None and a['rows'] == b['rows'] and len(a['cols']) == len(b['cols'])


tasks, META = [], {}
for di, d in enumerate(D):
    if (TRUNS[0], di, 0) not in cand: continue
    db = d['database_id']; prev = None
    for j, t in enumerate(d['interaction']):
        ks = [(rn, di, j) for rn in TRUNS]
        if any(k not in cand for k in ks): break
        sq = [R4[k][0] for k in ks]; rf = [R4[k][1] for k in ks]
        reps = CP.pool_pick(sq, rf, db, EX)
        if not reps: prev = None; continue
        w = reps[0][0]; cw = corr(sq[w], t['query'], db)
        if prev:
            for rank, (x, size) in enumerate(reps[1:], 1):
                key = (di, j, rank)
                tasks.append((key, db, prev, sq[w], sq[x]))
                META[key] = dict(cw=cw, cj=corr(sq[x], t['query'], db), cls=E.cue_class(t['utterance']), rank=rank)
        prev = sq[w]
print(f'可比较的分歧对(有上一轮){len(tasks)}', flush=True)
with ProcessPoolExecutor(max_workers=16) as ex:
    REL = {k: (rw, rj, inc) for k, rw, rj, inc in ex.map(pair_job, tasks, chunksize=8)}

IN = ('⊂', '相同')
statA, statB = defaultdict(Counter), defaultdict(Counter)
cov = Counter()
for key, m in META.items():
    rw, rj, inc = REL[key]
    cov['锚表 / 探针不可比' if (rw is None or rj is None) else '可比'] += 1
    if rw is None or rj is None: continue
    cls = m['cls']; dec = m['cw'] != m['cj']
    a = (rw in IN) - (rj in IN)                       # +1 只有胜出满足;-1 只有次簇满足
    if a:
        v = -1 if a > 0 else +1                        # 投给满足的一侧
        for tgt in (statA['全部'], statA[cls]):
            tgt['开火'] += 1
            if dec:
                good = (v > 0) == m['cj']; tgt['决定性'] += 1; tgt['决定性·对'] += good
                if v > 0: tgt['逆胜出'] += 1; tgt['逆胜出·对'] += good
    elif rw in IN and rj in IN and inc in ('⊂', '⊃'):
        v = +1 if inc == '⊃' else -1                   # 投更窄的一侧
        for tgt in (statB['全部'], statB[cls]):
            tgt['开火'] += 1
            if dec:
                good = (v > 0) == m['cj']; tgt['决定性'] += 1; tgt['决定性·对'] += good
                if v > 0: tgt['逆胜出'] += 1; tgt['逆胜出·对'] += good

print('\n可比性:', dict(cov))
for nm, st in (('A 一致性(恰一侧 ⊆ 上一轮)', statA), ('B 更窄优先(两侧都 ⊆,取更窄)', statB)):
    print(f'\n=== {nm}')
    print(f"  {'追问类别':<10}{'开火':>6}{'决定性':>7}{'精度':>8}{'逆胜出':>7}{'精度':>8}")
    for k in ['全部'] + sorted(x for x in st if x != '全部'):
        c = st[k]
        p1 = 100 * c['决定性·对'] / c['决定性'] if c['决定性'] else float('nan')
        p2 = 100 * c['逆胜出·对'] / c['逆胜出'] if c['逆胜出'] else float('nan')
        print(f"  {k:<12}{c['开火']:>6}{c['决定性']:>7}{p1:>7.1f}%{c['逆胜出']:>7}{p2:>7.1f}%")
json.dump(dict(cov=dict(cov), A={k: dict(v) for k, v in statA.items()}, B={k: dict(v) for k, v in statB.items()}),
          open(os.path.join(HERE, 'calib_probe.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出 calib_probe.json')
