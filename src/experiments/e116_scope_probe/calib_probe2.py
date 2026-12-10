#!/usr/bin/env python3
"""e116 train 标定(细化版):行范围探针 A 规则 + 限定条件(继承单元 / 上一轮票数)。
只看 train,5 路池,R4 已施加,原库口径。用于判断探针证据能否达到可改选的精度。"""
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
    key, db, prev, W, J = a
    try:
        sp, tab = P.scope(prev, db)
        if sp is None: return key, None, None, None
        sw, tw = P.scope(W, db, anchor=tab); sj, tj = P.scope(J, db, anchor=tab)
        rw = P.relation(sw, sp) if (sw is not None and tw == tab) else None
        rj = P.relation(sj, sp) if (sj is not None and tj == tab) else None
        inc = P.relation(sw, sj) if (sw is not None and sj is not None and tw == tab and tj == tab) else None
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
    db = d['database_id']; prev = None; prev_votes = 0
    for j, t in enumerate(d['interaction']):
        ks = [(rn, di, j) for rn in TRUNS]
        if any(k not in cand for k in ks): break
        sq = [R4[k][0] for k in ks]; rf = [R4[k][1] for k in ks]
        reps = CP.pool_pick(sq, rf, db, EX)
        if not reps: prev = None; continue
        w = reps[0][0]; cw = corr(sq[w], t['query'], db)
        if prev:
            sides = [E.atoms(sq[x], db) for x, _ in reps[:2]]
            try:
                rep_, _amb = E.replacement(t['utterance'], E.atoms(prev, db), sides, db)
            except Exception:
                rep_ = set()
            for rank, (x, size) in enumerate(reps[1:], 1):
                key = (di, j, rank)
                tasks.append((key, db, prev, sq[w], sq[x]))
                META[key] = dict(cw=cw, cj=corr(sq[x], t['query'], db), cls=E.cue_class(t['utterance']),
                                 rank=rank, pvotes=prev_votes, rep=bool(rep_))
        prev = sq[w]; prev_votes = reps[0][1]
print(f'可比较的分歧对(有上一轮){len(tasks)}', flush=True)
with ProcessPoolExecutor(max_workers=16) as ex:
    REL = {k: (rw, rj, inc) for k, rw, rj, inc in ex.map(pair_job, tasks, chunksize=8)}

IN = ('⊂', '相同')
CELLS = {'refine', 'anaphor', 'only'}
ref = defaultdict(Counter); cov = Counter()
for key, m in META.items():
    rw, rj, inc = REL[key]
    cov['可比' if (rw is not None and rj is not None) else '锚表 / 探针不可比'] += 1
    if rw is None or rj is None: continue
    a = (rw in IN) - (rj in IN)
    if not a: continue
    v = -1 if a > 0 else +1
    dec = m['cw'] != m['cj']; good = (v > 0) == m['cj']
    cell = m['cls'] in CELLS and not m['rep']
    for nm, ok in (('无限定', True), ('继承单元(refine/anaphor/only,无替换)', cell),
                   ('上一轮票数 ≥4', m['pvotes'] >= 4), ('两者都满足', cell and m['pvotes'] >= 4),
                   ('仅 anaphor 且无替换', m['cls'] == 'anaphor' and not m['rep'])):
        if not ok: continue
        c = ref[nm]; c['开火'] += 1
        if dec:
            c['决定性'] += 1; c['决定性·对'] += good
            if v > 0: c['逆胜出'] += 1; c['逆胜出·对'] += good

print('\n可比性:', dict(cov))
print('\n=== A 规则(恰一侧 ⊆ 上一轮行范围)在各限定条件下的可靠性')
print(f"  {'限定':<36}{'开火':>6}{'决定性':>7}{'精度':>8}{'逆胜出':>7}{'精度':>8}")
for nm, c in ref.items():
    p1 = 100 * c['决定性·对'] / c['决定性'] if c['决定性'] else float('nan')
    p2 = 100 * c['逆胜出·对'] / c['逆胜出'] if c['逆胜出'] else float('nan')
    print(f"  {nm:<38}{c['开火']:>6}{c['决定性']:>7}{p1:>7.1f}%{c['逆胜出']:>7}{p2:>7.1f}%")
json.dump({k: dict(v) for k, v in ref.items()}, open(os.path.join(HERE, 'calib_probe2.json'), 'w'),
          ensure_ascii=False, indent=1)
print('\n写出 calib_probe2.json')
