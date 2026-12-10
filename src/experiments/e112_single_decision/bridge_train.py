#!/usr/bin/env python3
"""e112 第二阶段 train 标定:先桥接、后验证(PREREG2.md)。
5 路 train 候选池,R4 已施加,原库执行签名选择;上一轮已提交 = 基线选择;正确 = 原库结果与 gold 一致。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ev as E
import bv as B
from mtsql.data.loader import load_dialogues

CAL = json.load(open(os.path.join(HERE, 'calib_train.json'), encoding='utf-8'))
CELLS = {tuple(c) for c in CAL['ON']['inherit_cells']}
assert CAL['R4_ON']
D = load_dialogues('sparc', 'train')
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']


def run_sql(args):
    sql, db = args
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return (sql, db), None
    rows = tuple(sorted(map(tuple, e.rows), key=repr))
    return (sql, db), (rows, len(e.columns), tuple(c.lower() for c in e.columns))


cand = {}
for rn in TRUNS:
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); di, j = int(t['dialog_id']), int(t['turn_id'])
        assert D[di]['interaction'][j]['utterance'].strip() == t['question'].strip()
        cand[(rn, di, j)] = t['pred_sql'] or ''
R4 = {k: E.r4_repair(s, D[k[1]]['database_id']) for k, s in cand.items()}
jobs = {(t['query'], d['database_id']) for d in D for t in d['interaction']}
jobs |= {(R4[k][0], D[k[1]]['database_id']) for k in cand}
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(run_sql, sorted(jobs), chunksize=64))


def corr(sql, gold, db):
    a, b = EX.get((sql, db)), EX.get((gold, db))
    return a is not None and b is not None and a[0] == b[0] and a[1] == b[1]


pairs = []; base_ok = n_turn = 0
for di, d in enumerate(D):
    if (TRUNS[0], di, 0) not in cand: continue
    db = d['database_id']; prev = None
    for j, t in enumerate(d['interaction']):
        ks = [(rn, di, j) for rn in TRUNS]
        if any(k not in cand for k in ks): break
        sq = [R4[k][0] for k in ks]
        SIG, COL, FRM = [], [], []
        for s in sq:
            e = EX.get((s, db))
            SIG.append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
            COL.append(None if e is None else e[2]); FRM.append(float(E.SIGN @ E.form(s)))
        w, jj, g, order = E.select(SIG, COL, FRM)
        n_turn += 1; cw = corr(sq[w], t['query'], db); base_ok += cw
        qs = ' || '.join(d['interaction'][k]['utterance'].lower() for k in range(j + 1))
        if jj is not None:
            pairs.append(dict(key=(di, j), W=sq[w], J=sq[jj], db=db, qs=qs, prev=prev, q=t['utterance'],
                              cw=bool(cw), cj=bool(corr(sq[jj], t['query'], db))))
        prev = sq[w]
print(f'train {n_turn} 轮,基线(R4 后){100*base_ok/n_turn:.2f};分歧对 {len(pairs)}', flush=True)
with ProcessPoolExecutor(max_workers=20) as ex:
    BR = dict(ex.map(B.bridge, [(p['key'], p['W'], p['J'], p['db'], p['qs'], p['prev']) for p in pairs], chunksize=2))

OUTC = lambda p: '胜出对' if p['cw'] and not p['cj'] else ('次簇对' if p['cj'] and not p['cw'] else ('都对' if p['cw'] else '都错'))
brc = defaultdict(Counter); stat = defaultdict(Counter); votes = []
for p in pairs:
    br = BR.get(p['key'])
    brc[br[0] if br else '无法单点桥接'][OUTC(p)] += 1
    if br is None: continue
    vt = B.vote(br, p['W'], p['J'], p['db'], p['q'], p['qs'], p['prev'], CELLS)
    if vt is None: continue
    name, s = vt; votes.append((p, name, s, br[0]))
    side = '投次簇' if s > 0 else '投胜出'
    stat[name][side] += 1
    if p['cw'] != p['cj']: stat[name][side + ('·对' if (s > 0) == p['cj'] else '·错')] += 1


def prec(c):
    n = c['投次簇·对'] + c['投次簇·错']; return (c['投次簇·对'] / n if n else 0.0), n


ENABLED = sorted(k for k, c in stat.items() if prec(c)[1] >= 10 and prec(c)[0] >= 0.65)
fix = sum(1 for p, n_, s, _ in votes if s > 0 and n_ in ENABLED and p['cj'] and not p['cw'])
brk = sum(1 for p, n_, s, _ in votes if s > 0 and n_ in ENABLED and p['cw'] and not p['cj'])
sw = sum(1 for p, n_, s, _ in votes if s > 0 and n_ in ENABLED)
E2E = (fix / (fix + brk) > 0.55 if fix + brk else False) and fix - brk > 0

print('\n桥接决策 × 结果(train 分歧对)')
print(f"  {'决策':<12}{'n':>6}{'胜出对':>7}{'次簇对':>7}{'都错':>6}{'都对':>6}")
for k in B.ORDER + ['无法单点桥接']:
    c = brc.get(k)
    if c: print(f"  {k:<14}{sum(c.values()):>6}{c['胜出对']:>7}{c['次簇对']:>7}{c['都错']:>6}{c['都对']:>6}")
print('\n规则投票(决定性 = 两侧对错不同)')
for k, c in sorted(stat.items()):
    pc, n = prec(c)
    print(f'  {k:<14} ' + '  '.join(f'{a} {b}' for a, b in sorted(c.items())) + f'  | 投次簇决定性精度 {100*pc:.1f}%(n={n})')
print(f'\n启用规则 {ENABLED}')
print(f'train 端到端:改选 {sw},修好 {fix} / 改坏 {brk},净 {fix-brk:+d} → {"PASS" if E2E else "FAIL"}')
print('\n投次簇的票(决定性)明细:')
for p, n_, s, cat in votes:
    if s > 0 and p['cw'] != p['cj']:
        print(f"  [{n_} · {'对' if p['cj'] else '错'}] Q: {p['q']}\n     前: {p['prev']}\n     胜: {p['W']}\n     次: {p['J']}")
json.dump(dict(enabled=ENABLED, e2e_pass=E2E, n_turn=n_turn, base=100 * base_ok / n_turn, n_pairs=len(pairs),
               bridge={k: dict(v) for k, v in brc.items()}, stat={k: dict(v) for k, v in stat.items()},
               switch=sw, fix=fix, brk=brk),
          open(os.path.join(HERE, 'bridge_train.json'), 'w'), ensure_ascii=False, indent=1)
print('写出 bridge_train.json')
