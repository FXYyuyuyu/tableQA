#!/usr/bin/env python3
"""e112 train 标定(只用 SParC train,不看 dev;门槛见 PREREG.md)。
(a) 否定线索 / 否定上下文(gold)  (b) 继承 / 替换单元(gold 历史)  (c) 链式恢复(候选自身历史)
(d) 对比式取值落地(同轮两路候选)  (e) R4 修复(候选)  (f) 端到端模拟(5 路池,原库执行签名选择)
train 无 test-suite 扰动库:正确 = 原库执行结果(行多重集 + 列数)与 gold 一致。"""
import json, os, re, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ev as E
from mtsql.data.loader import load_dialogues
import numpy as np
E110 = os.path.join(os.path.dirname(HERE), 'e110')
GP, GN, GN_CUE = 0.80, 30, 10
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
R4 = {}
for k, s in cand.items():
    R4[k] = E.r4_repair(s, D[k[1]]['database_id'])
jobs = set()
for di, d in enumerate(D):
    for j, t in enumerate(d['interaction']): jobs.add((t['query'], d['database_id']))
for k, s in cand.items():
    db = D[k[1]]['database_id']; jobs.add((s, db))
    if R4[k][1]: jobs.add((R4[k][0], db))
print(f'执行 {len(jobs)} 条 SQL …', flush=True)
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(run_sql, sorted(jobs), chunksize=64))


def corr(sql, gold, db):
    a, b = EX.get((sql, db)), EX.get((gold, db))
    return a is not None and b is not None and a[0] == b[0] and a[1] == b[1]


def pr(c): n = c[True] + c[False]; return (c[True] / n if n else 0.0), n


# ---------------------------------------------------------------- (a) 否定
negc = defaultdict(Counter); ctx = defaultdict(Counter)
M4 = lambda c: 'refine' if c in ('refine', 'also', 'only') else c
for d in D:
    db = d['database_id']; prevneg = None
    for j, t in enumerate(d['interaction']):
        g = E.neg_of(t['query'], db); hits = E.neg_cues(t['utterance'])
        for h in hits: negc[h][g] += 1
        if j > 0 and prevneg is not None: ctx[(bool(hits), prevneg, M4(E.cue_class(t['utterance'])))][g] += 1
        prevneg = g
NEG_ON = sorted(h for h, c in negc.items() if pr(c)[0] >= GP and pr(c)[1] >= GN_CUE)
NEG_INH = sorted(cls for (qn, pn, cls), c in ctx.items() if not qn and pn and pr(c)[0] >= GP and pr(c)[1] >= GN)
NEG_ABS = all((1 - pr(c)[0]) >= GP and pr(c)[1] >= GN for (qn, pn, cls), c in ctx.items() if not qn and not pn)

# ---------------------------------------------------------------- (b) 继承 / 替换(gold 历史)
cells = defaultdict(Counter)
for d in D:
    db = d['database_id']
    for j in range(1, len(d['interaction'])):
        q = d['interaction'][j]['utterance']; gt = E.atoms(d['interaction'][j]['query'], db)
        K, rep, _ = E.ref_set(q, E.atoms(d['interaction'][j - 1]['query'], db), [], [gt], db, chain=False)
        if not K and not rep: continue
        cells[(E.cue_class(q), bool(rep))][E.consistent(gt, K, rep)] += 1
CELLS = sorted(k for k, c in cells.items() if pr(c)[0] >= GP and pr(c)[1] >= GN)

# ---------------------------------------------------------------- (c) 链式恢复(候选自身历史)
ON0 = dict(chain=True, inherit_cells=set(CELLS))
chain = Counter()
for rn in TRUNS:
    for di, d in enumerate(D):
        if (rn, di, 0) not in cand: continue
        db = d['database_id']; Kp = []
        for j in range(len(d['interaction'])):
            if (rn, di, j) not in cand: break
            q = d['interaction'][j]['utterance']; cur = cand[(rn, di, j)]
            if j == 0: Kp = []; continue
            prev = cand[(rn, di, j - 1)]
            K, rep = E.turn_K(ON0, db, q, prev, Kp, [E.atoms(cur, db)])
            restore = {a['key'] for a in K} - {a['key'] for a in E.atoms(prev, db)}
            if restore:
                chain[E.consistent(E.atoms(d['interaction'][j]['query'], db), K, rep)] += 1
            Kp = K
CHAIN_ON = pr(chain)[0] >= GP and pr(chain)[1] >= GN

# ---------------------------------------------------------------- (d) 对比式取值落地
grd = Counter()
for di, d in enumerate(D):
    db = d['database_id']
    for j, t in enumerate(d['interaction']):
        ss = sorted({cand[(rn, di, j)] for rn in TRUNS if (rn, di, j) in cand})
        if len(ss) < 2: continue
        qs = ' || '.join(d['interaction'][k]['utterance'].lower() for k in range(j + 1))
        for a, b in itertools.combinations(ss, 2):
            ca, cb = corr(a, t['query'], db), corr(b, t['query'], db)
            if ca == cb: continue
            v = E.ground_vote(E.atoms(a, db), E.atoms(b, db), qs)
            if v: grd[(v == +1 and cb) or (v == -1 and ca)] += 1
GROUND_ON = pr(grd)[0] >= GP and pr(grd)[1] >= GN

# ---------------------------------------------------------------- (e) R4
r4 = Counter()
for k, (rs, ch) in R4.items():
    if not ch: continue
    di, j = k[1], k[2]; db = D[di]['database_id']; gold = D[di]['interaction'][j]['query']
    b, a = corr(cand[k], gold, db), corr(rs, gold, db)
    r4['触发'] += 1; r4['修复前对'] += b; r4['修复后对'] += a; r4['对→错'] += (b and not a); r4['错→对'] += (a and not b)
R4_ON = r4['修复后对'] - r4['修复前对'] > 0 and r4['对→错'] <= 0.05 * max(r4['触发'], 1)

# ---------------------------------------------------------------- (f) 端到端模拟
C2 = json.load(open(os.path.join(E110, 'train_calib2.json'), encoding='utf-8'))
p2 = lambda c: ((c.get('true', 0) / max(sum(c.values()), 1)), sum(c.values()))
A1_ON = sorted(k for k, c in C2['containment'].items() if p2(c)[0] >= GP and p2(c)[1] >= GN)
A2_ON = sorted(k for k, c in C2['cardinality'].items() if p2(c)[0] >= GP and p2(c)[1] >= GN)
ON = dict(neg_cues=set(NEG_ON), neg_inherit=set(NEG_INH), neg_absent=NEG_ABS, inherit_cells=set(CELLS),
          chain=CHAIN_ON, ground=GROUND_ON, A1=set(A1_ON), A2=set(A2_ON))


def exf(sql, db):
    k = (sql, db)
    if k not in EX: EX[k] = run_sql(k)[1]
    e = EX[k]
    return None if e is None else (frozenset(e[0]), len(e[0]))


sim = Counter(); per = defaultdict(Counter); base_ok = r4_ok = new_ok = n_turn = 0
for di, d in enumerate(D):
    if (TRUNS[0], di, 0) not in cand: continue
    db = d['database_id']; prev_sql = None; Kp = []
    for j, t in enumerate(d['interaction']):
        ks = [(rn, di, j) for rn in TRUNS]
        if any(k not in cand for k in ks): break
        q = t['utterance']; gold = t['query']
        raw = [cand[k] for k in ks]
        sq = [R4[k][0] if R4_ON else cand[k] for k in ks]
        def pick(sqls):
            SIG, COL, FRM = [], [], []
            for s in sqls:
                e = EX.get((s, db))
                SIG.append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
                COL.append(None if e is None else e[2]); FRM.append(float(E.SIGN @ E.form(s)))
            return E.select(SIG, COL, FRM)
        w0, _, _, _ = pick(raw); base_ok += corr(raw[w0], gold, db)
        w, jj, g, order = pick(sq); r4_ok += corr(sq[w], gold, db); n_turn += 1
        qs = ' || '.join(d['interaction'][k]['utterance'].lower() for k in range(j + 1))
        final = w
        if jj is not None:
            votes, tier, K, dec = E.turn_votes(ON, db, q, qs, sq[w], sq[jj], prev_sql, Kp, ex=lambda s: exf(s, db))
            sw = bool(votes) and all(v == +1 for _, v in votes)
            cw, cj = corr(sq[w], gold, db), corr(sq[jj], gold, db)
            for name, v in votes:
                per[name]['投给次簇' if v > 0 else '投给胜出'] += 1
                if cw != cj: per[name]['决定性且投对' if ((v > 0) == cj) else '决定性且投错'] += 1
            if sw:
                final = jj; sim['改选'] += 1; sim['修好'] += (cj and not cw); sim['改坏'] += (cw and not cj)
        else:
            K, _ = E.turn_K(ON, db, q, prev_sql, Kp, [E.atoms(sq[w], db)])
        new_ok += corr(sq[final], gold, db)
        prev_sql = sq[final]; Kp = K
fx, bk = sim['修好'], sim['改坏']
E2E_PASS = (fx / (fx + bk) > 0.55 if fx + bk else False) and fx - bk > 0

print('=' * 90)
print('(a) 否定线索(gold 含否定比例)'); [print(f'  {h:<18} n={pr(c)[1]:<5} {100*pr(c)[0]:5.1f}%') for h, c in sorted(negc.items())]
print(f'  启用线索 {NEG_ON};否定继承类别 {NEG_INH};期望无否定门 {NEG_ABS}')
print('(b) 继承 / 替换单元 (追问类别, 是否替换) → gold 与 K 一致的比例')
[print(f'  {str(k):<22} n={pr(c)[1]:<5} {100*pr(c)[0]:5.1f}%') for k, c in sorted(cells.items())]
print(f'  启用单元 {CELLS}')
print(f'(c) 链式恢复:n={pr(chain)[1]} 一致 {100*pr(chain)[0]:.1f}% → 启用 {CHAIN_ON}')
print(f'(d) 对比式取值落地:n={pr(grd)[1]} 可找到一侧判对 {100*pr(grd)[0]:.1f}% → 启用 {GROUND_ON}')
print(f'(e) R4:{dict(r4)} → 启用 {R4_ON}')
print(f'(f) 端到端模拟({n_turn} 轮):选择基线 {100*base_ok/n_turn:.2f} → R4 {100*r4_ok/n_turn:.2f} → 证据改选 {100*new_ok/n_turn:.2f}')
print(f'    改选 {sim["改选"]}:修好 {fx} / 改坏 {bk};精度 {100*fx/max(fx+bk,1):.1f}% → 端到端门 {"PASS" if E2E_PASS else "FAIL"}')
for name, c in per.items(): print(f'    {name:<12}' + '  '.join(f'{k} {v}' for k, v in c.items()))
json.dump(dict(ON=dict(neg_cues=NEG_ON, neg_inherit=NEG_INH, neg_absent=NEG_ABS, inherit_cells=[list(c) for c in CELLS],
                       chain=CHAIN_ON, ground=GROUND_ON, A1=A1_ON, A2=A2_ON),
               R4_ON=R4_ON, E2E_PASS=E2E_PASS,
               neg={k: dict(v) for k, v in negc.items()}, neg_ctx=[[list(k), dict(v)] for k, v in ctx.items()],
               cells=[[list(k), dict(v)] for k, v in cells.items()], chain=dict(chain), ground=dict(grd), r4=dict(r4),
               sim=dict(n=n_turn, base=100 * base_ok / n_turn, r4=100 * r4_ok / n_turn, new=100 * new_ok / n_turn,
                        **dict(sim), per={k: dict(v) for k, v in per.items()})),
          open(os.path.join(HERE, 'calib_train.json'), 'w'), ensure_ascii=False, indent=1, default=str)
print('写出 calib_train.json')
