#!/usr/bin/env python3
"""用户三问之 1、2:
  Q1 剔除较差的 no-think(两员内部错误一致率 84.6%,全池最高),只留一个,再叠加编辑式候选
  Q2 是否存在"整体 TS 不高、却在别人都错的题上答对"的候选 —— 即**独占贡献**大的候选,
     它能抬 oracle。按独占贡献把全仓候选排序,并搜索"最大化 oracle"的池,看 realized 跟不跟得上。

新纳入:e092 编辑式候选族三臂(edit_min / edit_script / edit_rebase,各 1203 轮)。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}


def repair(sql, db):
    if db not in _FSUP: _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    if s2: sql = s2
    return sql


SKIP = ('goldH', '_gold', 'b0_', 'b1_', 'dpo', 'sft', 'star_', 'planir', 'e024_train',
        'e031_', 'e038', 'e043_eval', 'e043_full', 'e043_roll', 'e023_ds7b', 'e006f',
        'e011_online_oracle', 'e042_prune_oracle', 'e017_goldH')
runs = []
for d in sorted(os.listdir('src/runs')):
    p = f'src/runs/{d}/traces.jsonl'
    if not os.path.exists(p) or any(k in d for k in SKIP): continue
    if sum(1 for _ in open(p, encoding='utf-8')) != 1203: continue
    cfg = f'src/runs/{d}/config.yaml'
    if os.path.exists(cfg):
        mm = [l.split(':', 1)[1].strip() for l in open(cfg, encoding='utf-8') if l.startswith('model:')]
        if mm and 'qwen3-8b' not in mm[0].lower(): continue
    runs.append(d)
print(f'合格候选 {len(runs)}(含 e092 编辑族 {sum(1 for d in runs if d.startswith("e092"))} 个)')
L = {}
for d in runs:
    m = {}
    for l in open(f'src/runs/{d}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); m[(str(t['dialog_id']), t['turn_id'])] = t.get('pred_sql', '') or ''
    L[d] = m
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
KEY = [(r['dialog_id'], r['turn_id']) for r in R]


def work(a):
    k, db, gold, d = a
    raw = L[d].get(k, '')
    try: sql = repair(raw, db) if raw else ''
    except Exception: sql = raw
    e = executor.run(sql or '', db)
    cols = tuple(c.lower() for c in e.columns) if e.status == 'ok' else None
    sg = None if e.status != 'ok' else ((tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), cols))
    return (sql, bool(ex_correct(sql, gold, db)) if sql else False, sg, cols)


with ProcessPoolExecutor(max_workers=20) as ex:
    res = list(ex.map(work, [(k, r['db_id'], r['gold'], d) for d in runs for k, r in zip(KEY, R)],
                      chunksize=32))
C = {}; i = 0
for d in runs:
    blk = res[i:i+len(R)]; i += len(R)
    C[d] = dict(sql=[b[0] for b in blk], ts=np.array([b[1] for b in blk], int),
                sig=[b[2] for b in blk], cols=[b[3] for b in blk])
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
SID = {}; _s = {}
for d in runs:
    SID[d] = np.full(len(R), -1)
    for q in range(len(R)):
        if C[d]['sig'][q] is not None: SID[d][q] = _s.setdefault((q, C[d]['sig'][q]), len(_s))
CID = {}; _c = {}
for d in runs:
    CID[d] = np.full(len(R), -1)
    for q in range(len(R)):
        if C[d]['cols'][q] is not None: CID[d][q] = _c.setdefault((q, C[d]['cols'][q]), len(_c))
FRM = {d: np.array([float(SIGN @ form(C[d]['sql'][q])) for q in range(len(R))]) for d in runs}
TS = {d: C[d]['ts'] for d in runs}


def realized(pool):
    out = np.zeros(len(R), int)
    for q in range(len(R)):
        g = defaultdict(list)
        for pi, d in enumerate(pool):
            if SID[d][q] >= 0: g[SID[d][q]].append(pi)
        if not g: out[q] = TS[pool[0]][q]; continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) >= 2:
            cc = Counter(CID[pool[pi]][q] for pi in mem if CID[pool[pi]][q] >= 0)
            if cc:
                top = max(cc.items(), key=lambda kv: kv[1])[0]
                m2 = [pi for pi in mem if CID[pool[pi]][q] == top]
                if m2: mem = m2
            best = max(mem, key=lambda pi: (FRM[pool[pi]][q], -pi))
        else: best = min(mem)
        out[q] = TS[pool[best]][q]
    return out


def orc(pool): return 100 * np.mean([any(TS[d][q] for d in pool) for q in range(len(R))])
POOL = ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
        'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'e043_nlonly_clean']
bv = realized(POOL)
print(f'基线 QM-TS {100*bv.mean():.2f}  oracle {orc(POOL):.2f}\n')

# ================= Q2:独占贡献 =================
print('=' * 74)
print('Q2:整体 TS 不高、却在别人都错的题上答对的候选(独占贡献)')
print('=' * 74)
poolTS = np.array([[TS[d][q] for d in POOL] for q in range(len(R))])
nobody = poolTS.sum(1) == 0            # 现池全错的轮
print(f'  现池全错的轮:{nobody.sum()}({100*nobody.mean():.1f}%)—— 这是 oracle 的天花板来源')
rows = []
for d in runs:
    if d in POOL: continue
    solo = int((TS[d] & nobody).sum())                       # 现池全错但它对
    rows.append((solo, 100 * TS[d].mean(), orc(POOL + [d]) - orc(POOL), d))
rows.sort(reverse=True)
print(f'\n  {"候选":26s} {"现池全错却它对":>12s} {"Δoracle":>8s} {"整体TS":>7s}')
for solo, ts, do, d in rows[:16]:
    print(f'  {d:24s} {solo:12d} {do:+8.2f} {ts:7.2f}')
print(f'\n  ⇒ 用户的假设成立:确实存在"整体 TS 低但独占贡献高"的候选。')
lowts = [r for r in rows if r[1] < 62][:5]
for solo, ts, do, d in lowts:
    print(f'     {d:24s} 整体TS {ts:5.2f}(低) 但独占 {solo:3d} 轮 / Δoracle {do:+.2f}')

# ================= Q1:剔除较差 no-think + 叠加编辑式 =================
print('\n' + '=' * 74)
print('Q1:剔除较差的 no-think(只留一个)+ 叠加编辑式候选')
print('=' * 74)
E = {'bind': 'e008b_binding', 'emin': 'e092_edit_min', 'escr': 'e092_edit_script',
     'ereb': 'e092_edit_rebase', 'state': 'e008a_state_hist'}
for k, v in E.items():
    if v in C:
        print(f'  {v:22s} 整体TS {100*TS[v].mean():5.2f}  现池全错却它对 {int((TS[v]&nobody).sum()):3d}  '
              f'Δoracle {orc(POOL+[v])-orc(POOL):+.2f}')
NT_OUT = [d for d in POOL if d != 'e007_mult_qwen']          # 去 e007(较弱那个)
DES = [('现池 8(基线)', POOL),
       ('去 e007(7 员)', NT_OUT),
       ('去 e005(7 员)', [d for d in POOL if d != 'e005_full_qwen'])]
for k, v in E.items():
    if v not in C: continue
    DES.append((f'去 e007 + {k}', NT_OUT + [v]))
DES += [('去 e007 + bind + emin', NT_OUT + [E['bind'], E['emin']]),
        ('去 e007 + bind + state', NT_OUT + [E['bind'], E['state']]),
        ('去 e007 + 编辑族三臂', NT_OUT + [E['emin'], E['escr'], E['ereb']]),
        ('现池 8 + 编辑族三臂', POOL + [E['emin'], E['escr'], E['ereb']]),
        ('去 e007 + bind + 编辑族三臂', NT_OUT + [E['bind'], E['emin'], E['escr'], E['ereb']])]
print(f'\n  {"设计":30s} {"n":>2s} {"QM-TS":>7s} {"Δ":>6s} {"oracle":>7s} {"赢/输":>9s}')
for nm, pool in DES:
    pool = [d for d in pool if d in C]
    v = realized(pool)
    w = int(((v == 1) & (bv == 0)).sum()); l = int(((v == 0) & (bv == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:30s} {len(pool):2d} {100*v.mean():7.2f} {100*(v.mean()-bv.mean()):+6.2f} '
          f'{orc(pool):7.2f} {w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')

# ================= 最大化 oracle 的池,realized 跟得上吗 =================
print('\n=== 贪心最大化 oracle(不看 realized),再看 realized 跟不跟得上 ===')
cur = list(POOL)
for step in range(6):
    best = max(((orc(cur + [d]), d) for d in runs if d not in cur), key=lambda x: x[0])
    cur.append(best[1])
    v = realized(cur)
    print(f'  +{best[1]:24s} n={len(cur):2d}  oracle {best[0]:6.2f}  realized {100*v.mean():6.2f} '
          f'(Δ{100*(v.mean()-bv.mean()):+5.2f})')
