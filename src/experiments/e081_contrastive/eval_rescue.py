#!/usr/bin/env python3
"""评测提案 2/3 的定向生成:e095_counter(并列时的反事实第三解)与
e095_selfcheck(低置信度自修正)。

三种用法:
  ① 入池:把救援 SQL 作为**第 9 个候选**加入(仅触发轮),重跑部署规则
  ② 直取:触发轮直接采用救援 SQL(完全信任)
  ③ 门控直取:仅当救援 SQL 执行成功且与原代表不同签名时才采用
另报:救援本身的正确率、改动率、改动精度(修好/改坏)。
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

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
TR = json.load(open('src/experiments/e081_contrastive/_triggers.json'))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(rows=tuple(sorted(e.rows)), ncol=len(e.columns),
                 cols=tuple(c.lower() for c in e.columns))
    return _E[k]
def sg(sql, db):
    e = ex(sql, db)
    return None if e is None else ((e['rows'], e['ncol']) if e['rows'] else ((), e['cols']))
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def choose(cands, r):
    """cands = [(sql, ts)];沿用部署规则。"""
    g = defaultdict(list)
    for i, (sql, _) in enumerate(cands):
        s = sg(sql, r['db_id'])
        if s is not None: g[s].append(i)
    if not g: return cands[0][1]
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) >= 2:
        cc = Counter(ex(cands[i][0], r['db_id'])['cols'] for i in mem)
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if ex(cands[i][0], r['db_id'])['cols'] == t] or mem
        best = max(mem, key=lambda i: (float(SIGN @ form(cands[i][0])), -i))
    else: best = min(mem)
    return cands[best][1]

POOL = [(lambda r: [(c['sql'], c['ts']) for c in r['cands']])(r) for r in R]
base = np.array([choose(POOL[q], R[q]) for q in range(len(R))], int)
print(f'基线 QM-TS {100*base.mean():.2f}\n')
for mode, trg in (('counter', 'B 前两簇完全并列(任意规模)'),
                  ('selfcheck', '★ 低置信度并集(C∪D∪E)')):
    p = f'src/runs/e095_{mode}/traces.jsonl'
    if not os.path.exists(p): print(f'{mode}: 尚无产物'); continue
    got = {}
    for l in open(p, encoding='utf-8'):
        if l.strip():
            t = json.loads(l)
            if t.get('pred_sql'): got[(str(t['dialog_id']), t['turn_id'])] = t
    idx = [q for q in TR[trg] if (str(R[q]['dialog_id']), R[q]['turn_id']) in got]
    print('=' * 70)
    print(f'{mode}:触发 {len(TR[trg])} 轮,已生成 {len(idx)} 轮 '
          f'({100*len(idx)/max(len(TR[trg]),1):.0f}%)')
    args = [(q, R[q]['db_id'], R[q]['gold'],
             got[(str(R[q]['dialog_id']), R[q]['turn_id'])]['pred_sql']) for q in idx]
    def w(a):
        q, db, gold, raw = a
        try: s = repair(raw, db) if raw else ''
        except Exception: s = raw
        return (q, s, bool(ex_correct(s, gold, db)) if s else False)
    with ProcessPoolExecutor(max_workers=20) as e_:
        out = list(e_.map(w, args, chunksize=8))
    RES = {q: (s, t) for q, s, t in out}
    bt = base[idx]
    rt = np.array([RES[q][1] for q in idx], int)
    changed = np.array([sg(RES[q][0], R[q]['db_id']) !=
                        sg(POOL[q][0][0], R[q]['db_id']) or True for q in idx])
    # 改动 = 救援 SQL 与原被选中的代表签名不同
    origpick = {}
    for q in idx:
        g = defaultdict(list)
        for i, (sql, _) in enumerate(POOL[q]):
            s = sg(sql, R[q]['db_id'])
            if s is not None: g[s].append(i)
        origpick[q] = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else [0]
    diff = np.array([sg(RES[q][0], R[q]['db_id']) !=
                     sg(POOL[q][origpick[q][0]][0], R[q]['db_id']) for q in idx])
    print(f'  救援 SQL 自身正确率 {100*rt.mean():.2f}  vs 该子集基线 {100*bt.mean():.2f} '
          f'({100*(rt.mean()-bt.mean()):+.2f})')
    print(f'  与原胜出簇签名不同(=真的改了){int(diff.sum())} 轮({100*diff.mean():.1f}%);'
          f'其中修好 {int(((rt == 1) & (bt == 0) & diff).sum())} / '
          f'改坏 {int(((rt == 0) & (bt == 1) & diff).sum())}')
    S = set(idx)
    for nm, fn in (('① 入池作第 9 候选', lambda q: choose(POOL[q] + [(RES[q][0], RES[q][1])], R[q])),
                   ('② 直取救援 SQL', lambda q: RES[q][1]),
                   ('③ 门控直取(执行成功且改了)',
                    lambda q: RES[q][1] if (sg(RES[q][0], R[q]['db_id']) is not None
                                            and sg(RES[q][0], R[q]['db_id']) !=
                                            sg(POOL[q][origpick[q][0]][0], R[q]['db_id']))
                    else base[q])):
        v = np.array([fn(q) if q in S else base[q] for q in range(len(R))], int)
        ww = int(((v == 1) & (base == 0)).sum()); ll = int(((v == 0) & (base == 1)).sum())
        chi = (ww - ll) ** 2 / max(ww + ll, 1)
        print(f'  {nm:26s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
              f'赢{ww:3d}/输{ll:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
