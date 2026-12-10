#!/usr/bin/env python3
"""Q3:成本级联(先少数种子,不一致才补齐)+ 触发救援,合起来的官方六指标与成本。
   Q4:救援的触发场景应该对准"池中无正确答案"——这可用无 gold 信号预测吗?
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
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
OUT = 'src/experiments/e081_contrastive'
TR = json.load(open(f'{OUT}/_triggers.json'))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); NT = {4, 5}
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            (((tuple(sorted(e.rows)), len(e.columns)) if e.rows
              else ((), tuple(c.lower() for c in e.columns))), tuple(c.lower() for c in e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def choose(sqls, r):
    g = defaultdict(list)
    for i, s in enumerate(sqls):
        e = exq(s, r['db_id'])
        if e is not None: g[e[0]].append(i)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(sqls[i], r['db_id'])[1] for i in mem)
    t = max(cc.items(), key=lambda kv: kv[1])[0]
    mem = [i for i in mem if exq(sqls[i], r['db_id'])[1] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(sqls[i])), -i))
# 救援产物
resc = {}
for l in open('src/runs/e095_selfcheck/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l)
        if t.get('pred_sql'): resc[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
keys = [(r['dialog_id'], r['turn_id']) for r in R]
def wr(a):
    k, db, gold, raw = a
    try: s = repair(raw, db) if raw else ''
    except Exception: s = raw
    return (k, s)
with ProcessPoolExecutor(max_workers=20) as ex:
    rr = dict(ex.map(wr, [(k, R[q]['db_id'], R[q]['gold'], resc[k])
                          for q, k in enumerate(keys) if k in resc], chunksize=8))
LOW = set(TR['★ 低置信度并集(C∪D∪E)'])
SEED = [0, 4, 7]                                   # e055 + e005(no-think) + NL

def stack(seed_gate, rescue):
    """返回 (每轮选中的 SQL, 每轮候选调用数)。"""
    sqls, cost = [], []
    for q, r in enumerate(R):
        cand = [c['sql'] for c in r['cands']]
        if seed_gate:
            ss = [exq(cand[i], r['db_id']) for i in SEED]
            agree = all(x is not None and x[0] == ss[0][0] for x in ss)
            if agree:
                sqls.append(cand[SEED[choose([cand[i] for i in SEED], r)]]); cost.append(len(SEED))
                continue
        pick = choose(cand, r); c8 = 8
        if rescue and q in LOW and keys[q] in rr:
            rs = rr[keys[q]]
            e_new, e_old = exq(rs, r['db_id']), exq(cand[pick], r['db_id'])
            existing = {exq(s, r['db_id'])[0] for s in cand if exq(s, r['db_id'])}
            # 门:救援落到池中已有的另一个簇 ⇒ 作第 9 票入池
            if e_new is not None and e_old is not None and e_new[0] != e_old[0] \
               and e_new[0] in existing:
                cand2 = cand + [rs]
                pick = choose(cand2, r); c8 = 9
                sqls.append(cand2[pick]); cost.append(c8); continue
            c8 = 9
        sqls.append(cand[pick]); cost.append(c8)
    return sqls, np.array(cost, float)

Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
def official(sqls, tag):
    by = defaultdict(dict)
    for r, s in zip(R, sqls): by[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by) + 1):
            if i > 0: f.write('\n')
            for j in sorted(by.get(i, {})): f.write(by[i][j] + '\n')
    m = {}
    for t, dbd in (('ts', 'database-testsuite'), ('ex', 'database')):
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc'), dbd))
        qm_em, qm = Example.evaluator.accuracy(p, dev, f'{OUT}/dev_{t}_{tag}.txt', etype='all')
        im_em, im = _parse_im(f'{OUT}/dev_{t}_{tag}.txt')
        m[f'QM-{t.upper()}'] = 100*qm; m[f'IM-{t.upper()}'] = 100*im
        m['QM-EM'] = 100*qm_em; m['IM-EM'] = 100*im_em
    return m
CFG = [('A 部署最优(8 候选,全量)', False, False),
       ('B A + 触发救援', False, True),
       ('C 三种子门控(省算力)', True, False),
       ('D 三种子门控 + 触发救援', True, True)]
res = {}
for nm, sg_, rs_ in CFG:
    sqls, cost = stack(sg_, rs_)
    res[nm] = (official(sqls, nm.split()[0]), cost)
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
print('\n=== 官方六指标 + 成本(SParC dev 全量,单一 Qwen3-8B,免训练,因果口径)===')
print(f'{"配置":26s} ' + ' '.join(f'{c:>7s}' for c in cols) + f' {"平均候选数":>9s} {"省算力":>7s}')
for nm, (m, cost) in res.items():
    print(f'{nm:26s} ' + ' '.join(f'{m[c]:7.2f}' for c in cols) +
          f' {cost.mean():9.2f} {100*(1-cost.mean()/8):6.1f}%')

# ================= Q4 =================
print('\n' + '=' * 76)
print('Q4:"池中无正确答案"能用无 gold 信号预测吗?')
print('=' * 76)
nogood = np.array([not any(c['ts'] for c in r['cands']) for r in R])
print(f'  池中无正确答案 {nogood.sum()} 轮({100*nogood.mean():.1f}%)')
ORD = []
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        e = exq(c['sql'], r['db_id'])
        if e is not None: g[e[0]].append(i)
    ORD.append([g[s] for s in sorted(g, key=lambda s: (-len(g[s]), min(g[s])))])
feat = {
    '簇数': np.array([len(o) for o in ORD], float),
    '最大簇规模(负)': np.array([-len(o[0]) if o else 0 for o in ORD], float),
    '前两簇规模差(负)': np.array([-(len(o[0])-len(o[1])) if len(o) >= 2 else -8 for o in ORD], float),
    '最大簇无no-think': np.array([1.0 if o and not (set(o[0]) & NT) else 0.0 for o in ORD]),
    '最大簇全检索': np.array([1.0 if o and set(o[0]) <= {0,1,2,3} else 0.0 for o in ORD]),
    '轮深': np.array([min(r['turn_id'], 3) for r in R], float),
}
print(f'  {"信号":22s} {"AUC(预测池中无正确)":>18s}')
for nm, v in feat.items():
    pos, neg = v[nogood], v[~nogood]
    a = sum((x > y) + 0.5*(x == y) for x in pos for y in neg) / (len(pos)*len(neg))
    print(f'  {nm:22s} {a:18.3f}')
print(f'\n  各触发场景中"池中无正确答案"的比例:')
for nm in ('C 最大簇规模 ≤2', 'D 最大簇无 no-think', 'E 前两簇规模差 ≤1',
           'B 前两簇完全并列(任意规模)', '★ 低置信度并集(C∪D∪E)'):
    idx = TR[nm]
    if not idx: continue
    print(f'    {nm:26s} {len(idx):4d} 轮,其中池中无正确 {int(nogood[idx].sum()):3d} '
          f'({100*nogood[idx].mean():5.1f}%,全局 {100*nogood.mean():.1f}%,'
          f'lift {nogood[idx].mean()/nogood.mean():.2f})')
print(f'\n  救援在"池中无正确"的轮上表现:')
sub = [q for q in TR['★ 低置信度并集(C∪D∪E)'] if nogood[q] and keys[q] in rr]
if sub:
    okr = [bool(ex_correct(rr[keys[q]], R[q]['gold'], R[q]['db_id'])) for q in sub]
    print(f'    这类轮 {len(sub)} 个,救援答对 {sum(okr)} 个({100*np.mean(okr):.1f}%)')
    print(f'    ⇒ **这正是救援唯一能创造价值的地方(仲裁够不到),实测命中 {sum(okr)}/{len(sub)}**')
