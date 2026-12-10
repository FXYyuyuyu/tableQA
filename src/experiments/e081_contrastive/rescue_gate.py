#!/usr/bin/env python3
"""用户的修正:selfcheck 确实救回了 7 轮,机制有效,要改的是**触发/接受条件**。

44 次改动里修好 7 / 改坏 15。要让它净正,需要一个能把 fix:break 从 7:15 翻到 >1:1 的门。
本脚本穷举可用的门,分两类:
  **触发门**(生成前可判):簇结构 / 通道构成 / 轮深 / 查询类型
  **接受门**(生成后可判,仍无 gold):救援 SQL 的执行签名**是否落到池中已有的某个簇上**
     —— 这是最重要的一个:让救援充当"多一票"而不是"新答案",共识规则本来就只认票
另外按用户的第 1 点,单独看规模差=0 的 52 轮(而不是"都=2"的 14 轮)。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.planning.transition import classify_op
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
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); NT = {4, 5}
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
def stage2(mem, r, sqls):
    if len(mem) < 2: return min(mem)
    cc = Counter(ex(sqls[i], r['db_id'])['cols'] for i in mem if ex(sqls[i], r['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if ex(sqls[i], r['db_id']) and
               ex(sqls[i], r['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(sqls[i])), -i))
ORD, PICK = [], []
for r in R:
    sq = [c['sql'] for c in r['cands']]
    g = defaultdict(list)
    for i in range(8):
        s = sg(sq[i], r['db_id'])
        if s is not None: g[s].append(i)
    o = [g[s] for s in sorted(g, key=lambda s: (-len(g[s]), min(g[s])))]
    ORD.append(o); PICK.append(stage2(o[0], r, sq) if o else 0)
base = np.array([R[q]['cands'][PICK[q]]['ts'] for q in range(len(R))], int)
print(f'基线 QM-TS {100*base.mean():.2f}')

MODE = {'selfcheck': '★ 低置信度并集(C∪D∪E)', 'counter': 'B 前两簇完全并列(任意规模)'}
for mode, trg in MODE.items():
    p = f'src/runs/e095_{mode}/traces.jsonl'
    got = {}
    for l in open(p, encoding='utf-8'):
        if l.strip():
            t = json.loads(l)
            if t.get('pred_sql'): got[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
    idx = [q for q in TR[trg] if (str(R[q]['dialog_id']), R[q]['turn_id']) in got]
    def w(a):
        q, db, gold, raw = a
        try: s = repair(raw, db) if raw else ''
        except Exception: s = raw
        return (q, s, bool(ex_correct(s, gold, db)) if s else False)
    with ProcessPoolExecutor(max_workers=20) as e_:
        out = list(e_.map(w, [(q, R[q]['db_id'], R[q]['gold'],
                               got[(str(R[q]['dialog_id']), R[q]['turn_id'])]) for q in idx],
                          chunksize=8))
    RES = {q: (s, t) for q, s, t in out}
    print('\n' + '=' * 76)
    print(f'{mode}:{len(idx)} 触发轮')
    print('=' * 76)
    # 每轮的特征
    F = {}
    for q in idx:
        r = R[q]; o = ORD[q]
        rs = RES[q][0]; rsig = sg(rs, r['db_id'])
        oldsig = sg(r['cands'][PICK[q]]['sql'], r['db_id'])
        existing = {sg(r['cands'][i]['sql'], r['db_id']) for i in range(8)}
        F[q] = dict(
            changed=(rsig != oldsig),
            joins_existing=(rsig is not None and rsig in existing and rsig != oldsig),
            brand_new=(rsig is not None and rsig not in existing),
            exec_ok=(rsig is not None), empty=(rsig is not None and rsig[0] == ()),
            topsize=len(o[0]) if o else 0,
            gap=(len(o[0]) - len(o[1])) if len(o) >= 2 else 8,
            no_nt=(not (set(o[0]) & NT)) if o else False,
            op=classify_op(r['question']), depth=min(r['turn_id'], 3),
            base=bool(base[q]), res=bool(RES[q][1]))
    ch = [q for q in idx if F[q]['changed']]
    fx = sum(1 for q in ch if F[q]['res'] and not F[q]['base'])
    bk = sum(1 for q in ch if F[q]['base'] and not F[q]['res'])
    print(f'  改动 {len(ch)} 轮:修好 {fx} / 改坏 {bk}(精度 {100*fx/max(fx+bk,1):.1f}%)')
    print(f'\n  ── 接受门:救援 SQL 的签名落在哪里 ──')
    for nm, key in (('落到池中已有的另一个簇(=投一票)', 'joins_existing'),
                    ('全新签名(=发明新答案)', 'brand_new'),
                    ('执行失败', None), ('返回空', 'empty')):
        if key is None:
            sel = [q for q in ch if not F[q]['exec_ok']]
        else:
            sel = [q for q in ch if F[q][key]]
        f_ = sum(1 for q in sel if F[q]['res'] and not F[q]['base'])
        b_ = sum(1 for q in sel if F[q]['base'] and not F[q]['res'])
        print(f'    {nm:30s} {len(sel):3d} 轮  修好 {f_:2d} / 改坏 {b_:2d}  '
              f'精度 {100*f_/max(f_+b_,1):5.1f}%')
    print(f'\n  ── 触发门:按场景切片(仅看改动轮)──')
    SL = [('最大簇规模 ≤2', lambda f: f['topsize'] <= 2),
          ('最大簇规模 3-4', lambda f: 3 <= f['topsize'] <= 4),
          ('最大簇规模 ≥5', lambda f: f['topsize'] >= 5),
          ('规模差 = 0(并列)', lambda f: f['gap'] == 0),
          ('规模差 1-2', lambda f: 1 <= f['gap'] <= 2),
          ('规模差 ≥3', lambda f: f['gap'] >= 3),
          ('最大簇无 no-think', lambda f: f['no_nt']),
          ('最大簇有 no-think', lambda f: not f['no_nt']),
          ('turn0', lambda f: f['depth'] == 0), ('turn≥1', lambda f: f['depth'] >= 1),
          ('SCRATCH', lambda f: f['op'] == 'SCRATCH'),
          ('REFINE/SORT/SET', lambda f: f['op'] in ('REFINE', 'SORT', 'SET')),
          ('AGGREGATE', lambda f: f['op'] == 'AGGREGATE')]
    for nm, fn in SL:
        sel = [q for q in ch if fn(F[q])]
        if not sel: continue
        f_ = sum(1 for q in sel if F[q]['res'] and not F[q]['base'])
        b_ = sum(1 for q in sel if F[q]['base'] and not F[q]['res'])
        star = ' ★' if f_ > b_ and f_ + b_ >= 3 else ''
        print(f'    {nm:24s} {len(sel):3d} 轮  修好 {f_:2d} / 改坏 {b_:2d}  '
              f'精度 {100*f_/max(f_+b_,1):5.1f}%{star}')
    # 端到端:接受门
    print(f'\n  ── 端到端(仅在门内采用救援)──')
    def endto(gate):
        v = base.copy()
        for q in idx:
            if F[q]['changed'] and gate(F[q]): v[q] = int(F[q]['res'])
        w_ = int(((v == 1) & (base == 0)).sum()); l_ = int(((v == 0) & (base == 1)).sum())
        return v, w_, l_
    GATES = [('全部采用(对照)', lambda f: True),
             ('★仅当落到已有的另一个簇', lambda f: f['joins_existing']),
             ('仅当为全新签名', lambda f: f['brand_new']),
             ('仅当落已有簇 且 规模差≤1', lambda f: f['joins_existing'] and f['gap'] <= 1),
             ('仅当落已有簇 且 最大簇≤4', lambda f: f['joins_existing'] and f['topsize'] <= 4),
             ('仅当落已有簇 且 最大簇无no-think', lambda f: f['joins_existing'] and f['no_nt']),
             ('仅当落已有簇 且 turn≥1', lambda f: f['joins_existing'] and f['depth'] >= 1)]
    for nm, g_ in GATES:
        v, w_, l_ = endto(g_)
        chi = (w_ - l_) ** 2 / max(w_ + l_, 1)
        print(f'    {nm:34s} QM-TS {100*v.mean():6.2f} '
              f'(Δ{100*(v.mean()-base.mean()):+5.2f}) 赢{w_:3d}/输{l_:3d} χ²={chi:5.2f}'
              f'{" SIG" if chi > 3.84 else ""}')
    # 入池版(救援作第 9 票)+ 门
    print(f'  ── 入池版(救援作第 9 票,仅在门内加入)──')
    def endto_pool(gate):
        v = base.copy()
        for q in idx:
            if not gate(F[q]): continue
            r = R[q]; sq = [c['sql'] for c in r['cands']] + [RES[q][0]]
            ts = [c['ts'] for c in r['cands']] + [RES[q][1]]
            g = defaultdict(list)
            for i, s_ in enumerate(sq):
                x = sg(s_, r['db_id'])
                if x is not None: g[x].append(i)
            if not g: continue
            mem = g[max(g, key=lambda s_: (len(g[s_]), -min(g[s_])))]
            v[q] = int(ts[stage2(mem, r, sq)])
        w_ = int(((v == 1) & (base == 0)).sum()); l_ = int(((v == 0) & (base == 1)).sum())
        return v, w_, l_
    for nm, g_ in (('全部入池(对照)', lambda f: True),
                   ('★仅当落到已有的另一个簇', lambda f: f['joins_existing']),
                   ('仅当执行成功且非空', lambda f: f['exec_ok'] and not f['empty'])):
        v, w_, l_ = endto_pool(g_)
        chi = (w_ - l_) ** 2 / max(w_ + l_, 1)
        print(f'    {nm:34s} QM-TS {100*v.mean():6.2f} '
              f'(Δ{100*(v.mean()-base.mean()):+5.2f}) 赢{w_:3d}/输{l_:3d} χ²={chi:5.2f}'
              f'{" SIG" if chi > 3.84 else ""}')

# ================= 最优门的自助检验 =================
print('\n' + '=' * 76)
print('最优门的逐对话自助检验(2000 次,判断是否真的可用)')
print('=' * 76)
p = 'src/runs/e095_selfcheck/traces.jsonl'
got = {}
for l in open(p, encoding='utf-8'):
    if l.strip():
        t = json.loads(l)
        if t.get('pred_sql'): got[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql']
idx = [q for q in TR['★ 低置信度并集(C∪D∪E)'] if (str(R[q]['dialog_id']), R[q]['turn_id']) in got]
def w2(a):
    q, db, gold, raw = a
    try: s = repair(raw, db) if raw else ''
    except Exception: s = raw
    return (q, s, bool(ex_correct(s, gold, db)) if s else False)
with ProcessPoolExecutor(max_workers=20) as e_:
    out = list(e_.map(w2, [(q, R[q]['db_id'], R[q]['gold'],
                            got[(str(R[q]['dialog_id']), R[q]['turn_id'])]) for q in idx],
                      chunksize=8))
RES = {q: (s, t) for q, s, t in out}
F = {}
for q in idx:
    r = R[q]; o = ORD[q]
    rsig = sg(RES[q][0], r['db_id']); oldsig = sg(r['cands'][PICK[q]]['sql'], r['db_id'])
    existing = {sg(r['cands'][i]['sql'], r['db_id']) for i in range(8)}
    F[q] = dict(changed=(rsig != oldsig),
                joins=(rsig is not None and rsig in existing and rsig != oldsig),
                gap=(len(o[0]) - len(o[1])) if len(o) >= 2 else 8,
                no_nt=(not (set(o[0]) & NT)) if o else False,
                depth=min(r['turn_id'], 3), res=bool(RES[q][1]))
DID = np.array([int(r['dialog_id']) for r in R])
uniq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0)
CFG = [('仅当落已有簇', lambda f: f['joins']),
       ('仅当落已有簇 且 最大簇无no-think', lambda f: f['joins'] and f['no_nt']),
       ('仅当落已有簇 且 turn≥1', lambda f: f['joins'] and f['depth'] >= 1),
       ('仅当落已有簇 且 规模差=0(并列)', lambda f: f['joins'] and f['gap'] == 0),
       ('仅当规模差=0(并列),不看落点', lambda f: f['gap'] == 0)]
print(f'  {"门":36s} {"QM-TS":>7s} {"Δ":>6s} {"95%CI":>16s} {"P(Δ>0)":>7s}')
for nm, g_ in CFG:
    v = base.copy()
    for q in idx:
        if F[q]['changed'] and g_(F[q]): v[q] = int(F[q]['res'])
    d = v - base
    bydlg = defaultdict(list)
    for q in range(len(R)): bydlg[DID[q]].append(d[q])
    boot = []
    for _ in range(2000):
        smp = rng.choice(uniq, len(uniq), replace=True)
        tot = sum(sum(bydlg[x]) for x in smp)
        n = sum(len(bydlg[x]) for x in smp)
        boot.append(100 * tot / max(n, 1))
    boot = np.array(boot)
    print(f'  {nm:36s} {100*v.mean():7.2f} {100*(v.mean()-base.mean()):+6.2f} '
          f'[{np.percentile(boot,2.5):+5.2f},{np.percentile(boot,97.5):+5.2f}] '
          f'{100*(boot>0).mean():6.1f}%')
