#!/usr/bin/env python3
"""e112 第二阶段(PREREG2.md):B = R4 簇内代表偏好;A = 先桥接、后验证。前身:e112 叠加检验:配置 F(deploy_v4.py 原样)+ R4 恒空反连接修复(施加于全部候选,含 e097 路由候选)。
输入读 e081_contrastive,输出写 scratch,不覆盖 pred_F。
原说明:完整组合:train 证伪剪枝 + P4 空簇回退 + e097 历史链一致路由(否定轮 + 下游轮同步)。

三个机制作用面互不重叠:
  剪枝  所有 ≥2 簇的轮次(生效 51 轮)          —— 选择端
  回退  胜出簇执行结果为空的轮次(63 轮)         —— 选择端
  路由  否定轮 46 + 其下游轮 24 = 70 轮        —— 生成端(检索提示词)
路由按"顶替 e055 槽位"实现,e055 是主候选;其余 7 个候选不变。
⚠️ e097 为 DashScope API 生成,池内 8 候选为本地 vLLM;来源差实测 −0.44pp。
"""
import json, os, re, sys, sqlite3, hashlib
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
import networkx as nx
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
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    s1, _, _ = repair_join(sql, SCH[db], FS[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    return s2 or sql
IN = 'src/experiments/e081_contrastive'; OUT = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
sys.path.insert(0, OUT); import ev as E4
R = [json.loads(l) for l in open(f'{IN}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ0 = [[c['sql'] for c in r['cands']] for r in R]
TS0 = np.array([[c['ts'] for c in r['cands']] for r in R], int)
NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
ISNEG = np.array([bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', r['question'].lower()) + ' '))
                  for r in R])
KEY = {(str(r['dialog_id']), r['turn_id']): q for q, r in enumerate(R)}
E97 = {}
for l in open('src/runs/e097_routed/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l); E97[KEY[(str(t['dialog_id']), t['turn_id'])]] = t
def w(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return s2, (bool(ex_correct(s2, g, db)) if s2 else False)
with ProcessPoolExecutor(max_workers=20) as ex:
    o97 = dict(zip(sorted(E97), ex.map(
        w, [(E97[q]['pred_sql'], R[q]['gold'], R[q]['db_id']) for q in sorted(E97)], chunksize=8)))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
_P = {}
def plan_rows(sql, db):
    k = (db, sql)
    if k not in _P:
        p = os.path.join('data', 'sparc', 'database', db, db + '.sqlite')
        try:
            con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
            _P[k] = [str(x[-1]).lower() for x in
                     con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall()]
            con.close()
        except Exception: _P[k] = None
    return _P[k]
def K_p4(sql, db):
    rs = plan_rows(sql, db)
    seq = tuple(m.group(1) for x in (rs or [])
                for m in [re.search(r'\b(?:scan|search)\s+(?:table\s+)?([a-z_][a-z0-9_]*)', x)] if m)
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    if m:
        wc = m.group(1)
        wh = (len(re.findall(r'\band\b|\bor\b', wc)) + 1,
              tuple(sorted(set(re.findall(
                  r'(>=|<=|!=|<>|=|>|<|\blike\b|\bin\b|\bbetween\b|\bnot\b)', wc)))))
    else: wh = (0, ())
    return (seq, wh)
# train 规则
RULES = json.load(open(f'{IN}/_train_rules.json'))
src = open(f'{IN}/rule_search2.py').read().split('# ---------- train ----------')[0]
ns = {}; exec(src, ns)
cue_vec, prop_vec, CN, PROPN = ns['cue_vec'], ns['prop_vec'], list(ns['CUES']), ns['PROPN']
DC = np.array([cue_vec(r['question']) for r in R], bool)
def dprops(q, sql):
    e = exq(sql, R[q]['db_id'])
    return prop_vec(sql, R[q]['db_id'], e['n'] if e else 0, e['ncol'] if e else 0, e is not None)
def dcue(q, name):
    if name == '<any>': return True
    inv = name.endswith('(无)'); nm = name[:-3] if inv else name
    v = DC[q, CN.index(nm)]; return (not v) if inv else v
def hit(q, sql):
    pv = dprops(q, sql)
    def gp(name):
        inv = name.endswith('(无)'); nm = name[:-3] if inv else name
        v = pv[PROPN.index(nm)]; return (not v) if inv else v
    for p, n, cn, p1, p2 in RULES:
        if dcue(q, cn) and gp(p1) and (p2 is None or gp(p2)): return True
    return False
PREF = [False]; REPD = {}
def stage2(cands, q):
    if PREF[0]:
        un = [c for c in cands if not REPD.get((q, c[1]), False)]
        if un: cands = un
    if len(cands) < 2: return cands[0]
    db = R[q]['db_id']
    cc = Counter(exq(s, db)['cols'] for s, _, _ in cands if exq(s, db))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        cands = [c for c in cands if exq(c[0], db) and exq(c[0], db)['cols'] == t] or cands
    return max(cands, key=lambda c: (float(SIGN @ form(c[0])), -c[1]))
RU = {}
def select(q, cands, prune, fb):
    db = R[q]['db_id']; RU[q] = None
    g = defaultdict(list)
    for j, (s, o, t) in enumerate(cands):
        e = exq(s, db)
        if e is not None: g[e['sig']].append(j)
    if not g: return cands[0]
    if prune and len(g) >= 2:
        H = {j: hit(q, cands[j][0]) for j in range(len(cands))}
        surv = [s for s in g if not all(H[j] for j in g[s])]
        if surv: g = {s: g[s] for s in surv}
    s_ = max(g, key=lambda s: (len(g[s]), -min(cands[j][1] for j in g[s]))); mem = g[s_]
    if not (fb and s_[0] == ()) and len(g) >= 2:
        o2 = sorted(g, key=lambda s: (len(g[s]), -min(cands[j][1] for j in g[s])), reverse=True)
        RU[q] = stage2([cands[j] for j in g[o2[1]]], q)
    if fb and s_[0] == ():
        h = defaultdict(list)
        for j, (s, o, t) in enumerate(cands):
            e = exq(s, db)
            if e is not None: h[(e['sig'], K_p4(s, db))].append(j)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), -min(cands[j][1] for j in h[s])))]
    return stage2([cands[j] for j in mem], q)
def build0(q, route):
    c = [(SQ0[q][i], i, bool(TS0[q][i])) for i in range(8)]
    if route and q in E97 and o97[q][0]:
        if route == 'neg' and E97[q]['pass'] != 'A': return c
        c[0] = (o97[q][0], 0, bool(o97[q][1]))
    return c
R4J = sorted({(s, R[q]['gold'], R[q]['db_id']) for q in range(N) for s, _, _ in build0(q, 'all') + build0(q, None)
              if E4.r4_repair(s or '', R[q]['db_id'])[1]})
def w4(a):
    s, g, db = a
    s2 = E4.r4_repair(s, db)[0]
    return (s, db), (s2, bool(ex_correct(s2, g, db)))
with ProcessPoolExecutor(max_workers=20) as ex:
    R4M = dict(ex.map(w4, R4J, chunksize=2))
print(f'R4 触发的不同候选 SQL {len(R4M)} 条', flush=True)
def build(q, route, r4=False):
    c = build0(q, route)
    for s, i, t in c: REPD[(q, i)] = bool(r4) and (s, R[q]['db_id']) in R4M
    if r4: c = [(R4M[(s, R[q]['db_id'])][0], i, R4M[(s, R[q]['db_id'])][1]) if (s, R[q]['db_id']) in R4M else (s, i, t)
                for s, i, t in c]
    return c
def run(prune, fb, route, r4=False, pref=False):
    PREF[0] = pref; sq, ts = [], []
    for q in range(N):
        s, _, t = select(q, build(q, route, r4), prune, fb)
        sq.append(s); ts.append(int(t))
    return sq, np.array(ts, int)
Example.configuration('sparc'); dev = load_dialogues('sparc', 'dev')
def official(sqls, tag):
    by = defaultdict(dict)
    for r, s in zip(R, sqls): by[int(r['dialog_id'])][r['turn_id']] = s or 'SELECT *'
    p = f'{OUT}/pred_{tag}.sql'
    with open(p, 'w', encoding='utf-8') as f:
        for i in range(max(by)+1):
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

import bv as BV
cols = ['QM-EM', 'QM-TS', 'QM-EX', 'IM-EM', 'IM-TS', 'IM-EX']
DID = np.array([int(r['dialog_id']) for r in R]); uq = sorted(set(DID.tolist()))
def boot(v1, v0):
    d = v1 - v0; byd = defaultdict(list)
    for q in range(N): byd[DID[q]].append(d[q])
    rng = np.random.RandomState(0); o = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        o.append(100*sum(sum(byd[x]) for x in smp)/max(sum(len(byd[x]) for x in smp), 1))
    o = np.array(o)
    return dict(win=int(((v1 == 1) & (v0 == 0)).sum()), loss=int(((v1 == 0) & (v0 == 1)).sum()),
                lo=float(np.percentile(o, 2.5)), hi=float(np.percentile(o, 97.5)), p=float((o > 0).mean()))
res, SQLS, RUS = {}, {}, {}
for nm, r4, pf in (('F', False, False), ('F4', True, False), ('F4p', True, True)):
    sqls, v = run(True, True, 'all', r4, pf); SQLS[nm] = sqls; RUS[nm] = dict(RU)
    res[nm] = (official(sqls, 'e112b_' + nm), v)
def show(nm):
    print(f'  {nm:<8} ' + ' '.join(f'{res[nm][0][c]:7.2f}' for c in cols))
print('=== 官方六指标 ===\n  配置     ' + ' '.join(f'{c:>7s}' for c in cols))
for nm in res: show(nm)
bF = boot(res['F4p'][1], res['F'][1])
B_PASS = all(res['F4p'][0][c] >= res['F'][0][c] - 1e-9 for c in cols) and bF['loss'] == 0 and res['F4p'][0]['QM-TS'] > res['F'][0]['QM-TS']
print(f"\n[B] F4p 相对 F:" + ' '.join(f"{c} {res['F4p'][0][c]-res['F'][0][c]:+.2f}" for c in cols)
      + f"  赢/输 {bF['win']}/{bF['loss']}  95%CI [{bF['lo']:+.2f},{bF['hi']:+.2f}]  P(Δ>0)={100*bF['p']:.1f}%"
      + f"  → 采纳判据 {'PASS' if B_PASS else 'FAIL'};G1 {'PASS' if res['F4p'][0]['QM-TS']-res['F'][0]['QM-TS'] >= 0.25 else 'FAIL'} G4 {'PASS' if bF['p'] >= 0.9 else 'FAIL'}")
chg = [q for q in range(N) if SQLS['F4'][q] != SQLS['F4p'][q]]
print(f'  F4p 相对 F4 代表改变 {len(chg)} 轮:' + ', '.join(f"{R[q]['dialog_id']}-{R[q]['turn_id']}({res['F4'][1][q]}→{res['F4p'][1][q]})" for q in chg))
base = 'F4p' if B_PASS else 'F'
BVJ = json.load(open(f'{OUT}/bridge_train.json', encoding='utf-8'))
RULES = set(BVJ['enabled']); BV_PASS = bool(BVJ['e2e_pass']) and bool(RULES)
CELLS = {tuple(c) for c in json.load(open(f'{OUT}/calib_train.json', encoding='utf-8'))['ON']['inherit_cells']}
OUTJ = dict(B_PASS=B_PASS, base=base, BV_PASS=BV_PASS, BV_RULES=sorted(RULES), B=bF,
            metrics={k: v[0] for k, v in res.items()}, ts={k: v[1].tolist() for k, v in res.items()})
print(f'\n[A] BV 判定基线 = {base};train 启用规则 {sorted(RULES)};train 端到端 {"PASS" if BVJ["e2e_pass"] else "FAIL"}')
if BV_PASS:
    sq_b, RU_b, v_b = SQLS[base], RUS[base], res[base][1]
    POSQ = {(str(r['dialog_id']), r['turn_id']): q for q, r in enumerate(R)}
    DQ = defaultdict(dict)
    for r in R: DQ[str(r['dialog_id'])][r['turn_id']] = r['question']
    jobs = []
    for q in range(N):
        if RU_b.get(q) is None: continue
        r = R[q]; did = str(r['dialog_id']); tp = POSQ.get((did, r['turn_id'] - 1))
        qs = ' || '.join(DQ[did][k].lower() for k in sorted(DQ[did]) if k <= r['turn_id'])
        jobs.append((q, sq_b[q], RU_b[q][0], r['db_id'], qs, sq_b[tp] if tp is not None else None))
    with ProcessPoolExecutor(max_workers=20) as ex:
        BR = dict(ex.map(BV.bridge, jobs, chunksize=2))
    sq_n, v_n = list(sq_b), v_b.copy(); stat = defaultdict(Counter); cat = defaultdict(Counter); sw_log = []
    for q, W, J, db, qs, prev in jobs:
        wo, jo = bool(v_b[q]), bool(RU_b[q][2]); br = BR.get(q)
        oc = '胜出对' if wo and not jo else ('次簇对' if jo and not wo else ('都对' if wo else '都错'))
        cat[br[0] if br else '无法单点桥接'][oc] += 1
        if br is None: continue
        vt = BV.vote(br, W, J, db, R[q]['question'], qs, prev, CELLS)
        if vt is None: continue
        name, s = vt; side = '投次簇' if s > 0 else '投胜出'
        stat[name][side] += 1
        if wo != jo: stat[name][side + ('·对' if (s > 0) == jo else '·错')] += 1
        if s > 0 and name in RULES:
            sq_n[q] = J; v_n[q] = int(jo); stat[name]['改选'] += 1
            sw_log.append(dict(t=f"{R[q]['dialog_id']}-{R[q]['turn_id']}", rule=name, w_ok=wo, j_ok=jo))
    res['BV'] = (official(sq_n, 'e112b_BV'), v_n)
    bB = boot(v_n, v_b); mb, mn = res[base][0], res['BV'][0]
    fx, bk = bB['win'], bB['loss']
    gates = {'G1': mn['QM-TS'] - mb['QM-TS'] >= 0.25, 'G2': (fx / (fx + bk) > 0.5) if fx + bk else False,
             'G3': mn['IM-TS'] >= mb['IM-TS'], 'G4': bB['p'] >= 0.9}
    print('  桥接决策 × 结果:', {k: dict(v) for k, v in cat.items()})
    for k, c in stat.items(): print(f'  {k:<14} ' + '  '.join(f'{a} {b}' for a, b in sorted(c.items())))
    show('BV')
    print(f"  BV 相对 {base}:" + ' '.join(f"{c} {mn[c]-mb[c]:+.2f}" for c in cols)
          + f"  改选 {len(sw_log)} 修好 {fx} / 改坏 {bk}  95%CI [{bB['lo']:+.2f},{bB['hi']:+.2f}]  P(Δ>0)={100*bB['p']:.1f}%  "
          + ' '.join(f'{k} {"PASS" if v else "FAIL"}' for k, v in gates.items()))
    print('  改选明细:', sw_log)
    OUTJ.update(BV=bB, BV_gates=gates, BV_stat={k: dict(v) for k, v in stat.items()}, BV_bridge={k: dict(v) for k, v in cat.items()},
                BV_switch=sw_log, BV_metrics=mn)
else:
    print('  BV 未过 train 门,按预注册不上 dev。')
json.dump(OUTJ, open(f'{OUT}/deploy_bv.json', 'w'), ensure_ascii=False, indent=1, default=str)
print('写出 deploy_bv.json')
