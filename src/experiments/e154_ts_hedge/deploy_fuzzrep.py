#!/usr/bin/env python3
"""e154 部署栈 + 簇内再细分(FUZZ)/ 簇内写法数票(TEXT1/TEXT2):复制自 e140/multiswap_det.py,唯一改动 = stage2 最前面按自造区分小库的联合结果把簇内成员再细分、保留严格最大的一组(平票不动)。
结尾追加配置 XF = X 池 + 再细分,与 X 比较并跑四道门。

e115 四槽替换评测:同时把四个转移检索槽(e055/e054/e056/e057)换成本地重跑版本。
  X 机制项 = 首轮池版;Y 环境项 = 本地原版;基线 = F′(本地路由)。
用法:--channel-json chan_eval.json --x "0=名,1=名,2=名,3=名" --y "0=名,..."

基于 e114::把 e097 否定路由通道换成本地 8B 复跑的结果,重建配置 F / F′,比较来源差。
基于 e112 的脚本,只加"路由通道来源"这一个开关。

原说明:e112 第二阶段(PREREG2.md):B = R4 簇内代表偏好;A = 先桥接、后验证。前身:e112 叠加检验:配置 F(deploy_v4.py 原样)+ R4 恒空反连接修复(施加于全部候选,含 e097 路由候选)。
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
IN = 'src/experiments/e081_contrastive'; OUT = 'src/experiments/e154_ts_hedge/out'
sys.path.insert(0, 'src/experiments/e112_single_decision'); import ev as E4
sys.path.insert(0, 'src/experiments/e154_ts_hedge'); from within import fuzz_sig
R = [json.loads(l) for l in open(f'{IN}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ0 = [[c['sql'] for c in r['cands']] for r in R]
TS0 = np.array([[c['ts'] for c in r['cands']] for r in R], int)
import argparse as _ap
_p = _ap.ArgumentParser(); _p.add_argument('--channel-json'); _p.add_argument('--x', default=''); _p.add_argument('--y', default='')
ARGS, _ = _p.parse_known_args()
CH = json.load(open(ARGS.channel_json, encoding='utf-8')) if ARGS.channel_json else {}
NAMES = [c['name'] for c in R[0]['cands']]
def build_pool(spec):
    sq = [list(x) for x in SQ0]; ts = TS0.copy()
    if not spec: return sq, ts, {}
    info = {}
    for item in spec.split(','):
        sl, nm = item.split('='); sl = int(sl); d = CH[nm]
        for k, s in d['sql'].items():
            q = int(k); sq[q][sl] = s; ts[q][sl] = int(d['ts'][k])
        info[sl] = (nm, 100 * ts[:, sl].mean())
    return sq, ts, info
POOLS = {'base': build_pool(''), 'X': build_pool(ARGS.x), 'Y': build_pool(ARGS.y)}
for nm_, (_, tsx, info) in POOLS.items():
    if info: print(f'  池 {nm_}:' + ';'.join(f'槽{sl}({NAMES[sl]}) ← {n}  单链 {a:.2f}' for sl, (n, a) in sorted(info.items())))
def use(which):
    global SQ0, TS0
    SQ0, TS0 = POOLS[which][0], POOLS[which][1]
NEG = r'\b(not|never|without|except|excluding|other than|no )\b'
ISNEG = np.array([bool(re.search(NEG, ' ' + re.sub(r'\s+', ' ', r['question'].lower()) + ' '))
                  for r in R])
KEY = {(str(r['dialog_id']), r['turn_id']): q for q, r in enumerate(R)}
def w(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return s2, (bool(ex_correct(s2, g, db)) if s2 else False)
def load_route(path):
    E = {}
    for l in open(path, encoding='utf-8'):
        if l.strip():
            t = json.loads(l); E[KEY[(str(t['dialog_id']), t['turn_id'])]] = t
    with ProcessPoolExecutor(max_workers=20) as ex:
        o = dict(zip(sorted(E), ex.map(
            w, [(E[q]['pred_sql'], R[q]['gold'], R[q]['db_id']) for q in sorted(E)], chunksize=8)))
    return E, o
ROUTES = {'api': load_route('src/runs/e097_routed/traces.jsonl'),
          'local': load_route('src/runs/e097_local/traces.jsonl'),
          'det': load_route('src/runs/e140_route_det/traces.jsonl')}
E97, o97 = ROUTES['api']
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
PREF = [False]; REPD = {}; FUZZ = [False]; _FZ = {}
def fuzz_split(cands, q):
    texts = sorted({c[0] for c in cands if c[0]})
    if len(texts) < 2: return cands
    key = (q, tuple(texts))
    if key not in _FZ: _FZ[key] = dict(zip(texts, fuzz_sig((texts, R[q]['db_id'], q))))
    grp = defaultdict(list)
    for c in cands: grp[_FZ[key].get(c[0])].append(c)
    sizes = sorted((len(v) for v in grp.values()), reverse=True)
    if len(grp) < 2 or sizes[0] == sizes[1]: return cands
    return max(grp.values(), key=len)
TEXTMAJ = [0]
import sqlglot as _sg
from sqlglot import exp as _exp
def _norm1(sql):
    return re.sub(r'\s+', ' ', (sql or '').strip().rstrip(';').lower())
def _norm2(sql):
    """sqlglot 规范化 + 去表别名(列引用统一成真实表名,别名定义删除)。解析失败回落 _norm1。"""
    try:
        t = _sg.parse_one(sql, read='sqlite')
        amap = {}
        for tb in t.find_all(_exp.Table):
            if tb.alias: amap[tb.alias.lower()] = tb.name.lower(); tb.set('alias', None)
        for c in t.find_all(_exp.Column):
            if c.table and c.table.lower() in amap: c.set('table', _exp.to_identifier(amap[c.table.lower()]))
        return _norm1(t.sql(dialect='sqlite'))
    except Exception:
        return _norm1(sql)
def text_major(cands):
    f = _norm1 if TEXTMAJ[0] == 1 else _norm2
    grp = defaultdict(list)
    for c in cands: grp[f(c[0])].append(c)
    sizes = sorted((len(v) for v in grp.values()), reverse=True)
    if len(grp) < 2 or sizes[0] == sizes[1]: return cands
    return max(grp.values(), key=len)
def stage2(cands, q):
    if PREF[0]:
        un = [c for c in cands if not REPD.get((q, c[1]), False)]
        if un: cands = un
    if FUZZ[0] and len(cands) >= 2: cands = fuzz_split(cands, q)
    if TEXTMAJ[0] and len(cands) >= 2: cands = text_major(cands)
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
def run(prune, fb, route, r4=False, pref=False, src='api'):
    global E97, o97
    E97, o97 = ROUTES[src]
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
# 路由通道本身的差异(两遍一致链共同覆盖的轮次)
Ea, oa = ROUTES['api']; El, ol = ROUTES['local']
both = sorted(set(Ea) & set(El))
diff = [q for q in both if (oa[q][0] or '') != (ol[q][0] or '')]
print(f'路由通道:API {len(Ea)} 轮 / 本地 {len(El)} 轮,共同 {len(both)};SQL 不同 {len(diff)}')
print(f"  该通道自身判对:API {sum(oa[q][1] for q in both)} / 本地 {sum(ol[q][1] for q in both)}(共同 {len(both)} 轮)")
res, SQLS = {}, {}
LBL = {'base': "F′(本地路由)", 'X': 'X', 'Y': 'Y'}
for which in ('base', 'X', 'Y'):
    if which != 'base' and not POOLS[which][2]: continue
    use(which)
    sqls, v = run(True, True, 'all', True, True, os.environ.get('ROUTE_SRC', 'local')); SQLS[which] = sqls
    res[which] = (official(sqls, os.environ.get('TAG', 'e115') + '_' + which), v)
LBL['XF'] = 'X + 簇内再细分(FUZZ)'
use('X'); FUZZ[0] = True
sqls, v = run(True, True, 'all', True, True, os.environ.get('ROUTE_SRC', 'local')); SQLS['XF'] = sqls
res['XF'] = (official(sqls, os.environ.get('TAG', 'e154') + '_XF'), v); FUZZ[0] = False
for _m, _lab in ((1, 'XT1'), (2, 'XT2')):
    LBL[_lab] = f'X + 簇内写法数票 T{_m}'
    use('X'); TEXTMAJ[0] = _m
    sqls, v = run(True, True, 'all', True, True, os.environ.get('ROUTE_SRC', 'local')); SQLS[_lab] = sqls
    res[_lab] = (official(sqls, os.environ.get('TAG', 'e154') + '_' + _lab), v); TEXTMAJ[0] = 0
print('\n=== 官方六指标 ===\n  ' + f"{'配置':<22}" + ' '.join(f'{c:>7s}' for c in cols))
for k, (m, v) in res.items(): print(f'  {LBL[k]:<24} ' + ' '.join(f'{m[c]:7.2f}' for c in cols))
def cmp_(a, b, title, gate=False):
    ma, va = res[a]; mb, vb = res[b]; bt = boot(vb, va)
    ch = sum(1 for q in range(N) if SQLS[a][q] != SQLS[b][q])
    line = (f'\n  [{title}] ' + ' '.join(f'{c} {mb[c]-ma[c]:+.2f}' for c in cols)
            + f"\n    赢/输 {bt['win']}/{bt['loss']}  95%CI [{bt['lo']:+.2f},{bt['hi']:+.2f}]  P(Δ>0)={100*bt['p']:.1f}%  提交 SQL 改变 {ch} 轮")
    if gate:
        g = {'G1 ≥+0.25': mb['QM-TS'] - ma['QM-TS'] >= 0.25, 'G2 赢>输': bt['win'] > bt['loss'],
             'G3 IM-TS 不降': mb['IM-TS'] >= ma['IM-TS'], 'G4 P≥90%': bt['p'] >= 0.90}
        line += '\n    ' + '  '.join(f'{k} {"PASS" if v else "FAIL"}' for k, v in g.items()) + ('  → 全过' if all(g.values()) else '  → 未全过')
    print(line)
    return dict(delta={c: mb[c] - ma[c] for c in cols}, **bt, changed=ch)
print('\n=== 对比 ===')
out = {}
if 'X' in res and 'Y' in res: out['机制 X−Y'] = cmp_('Y', 'X', '机制项 X − Y(同环境,只差首轮池)', gate=True)
if 'Y' in res: out['环境 Y−基线'] = cmp_('base', 'Y', '环境项 Y − F′(纯环境漂移)')
if 'X' in res: out['总 X−基线'] = cmp_('base', 'X', '总效应 X − F′', gate=True)
if 'XF' in res: out['簇内再细分 XF−X'] = cmp_('X', 'XF', '簇内再细分 XF − X(同池)', gate=True)
for _lab in ('XT1', 'XT2'):
    if _lab in res: out[_lab + '−X'] = cmp_('X', _lab, f'簇内写法数票 {_lab} − X(同池)', gate=True)
import itertools
FIRST = [q for q in range(N) if R[q]['turn_id'] == 0]
def agree(which):
    sq = POOLS[which][0]
    ps = []
    for a, b in itertools.combinations([0, 3], 2):
        ps.append(sum(1 for q in FIRST if (exq(sq[q][a], R[q]['db_id']) or {}).get('sig') == (exq(sq[q][b], R[q]['db_id']) or {}).get('sig')) / len(FIRST))
    return 100 * sum(ps) / len(ps)
print('\n=== 首轮:五个检索通道的两两执行结果一致率(描述性)===')
for which in ('base', 'Y', 'X'):
    if which in res: print(f'  {LBL[which]:<24} {agree(which):.1f}%')
json.dump(dict(metrics={k: v[0] for k, v in res.items()}, cmp=out), open(f'{OUT}/deploy_multiswap_' + os.environ.get('TAG', 'e115') + '.json', 'w'),
          ensure_ascii=False, indent=1, default=str)
print('写出 deploy_multiswap.json')
