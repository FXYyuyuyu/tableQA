#!/usr/bin/env python3
"""e115 四槽替换评测:同时把四个转移检索槽(e055/e054/e056/e057)换成本地重跑版本。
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
IN = 'src/experiments/e081_contrastive'; OUT = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
os.makedirs(OUT, exist_ok=True); sys.path.insert(0, 'src/experiments/e112_single_decision'); import ev as E4   # 临时目录重启后会被清空:ev 取仓库版本(同 e154 deploy_fuzzrep)
DS = os.environ.get('DS', 'sparc')                     # e220:数据集(cosql 时用 CACHE 指定候选缓存,路由通道置空)
R = [json.loads(l) for l in open(os.environ.get('CACHE', f'{IN}/cache.jsonl'), encoding='utf-8')]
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
    nsl = max(int(it.split('=')[0]) for it in spec.split(',')) + 1      # e179:允许槽号 ≥ 8(第 9 条起追加列)
    if nsl > ts.shape[1]:
        for row in sq: row.extend([''] * (nsl - len(row)))
        ts = np.concatenate([ts, np.zeros((ts.shape[0], nsl - ts.shape[1]), dtype=ts.dtype)], axis=1)
    for item in spec.split(','):
        sl, nm = item.split('='); sl = int(sl)
        if nm == 'NONE':                                   # e199:置空该槽(执行失败不参与投票)= 从池中删除
            for q in range(len(sq)): sq[q][sl] = ''; ts[q][sl] = 0
            info[sl] = ('NONE', 0.0); continue
        d = CH[nm]
        for k, s in d['sql'].items():
            q = int(k); sq[q][sl] = s; ts[q][sl] = int(d['ts'][k])
        info[sl] = (nm, 100 * ts[:, sl].mean())
    return sq, ts, info
POOLS = {'base': build_pool(''), 'X': build_pool(ARGS.x), 'Y': build_pool(ARGS.y)}
for nm_, (_, tsx, info) in POOLS.items():
    if info: print(f'  池 {nm_}:' + ';'.join(f'槽{sl}({NAMES[sl] if sl < len(NAMES) else "追加"}) ← {n}  单链 {a:.2f}' for sl, (n, a) in sorted(info.items())))
_CUR = ['']
def use(which):
    global SQ0, TS0
    SQ0, TS0 = POOLS[which][0], POOLS[which][1]; _CUR[0] = which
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
          'det': load_route(os.environ.get('ROUTE_DET_PATH') or 'src/runs/e140_route_det/traces.jsonl'), 'none': ({}, {})} if DS == 'sparc' else {k: ({}, {}) for k in ('api', 'local', 'det')}
E97, o97 = ROUTES['api']
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
if os.environ.get('NOJ2') == '1': SIGN[2] = 0     # e326:簇内代表先验去掉"≥2 连接 +1"
_E = {}
_ALIGN = os.environ.get('SIG_ALIGN', '') == '1'          # e247:投票签名与评测语义对齐(去 DISTINCT 后执行、对列顺序不变)
if _ALIGN:
    sys.path.insert(0, 'src/experiments/e193_baserate'); from nodistinct import strip_distinct as _sd
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        if e.status == 'ok' and _ALIGN:
            e2 = executor.run(_sd(sql or ''), db)
            rows = e2.rows if e2.status == 'ok' else e.rows
            sig = ((tuple(sorted(map(repr, zip(*sorted(zip(*rows), key=lambda c: sorted(map(repr, c))))))), len(e.columns)) if rows
                   else ((), tuple(c.lower() for c in e.columns)))
        else:
            sig = ((tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), tuple(c.lower() for c in e.columns))) if e.status == 'ok' else None
        _E[k] = None if e.status != 'ok' else \
            dict(sig=sig, cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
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
IXP = int(os.environ.get('IXPREF') == '1')             # e326:簇内次键 = 用 INTERSECT 者优先(仅 UGROUND 时生效)
UGROUND = os.environ.get('UGROUND') == '1'             # e326:簇内代表先按"无依据字面值数"少者(依据 = 本段至今问句)
if UGROUND:
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror'); import ground_core as _GC
    CTX = _GC.contexts(R, lambda r: str(r['dialog_id']), lambda r: r['turn_id'], lambda r: r['question'])
_S2 = [None]
def stage2(cands, q):
    _S2[0] = {}
    if PREF[0]:
        un = [c for c in cands if not REPD.get((q, c[1]), False)]
        if un: cands = un
    _S2[0]['after_pref'] = [c[1] for c in cands]
    if len(cands) < 2: return cands[0]
    db = R[q]['db_id']
    cc = Counter(exq(s, db)['cols'] for s, _, _ in cands if exq(s, db))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        cands = [c for c in cands if exq(c[0], db) and exq(c[0], db)['cols'] == t] or cands
    _S2[0]['after_cols'] = [c[1] for c in cands]
    if EMREP is not None:                                # e223:簇内代表改按 EM 导向打分(train 学得;特征减簇内均值 + 槽位来源独热)
        F = np.array([_EMF(c[0]) for c in cands]); F = F - F.mean(0)
        oh = np.array([[float(c[1] == j) for j in range(8)] for c in cands])
        sc = np.hstack([F, oh]) @ EMREP
        if os.environ.get('EMFUZZ'):                     # e223b:只在与写法先验代表"自造区分库上结果也相同"的成员里换
            r0 = max(range(len(cands)), key=lambda i: (float(SIGN @ form(cands[i][0])), -cands[i][1]))
            texts = sorted({c[0] for c in cands if c[0]})
            if len(texts) >= 2:
                key = (q, tuple(texts))
                if key not in _FZ: _FZ[key] = dict(zip(texts, _fuzz_sig((texts, db, q))))
                ok = [i for i in range(len(cands)) if _FZ[key].get(cands[i][0]) == _FZ[key].get(cands[r0][0]) and _FZ[key].get(cands[r0][0]) not in (None, ())]
                if not ok: return cands[r0]
                return cands[max(ok, key=lambda i: (round(float(sc[i]), 9), -cands[i][1]))]
        return cands[max(range(len(cands)), key=lambda i: (round(float(sc[i]), 9), -cands[i][1]))]
    if UGROUND: return max(cands, key=lambda c: (-_GC.UG(c[0], CTX[q])[0], IXP * _GC.ix(c[0]), float(SIGN @ form(c[0])), -c[1]))
    return max(cands, key=lambda c: (float(SIGN @ form(c[0])), -c[1]))
EMREP = None
if os.environ.get('EMREP'):
    import importlib.util as _iu2
    _sp2 = _iu2.spec_from_file_location('e223learn', 'src/experiments/e223_em_rep/learn.py'); _EL = _iu2.module_from_spec(_sp2); _sp2.loader.exec_module(_EL)
    EMREP = np.array(json.load(open(os.environ['EMREP']))['coef']); _EMF = _EL.feats
    _FZ = {}
    if os.environ.get('EMFUZZ'):
        sys.path.insert(0, 'src/experiments/e154_ts_hedge'); from within import fuzz_sig as _fuzz_sig
RU = {}
VW = {int(a): float(b) for a, b in (x.split(':') for x in os.environ.get('VOTE_W', '').split(',') if x)}   # e203:按槽位的投票权重(缺省 1)
def _wt(js, cands): return round(sum(VW.get(cands[j][1], 1.0) for j in js), 9)
DLOG = {}; _DL = [os.environ.get('DECLOG', '')]   # e271:逐轮决策记录(只在 X 池记录)
def select(q, cands, prune, fb):
    db = R[q]['db_id']; RU[q] = None
    g = defaultdict(list)
    for j, (s, o, t) in enumerate(cands):
        e = exq(s, db)
        if e is not None: g[e['sig']].append(j)
    if _DL[0] and _CUR[0] == 'X':
        _sid = {s: i for i, s in enumerate(g)}
        DLOG[q] = dict(cands=[dict(slot=o, sql=s, ok=bool(t), rep=bool(REPD.get((q, o), False)), grp=_sid.get((exq(s, db) or {}).get('sig'), -1),
                                  empty=bool(exq(s, db)) and exq(s, db)['sig'][0] == ()) for s, o, t in cands], pruned=[], fb=False)
    if not g: return cands[0]
    if prune and len(g) >= 2:
        H = {j: hit(q, cands[j][0]) for j in range(len(cands))}
        surv = [s for s in g if not all(H[j] for j in g[s])]
        if _DL[0] and _CUR[0] == 'X':
            DLOG[q]['hit'] = [j for j in H if H[j]]; DLOG[q]['pruned'] = [_sid[s] for s in g if s not in surv] if surv else []
        if surv: g = {s: g[s] for s in surv}
    s_ = max(g, key=lambda s: (_wt(g[s], cands), len(g[s]), -min(cands[j][1] for j in g[s]))); mem = g[s_]
    if _DL[0] and _CUR[0] == 'X': DLOG[q]['win'] = _sid[s_]
    if not (fb and s_[0] == ()) and len(g) >= 2:
        o2 = sorted(g, key=lambda s: (_wt(g[s], cands), len(g[s]), -min(cands[j][1] for j in g[s])), reverse=True)
        RU[q] = stage2([cands[j] for j in g[o2[1]]], q)
        if _DL[0] and _CUR[0] == 'X': DLOG[q]['second'] = _sid[o2[1]]
    if fb and s_[0] == ():
        h = defaultdict(list)
        for j, (s, o, t) in enumerate(cands):
            e = exq(s, db)
            if e is not None: h[(e['sig'], K_p4(s, db))].append(j)
        if h: mem = h[max(h, key=lambda s: (_wt(h[s], cands), len(h[s]), -min(cands[j][1] for j in h[s])))]
        if _DL[0] and _CUR[0] == 'X': DLOG[q]['fb'] = True; DLOG[q]['fb_mem'] = [cands[j][1] for j in mem]
    ch = stage2([cands[j] for j in mem], q)
    if _DL[0] and _CUR[0] == 'X': DLOG[q]['s2'] = _S2[0]; DLOG[q]['stage2_in'] = [cands[j][1] for j in mem]; DLOG[q]['chosen'] = ch[1]; DLOG[q]['chosen_ok'] = bool(ch[2])
    return ch
def build0(q, route):
    c = [(SQ0[q][i], i, bool(TS0[q][i])) for i in range(len(SQ0[q]))]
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
R5 = os.environ.get('R5', '') == '1'                    # e204:值落错列修复(投票前作用于全部候选;修复后须执行成功)
if R5:
    import importlib.util as _iu
    _sp = _iu.spec_from_file_location('e204vc', 'src/experiments/e204_value_column/j5.py'); _VC = _iu.module_from_spec(_sp); _sp.loader.exec_module(_VC)
    _R5C = {}
def r5(s, db):
    if not R5 or not s: return s
    key = (s, db)
    if key not in _R5C:
        new = None
        try: new = _VC.repair(s, db)
        except Exception: new = None
        if new:
            try:
                con = sqlite3.connect(f'file:{os.path.join("data", "sparc", "database", db, db + ".sqlite")}?mode=ro', uri=True); con.execute(new).fetchmany(1); con.close()
            except Exception: new = None
        _R5C[key] = new or s
    return _R5C[key]
UNCAST = os.environ.get('UNCAST', '') == '1'
if UNCAST:
    sys.path.insert(0, 'src/experiments/e325_cosql_errors'); from uncast import uncast as _uncast
def build(q, route, r4=False):
    c = build0(q, route)
    if R5: c = [(r5(s, R[q]['db_id']), i, t) for s, i, t in c]
    for s, i, t in c: REPD[(q, i)] = bool(r4) and (s, R[q]['db_id']) in R4M
    if r4: c = [(R4M[(s, R[q]['db_id'])][0], i, R4M[(s, R[q]['db_id'])][1]) if (s, R[q]['db_id']) in R4M else (s, i, t)
                for s, i, t in c]
    if UNCAST: c = [(_uncast(s), i, t) for s, i, t in c]   # e325:去 CAST 包装(投票前，全部候选;t 为旧标签，只作诊断)
    return c
def run(prune, fb, route, r4=False, pref=False, src='api'):
    global E97, o97
    E97, o97 = ROUTES[src]
    PREF[0] = pref; sq, ts = [], []
    for q in range(N):
        s, _, t = select(q, build(q, route, r4), prune, fb)
        sq.append(s); ts.append(int(t))
    return sq, np.array(ts, int)
Example.configuration(DS); dev = load_dialogues(DS, 'dev')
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
        Example.evaluator.change_database(os.path.join(dataset_dir('sparc' if dbd == 'database-testsuite' else DS), dbd))   # e220:CoSQL 自带 test-suite 只有原库(TS≡EX),同 20 库改用 SParC 扩充库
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
    sqls, v = run(not os.environ.get('NO_PRUNE'), not os.environ.get('NOFB'), 'all', True, not os.environ.get('NOR4PREF'), os.environ.get('ROUTE_SRC', 'local')); SQLS[which] = sqls   # e312:NO_PRUNE=1 去掉剪枝(用户 10-24 定);e329:NOFB=1 去空结果回退、NOR4PREF=1 去 R4 降级(四缓存留一均不降)
    res[which] = (official(sqls, os.environ.get('TAG', 'e115') + '_' + which), v)
    if which == 'X' and _DL[0]:
        json.dump({str(q): d for q, d in DLOG.items()}, open(_DL[0], 'w'), ensure_ascii=False); print(f'决策记录 {len(DLOG)} 轮 → {_DL[0]}')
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
