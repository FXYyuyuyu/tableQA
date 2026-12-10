"""e273 部署栈选择逻辑的两划分复刻(与 e140 multiswap_det.py 的 select / stage2 / build 同逻辑,去掉 dev 专用缓存):
候选 = 8 链原始 SQL → R1 连接修复 + R2 取值修复(R2_PREC=1)→ R4 → 执行结果分簇 → 剪枝规则 → 选簇(票数,平票按槽号)→ 空结果回退 → 簇内选代表。
dev 可选路由通道(否定轮把槽 0 换成路由候选)。prepare() 结果缓存到 cache_<split>.json(含每个候选的判对)。"""
import json, os, re, sys, sqlite3
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
for p in ('src', 'src/experiments/e022_constraint_audit', 'src/experiments/e081_contrastive', 'src/experiments/e112_single_decision',
          'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error'):
    sys.path.insert(0, os.path.join(REPO, p))
os.environ['R2_PREC'] = '1'
_sv = sys.argv; sys.argv = ['repair.py']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from t2sql import executor
from repair import repair_join, repair_value, full_support, train_join_support
from audit import load_schema
sys.argv = _sv
import ev as E4
CH = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
      'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}
PRE = {'train': 'e247t5_', 'dev': 'e241_'}
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
DBP = lambda db: os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')


def rep(sql, db):
    if not sql: return ''
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    try:
        s1 = repair_join(sql, SCH[db], FS[db])[0] or sql
        return repair_value(s1, DBP(db))[0] or s1
    except Exception: return sql


def jtrain(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def jdev(a):
    from first_error import ts
    return bool(ts(a))


def _prep_one(a):
    s, db = a
    s1 = rep(s, db)
    s2, ch = E4.r4_repair(s1, db) if s1 else (s1, False)
    out = s2 if ch else s1
    if os.environ.get('UNCAST') == '1':                   # e325:去 CAST 包装(同 multiswap_det)
        sys.path.insert(0, os.path.join(REPO, 'src/experiments/e325_cosql_errors')); from uncast import uncast
        out = uncast(out)
    return (s, db), (out, bool(ch))


def prepare(split, route=None, runs=None, tag=None):
    """runs = 8 个运行目录名(缺省为现役池);tag 区分缓存。"""
    path = os.path.join(REPO, f'src/experiments/e273_select_train/cache_{split}{"_" + tag if tag else ""}.json')
    if os.path.exists(path): return json.load(open(path))
    runs = runs or [PRE[split] + c for c in CH[split]]
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))} for r in runs]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))
    RT = {}
    if route:
        for t in map(json.loads, open(os.path.join(REPO, route))): RT[(str(t['dialog_id']), t['turn_id'])] = t['pred_sql'] or ''
    raw = sorted({(T[i][k]['pred_sql'] or '', T[0][k]['db_id']) for i in range(8) for k in keys} | {(v, T[0][k]['db_id']) for k, v in RT.items() if k in T[0]})
    with ProcessPoolExecutor(20) as ex: P = dict(ex.map(_prep_one, raw, chunksize=16))
    turns = []
    for k in keys:
        t0 = T[0][k]; db = t0['db_id']
        cands = [dict(slot=i, raw=T[i][k]['pred_sql'] or '', sql=P[(T[i][k]['pred_sql'] or '', db)][0], r4=P[(T[i][k]['pred_sql'] or '', db)][1]) for i in range(8)]
        rt = None
        if k in RT: rt = dict(slot=0, raw=RT[k], sql=P[(RT[k], db)][0], r4=P[(RT[k], db)][1])
        turns.append(dict(did=k[0], tid=k[1], db=db, q=t0['question'], gold=t0['gold'], cands=cands, route=rt))
    jobs = sorted({(c['sql'], t['gold'], t['db']) for t in turns for c in t['cands'] + ([t['route']] if t['route'] else [])})
    with ProcessPoolExecutor(20) as ex: OK = dict(zip(jobs, ex.map(jtrain if split == 'train' else jdev, jobs, chunksize=16)))
    for t in turns:
        for c in t['cands'] + ([t['route']] if t['route'] else []): c['ok'] = bool(OK[(c['sql'], t['gold'], t['db'])])
    json.dump(turns, open(path, 'w'), ensure_ascii=False)
    return turns


# ---------- 部署栈选择(同 multiswap_det) ----------
_E = {}


def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        sig = ((tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), tuple(c.lower() for c in e.columns))) if e.status == 'ok' else None
        _E[k] = None if e.status != 'ok' else dict(sig=sig, cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[k]


SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
if os.environ.get('NOJ2') == '1': SIGN[2] = 0         # e326:簇内代表先验去掉"≥2 连接 +1"(同 multiswap_det)


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2), int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))), int(bool(re.search(r'\bas t\d\b', s)))], float)


_P = {}


def plan_rows(sql, db):
    k = (db, sql)
    if k not in _P:
        try:
            con = sqlite3.connect(f'file:{DBP(db)}?mode=ro', uri=True); _P[k] = [str(x[-1]).lower() for x in con.execute('EXPLAIN QUERY PLAN ' + sql).fetchall()]; con.close()
        except Exception: _P[k] = None
    return _P[k]


def K_p4(sql, db):
    rs = plan_rows(sql, db)
    seq = tuple(m.group(1) for x in (rs or []) for m in [re.search(r'\b(?:scan|search)\s+(?:table\s+)?([a-z_][a-z0-9_]*)', x)] if m)
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    wh = ((len(re.findall(r'\band\b|\bor\b', m.group(1))) + 1, tuple(sorted(set(re.findall(r'(>=|<=|!=|<>|=|>|<|\blike\b|\bin\b|\bbetween\b|\bnot\b)', m.group(1))))))
          if m else (0, ()))
    return (seq, wh)


RULES = json.load(open(os.path.join(REPO, 'src/experiments/e081_contrastive/_train_rules.json')))
_ns = {}
_src = open(os.path.join(REPO, 'src/experiments/e081_contrastive/rule_search2.py')).read().split('# ---------- train ----------')[0]
_cwd = os.getcwd(); os.chdir(REPO); exec(_src, _ns); os.chdir(_cwd)
cue_vec, prop_vec, CN, PROPN = _ns['cue_vec'], _ns['prop_vec'], list(_ns['CUES']), _ns['PROPN']


def props(sql, db):
    e = exq(sql, db)
    return prop_vec(sql, db, e['n'] if e else 0, e['ncol'] if e else 0, e is not None)


def hit(q, sql, db, rules=None):
    cv = cue_vec(q); pv = props(sql, db)
    def g(vec, names, name):
        inv = name.endswith('(无)'); nm = name[:-3] if inv else name
        v = vec[names.index(nm)]; return (not v) if inv else v
    for p, n, cn, p1, p2 in (RULES if rules is None else rules):
        if (cn == '<any>' or g(cv, CN, cn)) and g(pv, PROPN, p1) and (p2 is None or g(pv, PROPN, p2)): return True
    return False


IXP = int(os.environ.get('IXPREF') == '1')               # e326:簇内次键 = 用 INTERSECT 者优先(仅 UGROUND 时生效)
UGROUND = os.environ.get('UGROUND') == '1'               # e326:簇内代表先按"无依据字面值数"少者(依据 = 本段至今问句;t['ctx'] 由 set_ctx 写入)
if UGROUND:
    sys.path.insert(0, os.path.join(REPO, 'src/experiments/e326_cosql_train_mirror')); import ground_core as _GC


def set_ctx(T):
    for t, c in zip(T, _GC.contexts(T, lambda r: r['did'], lambda r: r['tid'], lambda r: r['q'])): t['ctx'] = c
    return T


def stage2(cands, db, rep_mode='form', ctx=None):
    un = [c for c in cands if not c['r4']] if os.environ.get('NOR4PREF') != '1' else []   # e329:NOR4PREF=1 去 R4 降级
    if un: cands = un
    if len(cands) < 2: return cands[0]
    cc = Counter(exq(c['sql'], db)['cols'] for c in cands if exq(c['sql'], db))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        cands = [c for c in cands if exq(c['sql'], db) and exq(c['sql'], db)['cols'] == t] or cands
    if rep_mode == 'form':
        if UGROUND and ctx is not None: return max(cands, key=lambda c: (-_GC.UG(c['sql'], ctx)[0], IXP * _GC.ix(c['sql']), float(SIGN @ form(c['sql'])), -c['slot']))
        return max(cands, key=lambda c: (float(SIGN @ form(c['sql'])), -c['slot']))
    if rep_mode == 'slot': return min(cands, key=lambda c: c['slot'])
    if callable(rep_mode): return rep_mode(cands, db)
    raise ValueError(rep_mode)


def select(t, prune=True, fb=True, rep_mode='form', rules=None, cluster_key=None, use_route=True, info=None):
    """返回所选候选 dict;info(可选 dict)记录分簇 / 剪枝 / 胜簇等。cluster_key(t, groups, cands) 可替换"按票数选簇"。"""
    db = t['db']; cands = [dict(c) for c in t['cands']]
    if use_route and t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
    g = defaultdict(list)
    for j, c in enumerate(cands):
        e = exq(c['sql'], db)
        if e is not None: g[e['sig']].append(j)
    if info is not None: info.update(groups={i: v for i, v in enumerate(g.values())}, sigs=list(g), pruned=[])
    if not g: return cands[0]
    if prune and len(g) >= 2:
        H = {j: hit(t['q'], cands[j]['sql'], db, rules) for j in range(len(cands))}
        surv = [s for s in g if not all(H[j] for j in g[s])]
        if info is not None and surv: info['pruned'] = [list(g).index(s) for s in g if s not in surv]
        if surv: g = {s: g[s] for s in surv}
    key = cluster_key or (lambda s: (len(g[s]), -min(cands[j]['slot'] for j in g[s])))
    s_ = max(g, key=key if cluster_key is None else (lambda s: cluster_key(t, g, cands, s))); mem = g[s_]
    if info is not None: info['win'] = info['sigs'].index(s_)
    if fb and s_[0] == ():
        h = defaultdict(list)
        for j, c in enumerate(cands):
            e = exq(c['sql'], db)
            if e is not None: h[(e['sig'], K_p4(c['sql'], db))].append(j)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), -min(cands[j]['slot'] for j in h[s])))]
        if info is not None: info['fb'] = True
    return stage2([cands[j] for j in mem], db, rep_mode, t.get('ctx'))
