#!/usr/bin/env python3
"""e081 step 17: is there ANY training-free, intent-independent observable that separates the
correct candidate from a wrong one?

Metric: WITHIN-TURN PAIRWISE AUC. For every turn, every (correct, wrong) candidate pair contributes
1 if signal(correct) > signal(wrong), 0.5 on a tie, 0 otherwise. 0.500 = the signal carries no
information about which candidate is right. This is intent-independent (never looks at gold at
inference) and immune to the base-rate trap that killed the failure-set analysis, because both
classes come from the SAME turn.

Signals span every layer the user named: legality, executability, schema validity, projection,
structure, question-SQL semantic alignment, history coherence - plus the model's own generation
traces (think length, latency) and cross-candidate agreement.
"""
import json, os, re, sys, math
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
RUNS = {'e055_retr_k6': 0, 'e054_retrieval': 1, 'e056_retr_k8': 2, 'e057_retr_embed': 3,
        'e005_full_qwen': 4, 'e007_mult_qwen': 5, 'e020_think_iso_retrieval': 6,
        'e043_nlonly_clean': 7}
SCH = load_schema('sparc')
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r

# ---- join generation metadata from the raw traces ----
META = defaultdict(dict)
for run, idx in RUNS.items():
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if not l.strip(): continue
        t = json.loads(l)
        k = (str(t['dialog_id']), t['turn_id'])
        resp = t.get('response') or ''
        th = re.search(r'(?s)<think>(.*?)</think>', resp)
        META[k][idx] = {'think_len': len(th.group(1)) if th else 0,
                        'resp_len': len(resp), 'latency': t.get('latency_s') or 0.0,
                        'st': t.get('sql_state') or {}}

STOP = set('the a an of in on for to is are what show me list all and or which how many with by '
           'that this these those do does did'.split())
def qtok(s): return {w for w in re.findall(r'[a-z]+', (s or '').lower()) if w not in STOP and len(w) > 2}


def ids_of(sql):
    s = (sql or '').lower()
    kw = set('select from where join on group by order limit having as and or not in like count sum '
             'avg min max distinct asc desc between is null left inner outer union intersect except '
             't1 t2 t3 t4 t5'.split())
    out = set()
    for i in set(re.findall(r'[a-z_][a-z0-9_]*', s)) - kw:
        out.add(i); out |= {p for p in i.split('_') if len(p) > 2}
    return out


_ec = {}
def rowset(sql, db):
    k = (db, sql)
    if k not in _ec:
        ex = executor.run(sql or '', db)
        _ec[k] = frozenset(ex.rows) if ex.status == 'ok' else None
    return _ec[k]


def schema_ok(sql, db):
    """(tables all exist, columns all exist, every JOIN ON pair is a real FK, type-consistent lits)"""
    sc = SCH.get(db, {}); tabcols = sc.get('tab_cols', {}); tables = sc.get('tables', set())
    fks = sc.get('fk', set()); ctypes = sc.get('col_types', {})
    allcols = set()
    for v in tabcols.values(): allcols |= set(v)
    s = (sql or '').lower()
    used_t = set(re.findall(r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)', s))
    t_ok = used_t.issubset(tables) if used_t else False
    refs = set(re.findall(r'\b([a-z_][a-z0-9_]*)\s*\.\s*([a-z_][a-z0-9_]*)', s))
    plain = set(re.findall(r'\b([a-z_][a-z0-9_]*)\s*(?:=|>=|<=|>|<|like|\bin\b)', s))
    cand_c = {c for _, c in refs} | {c for c in plain if c not in tables and not c.isdigit()}
    alias = set(re.findall(r'\bas\s+(t\d)\b', s))
    c_ok = all(c in allcols or c in tables or c in alias for c in cand_c) if cand_c else True
    # join conditions: every ON a.b = c.d should be an FK pair
    ons = re.findall(r'\bon\s+([a-z_][a-z0-9_]*)\s*\.\s*([a-z_][a-z0-9_]*)\s*=\s*'
                     r'([a-z_][a-z0-9_]*)\s*\.\s*([a-z_][a-z0-9_]*)', s)
    a2t = dict(re.findall(r'\b([a-z_][a-z0-9_]*)\s+as\s+(t\d)\b', s))
    t2a = {v: k for k, v in a2t.items()}
    jok = 1.0
    if ons:
        good = 0
        for t1, c1, t2, c2 in ons:
            x = (t2a.get(t1, t1), c1); y = (t2a.get(t2, t2), c2)
            if (x, y) in fks or (y, x) in fks: good += 1
        jok = good / len(ons)
    # literal type consistency: 'text' compared to a numeric-only column is wrong
    lits = re.findall(r"\b([a-z_][a-z0-9_]*)\s*=\s*'([^']*)'", s)
    tok_ = 1.0
    if lits:
        good = sum(1 for c, _ in lits if 'text' in ctypes.get(c, {'text'}))
        tok_ = good / len(lits)
    return t_ok, c_ok, jok, tok_


def form(sql):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').strip().lower()) + ' '
    m = re.search(r' select (.*?) from ', s)
    proj = m.group(1) if m else ''
    tabs = re.findall(r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)', s)
    body = re.sub(r' select .*? from ', ' ', s)
    return dict(L=len(s), njoin=s.count(' join '), nest=s.count('select') - 1,
                star=int('*' in proj), ncol=len(proj.split(',')) if proj else 0,
                agg=int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                grp=int(bool(re.search(r'\bgroup by\b', s))),
                ordb=int(bool(re.search(r'\border by\b', s))),
                lim=int(bool(re.search(r'\blimit\b', s))),
                dist=int('distinct' in s),
                whr=int(bool(re.search(r'\bwhere\b', s))),
                ncond=len(re.findall(r'\b(and|or)\b', s)),
                nlit=len(re.findall(r"'[^']*'", s)),
                ntab=len(set(tabs)),
                unused=sum(1 for t in set(tabs) if t not in proj and body.count(t) <= 1))


SIG = {}
def sig(name, fn): SIG[name] = fn

# --- 合法性 / 可执行性 / schema ---
sig('执行成功', lambda c: float(c['status'] == 'ok'))
sig('结果非空', lambda c: float(c['n_rows'] > 0))
sig('schema表合法', lambda c: float(c['_sok'][0]))
sig('join全走外键', lambda c: c['_sok'][2])
sig('字面量类型匹配', lambda c: c['_sok'][3])
sig('schema列合法', lambda c: float(c['_sok'][1]))
sig('无冗余表', lambda c: -float(c['_f']['unused']))
sig('被R1/R2修复过', lambda c: -float(c['repaired']))
# --- 执行结果形状 ---
sig('返回行数', lambda c: float(c['n_rows']))
sig('返回行数(负)', lambda c: -float(c['n_rows']))
sig('返回列数', lambda c: float(c['n_cols']))
sig('行数=1', lambda c: float(c['n_rows'] == 1))
# --- 结构复杂度 ---
sig('SQL长度', lambda c: float(c['_f']['L']))
sig('SQL长度(负)', lambda c: -float(c['_f']['L']))
sig('join数', lambda c: float(c['_f']['njoin']))
sig('子查询数(负)', lambda c: -float(c['_f']['nest']))
sig('表数', lambda c: float(c['_f']['ntab']))
sig('条件数', lambda c: float(c['_f']['ncond']))
sig('字面量数', lambda c: float(c['_f']['nlit']))
# --- 投影 ---
sig('SELECT *', lambda c: float(c['_f']['star']))
sig('投影列数(负)', lambda c: -float(c['_f']['ncol']))
sig('DISTINCT', lambda c: float(c['_f']['dist']))
# --- 问句-SQL 语义对齐 ---
sig('问句词覆盖率', lambda c: c['_qcov'])
sig('SQL中无关标识符', lambda c: -c['_qextra'])
sig('字面量出现在问句中', lambda c: c['_litq'])
# --- 历史连贯 ---
sig('与前轮SQL标识符重叠', lambda c: c['_hov'])
sig('结果⊆前轮结果', lambda c: c['_sub'])
sig('结果=前轮结果(负)', lambda c: -c['_eq'])
# --- 模型自身生成痕迹 ---
sig('think长度', lambda c: float(c['_m'].get('think_len', 0)))
sig('think长度(负)', lambda c: -float(c['_m'].get('think_len', 0)))
sig('response长度(负)', lambda c: -float(c['_m'].get('resp_len', 0)))
sig('生成延时(负)', lambda c: -float(c['_m'].get('latency', 0)))
# --- 跨候选一致性(当前规则用的就是这个) ---
sig('★同签名候选数(现规则)', lambda c: float(c['_mates']))
sig('★同SQL候选数', lambda c: float(c['_same_sql']))
sig('候选优先序(现规则平局)', lambda c: -float(c['_idx']))

acc = {k: [0.0, 0] for k in SIG}
hard = Counter(); npair = 0
for r in R:
    db = r['db_id']; k = (r['dialog_id'], r['turn_id'])
    p = by[r['dialog_id']].get(r['turn_id'] - 1)
    prev_sql = ''; prev_rows = None
    if p:
        g = defaultdict(list)
        for i, c in enumerate(p['cands']):
            if c['sig'] is not None: g[c['sig']].append(i)
        pi = min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0
        prev_sql = p['cands'][pi]['sql']; prev_rows = rowset(prev_sql, db)
    qt = qtok(r['question'])
    sigcnt = Counter(c['sig'] for c in r['cands'] if c['sig'] is not None)
    sqlcnt = Counter((c['sql'] or '').strip().lower() for c in r['cands'] if c['sql'])
    pid = ids_of(prev_sql)
    for i, c in enumerate(r['cands']):
        c['_f'] = form(c['sql']); c['_sok'] = schema_ok(c['sql'], db); c['_idx'] = i
        c['_m'] = META.get(k, {}).get(i, {})
        cid = ids_of(c['sql'])
        c['_qcov'] = len(qt & cid) / max(len(qt), 1)
        c['_qextra'] = len(cid - qt) / max(len(cid), 1)
        lits = [x.strip("'").lower() for x in re.findall(r"'[^']*'", (c['sql'] or '').lower())]
        c['_litq'] = (sum(1 for x in lits if x and x in (r['question'] or '').lower()) / len(lits)) if lits else 0.5
        c['_hov'] = len(pid & cid) / max(len(cid), 1) if pid else 0.0
        rs = rowset(c['sql'], db)
        c['_sub'] = float(bool(prev_rows is not None and rs is not None and rs and rs <= prev_rows))
        c['_eq'] = float(bool(prev_rows is not None and rs is not None and rs == prev_rows))
        c['_mates'] = sigcnt.get(c['sig'], 0) if c['sig'] is not None else 0
        c['_same_sql'] = sqlcnt.get((c['sql'] or '').strip().lower(), 0)
    good = [c for c in r['cands'] if c['ts']]
    bad = [c for c in r['cands'] if not c['ts'] and c['sql']]
    for a in good:
        for b in bad:
            npair += 1
            hard['两者都执行成功'] += (a['status'] == 'ok' and b['status'] == 'ok')
            hard['两者都非空'] += (a['n_rows'] > 0 and b['n_rows'] > 0)
            hard['两者表都存在'] += (a['_sok'][0] and b['_sok'][0])
            hard['两者列都存在'] += (a['_sok'][1] and b['_sok'][1])
            hard['两者join全走FK'] += (a['_sok'][2] == 1.0 and b['_sok'][2] == 1.0)
            hard['两者字面量类型都对'] += (a['_sok'][3] == 1.0 and b['_sok'][3] == 1.0)
            hard['两者SQL不同'] += ((a['sql'] or '').strip().lower() != (b['sql'] or '').strip().lower())
            for nm, fn in SIG.items():
                va, vb = fn(a), fn(b)
                acc[nm][0] += 1.0 if va > vb else (0.5 if va == vb else 0.0)
                acc[nm][1] += 1

print(f'=== 同一轮内 (正确, 错误) 候选配对: {npair} 对 ===')
for kk, v in hard.items():
    print(f'  {kk:18s} {v:6d} / {npair}  = {100*v/npair:.1f}%')
print(f'\n=== 各信号的轮内配对 AUC(0.500 = 零信息)===')
print(f'  {"信号":26s} {"AUC":>7s} {"|偏离|":>8s}')
rows = sorted(((v[0]/v[1], nm) for nm, v in acc.items()), key=lambda x: -abs(x[0]-0.5))
for a, nm in rows:
    star = ' ***' if abs(a-0.5) > 0.05 else (' *' if abs(a-0.5) > 0.02 else '')
    print(f'  {nm:26s} {a:7.3f} {abs(a-0.5):8.3f}{star}')


# ================= 组合上限:所有信号一起,能否超过"一致性"单独的 AUC =================
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold
FEATS = [nm for nm in SIG if not nm.endswith('(负)')]
AGREE = ['★同签名候选数(现规则)', '★同SQL候选数']
X, Y, G, KEY = [], [], [], []
for r in R:
    for i, c in enumerate(r['cands']):
        X.append([SIG[nm](c) for nm in FEATS]); Y.append(int(c['ts']))
        G.append(r['dialog_id']); KEY.append((r['dialog_id'], r['turn_id'], i, bool(c['sql'])))
X = np.array(X, float); Y = np.array(Y); G = np.array(G)


def cv_scores(cols):
    sc = np.zeros(len(X)); Xs = X[:, cols]
    for tr, te in GroupKFold(n_splits=5).split(Xs, Y, groups=G):
        m = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.06,
                                       subsample=0.9, random_state=0).fit(Xs[tr], Y[tr])
        sc[te] = m.predict_proba(Xs[te])[:, 1]
    return sc


def pair_auc(sc):
    idx = defaultdict(list)
    for j, (d, t, i, has) in enumerate(KEY): idx[(d, t)].append((j, i, has))
    tot = hit = 0.0
    for k, lst in idx.items():
        gd = [j for j, i, h in lst if Y[j] == 1]
        bd = [j for j, i, h in lst if Y[j] == 0 and h]
        for a in gd:
            for b in bd:
                tot += 1; hit += 1.0 if sc[a] > sc[b] else (0.5 if sc[a] == sc[b] else 0.0)
    return hit / max(tot, 1)


ag = [FEATS.index(a) for a in AGREE]
non = [j for j in range(len(FEATS)) if j not in ag]
print('\n=== 组合模型的轮内配对 AUC(逐对话 5 折 CV)===')
print(f'  仅"一致性"两个特征          {pair_auc(cv_scores(ag)):.3f}')
print(f'  仅"非一致性"全部其他特征      {pair_auc(cv_scores(non)):.3f}')
print(f'  全部特征                  {pair_auc(cv_scores(list(range(len(FEATS))))):.3f}')
print(f'  (单信号最强 = 同签名候选数 0.725)')

# ================= AUC 0.764 换算成 QM-TS =================
def qm_ts(sc):
    idx = defaultdict(list)
    for j, (d, t, i, has) in enumerate(KEY): idx[(d, t)].append((j, i))
    ok = 0
    for (d, t), lst in idx.items():
        best = max(lst, key=lambda x: (sc[x[0]], -x[1]))[1]
        ok += by[d][t]['cands'][best]['ts']
    return 100 * ok / len(R)


naive_ok = 0
for r in R:
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    p = min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0
    naive_ok += r['cands'][p]['ts']
print(f'\n=== 换算成实际指标 ===')
print(f'  朴素最大簇规则(现部署)            QM-TS {100*naive_ok/len(R):.2f}   (AUC 未定义,规则非打分)')
for nm, cols in [('仅一致性特征', ag), ('仅非一致性特征', non), ('全部特征', list(range(len(FEATS))))]:
    s_ = cv_scores(cols)
    print(f'  {nm:22s} AUC {pair_auc(s_):.3f}   QM-TS {qm_ts(s_):.2f}')
print(f'  oracle(完美排序, AUC=1.0)        QM-TS {100*sum(r["oracle_ok"] for r in R)/len(R):.2f}')
