#!/usr/bin/env python3
"""e110 局部证据驱动的定向改选(dev 评测)。规则与门槛见 PREREG.md(运行前固定);
信号是否启用由训练集标定结果按预设门槛自动判定。"""
import json, os, re, sys, io, contextlib
import numpy as np
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
HERE = os.path.dirname(os.path.abspath(__file__))
TX = os.path.join(HERE, 'decision_taxonomy27.py')
src = open(TX, encoding='utf-8').read()
T = {'__name__': 'e110_tax', '__file__': TX}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:src.index('pairs, fail = [], []')], 'e110_tax', 'exec'), T)
import sqlglot
from sqlglot import exp
from t2sql import executor
G = T['g']
R, TS, P, OK, POS = T['R'], T['TS'], T['P'], T['OK'], G['POS']
clusters, rep, KEY, state, diff, prev_state = T['clusters'], T['rep'], T['KEY'], T['state'], T['diff'], T['prev_state']
usage, decisions, resolve, flat_and, ex_of = T['usage'], T['decisions'], G['resolve'], G['flat_and'], G['ex_of']
N = len(R)

# ---------------- 训练集标定 → 启用门槛 ----------------
C1 = json.load(open(os.path.join(HERE, 'train_calib.json'), encoding='utf-8'))
C2 = json.load(open(os.path.join(HERE, 'train_calib2.json'), encoding='utf-8'))
GP, GN, GN_CUE = 0.80, 30, 10
def pr(c, k):
    n = sum(c.values()); return (c.get(k, 0) / n if n else 0.0), n
NEG_CUES = {'not': r"\bnot\b", "n't": r"n't\b", 'never': r"\bnever\b", 'no': r"\bno\b", 'none': r"\bnone\b",
            'without': r"\bwithout\b", 'except': r"\bexcept\b", 'exclude': r"\bexclud(e|es|ed|ing)\b",
            'other than': r"\bother than\b", 'neither/nor': r"\b(neither|nor)\b"}
NEG_ON = [k for k in NEG_CUES if k in C1['neg'] and pr(C1['neg'][k], 'true')[0] >= GP and pr(C1['neg'][k], 'true')[1] >= GN_CUE]
ctx = {tuple(k): v for k, v in C1['neg_ctx']}
E1_INH_ON = {cls for cls in ('refine', 'anaphor', 'none', 'replace')
             if (False, True, cls) in ctx and pr(ctx[(False, True, cls)], 'true')[0] >= GP and pr(ctx[(False, True, cls)], 'true')[1] >= GN}
E1_NO_ON = all(pr(ctx[k], 'false')[0] >= GP and pr(ctx[k], 'false')[1] >= GN for k in ctx if k[0] is False and k[1] is False)
inh2 = {tuple(k): v for k, v in C2['inherit']}
E2_INH_ON = {cls for cls in ('refine', 'anaphor', 'also', 'only', 'none')
             if (cls, False) in inh2 and pr(inh2[(cls, False)], 'all')[0] >= GP and pr(inh2[(cls, False)], 'all')[1] >= GN}
_rt = inh2.get(('replace', True), {})
E2_DROP_ON = (sum(_rt.values()) >= GN and (_rt.get('none', 0) + _rt.get('partial', 0)) / max(sum(_rt.values()), 1) >= GP)
E3_STR_ON = pr(C2['ground'].get('含找不到的字符串', {}), 'true')[0] >= GP and pr(C2['ground'].get('含找不到的字符串', {}), 'true')[1] >= GN
E3_NUM_ON = pr(C2['ground'].get('含找不到的数值', {}), 'true')[0] >= GP and pr(C2['ground'].get('含找不到的数值', {}), 'true')[1] >= GN
A1_ON = {cls for cls, c in C2['containment'].items() if pr(c, 'true')[0] >= GP and pr(c, 'true')[1] >= GN}
CARD_PAT = {'how many(无 each/per)': None, '最高级单数(无 each/per/top N)': None}
A2_ON = {k for k, c in C2['cardinality'].items() if pr(c, 'true')[0] >= GP and pr(c, 'true')[1] >= GN}
print('=== 由训练集标定自动判定的启用信号 ===')
print(f'  E1 否定线索: {NEG_ON};否定继承类别: {sorted(E1_INH_ON)};期望无否定门: {E1_NO_ON}')
print(f'  E2 继承类别: {sorted(E2_INH_ON)};丢弃门: {E2_DROP_ON}')
print(f'  E3 找不到的字符串: {E3_STR_ON};找不到的数值: {E3_NUM_ON}')
print(f'  A1 包含类别: {sorted(A1_ON)};A2 基数线索: {sorted(A2_ON)}')

# ---------------- 信号实现(与标定脚本同一定义) ----------------
REPLACE = r"\b(what|how) about\b|\binstead\b"
REFINE_CORE = r"\b(of|among|from|within|for) (those|these|them|that one|the above)\b|\bwhich (one )?of (those|these|them)\b"
ALSO = r"\balso\b"; ONLY = r"\b(only|just)\b"
ANAPH = r"\b(it|its|they|them|their|theirs|those|these|ones|he|she|his|her)\b"
NUMW = {'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8',
        'nine': '9', 'ten': '10', 'twenty': '20', 'hundred': '100', 'single': '1', 'once': '1', 'twice': '2'}
SUP = r"\b(most|least|highest|lowest|largest|smallest|oldest|youngest|best|worst|maximum|minimum|longest|shortest|earliest|latest|fewest|greatest|biggest|cheapest|newest)\b"
PLURAL_TOP = r"\btop \d+\b|\btop (two|three|four|five|ten)\b|\b(two|three|four|five|ten) (most|least|highest|lowest)\b"
EACH = r"\b(each|every|per|for all|for different|by (each|their|the))\b"


def cue_class(q):
    q = q.lower()
    if re.search(REPLACE, q): return 'replace'
    if re.search(REFINE_CORE, q): return 'refine'
    if re.search(ALSO, q): return 'also'
    if re.search(ONLY, q): return 'only'
    if re.search(ANAPH, q): return 'anaphor'
    return 'none'


def norm_q(q):
    q = q.lower()
    for w, d in NUMW.items(): q = re.sub(rf'\b{w}\b', f'{w} {d}', q)
    return q


_PA = {}
def parse(sql, db):
    k = (db, sql)
    if k not in _PA:
        try: _PA[k] = resolve(sqlglot.parse_one(sql or '', read='sqlite'), db)
        except Exception: _PA[k] = None
    return _PA[k]


def atoms_of(ast):
    out = []
    if ast is None: return out
    for w in ast.find_all(exp.Where):
        for a in flat_and(w.this):
            if a.find(exp.Select) is not None: continue
            out.append((a.sql(), list(a.find_all(exp.Column)), list(a.find_all(exp.Literal))))
    return out


def neg_of(ast):
    if ast is None: return False
    return (any(not isinstance(n.this, exp.Is) for n in ast.find_all(exp.Not))
            or ast.find(exp.NEQ) is not None or ast.find(exp.Except) is not None)


DOM = {}
def domain(db, col):
    k = (db, col)
    if k not in DOM:
        tab, c = col.split('.', 1) if '.' in col else ('', col)
        vals = set()
        if tab and c:
            e = executor.run(f'SELECT DISTINCT "{c}" FROM "{tab}" LIMIT 5000', db)
            if e.status == 'ok': vals = {str(r[0]).lower().strip() for r in e.rows if r and r[0] is not None}
        DOM[k] = vals
    return DOM[k]


def q_replace(q, prev_ast, db):
    qn = norm_q(q); qnums = set(re.findall(r'\b\d+(?:\.\d+)?\b', qn))
    for s, cols, lits in atoms_of(prev_ast):
        if len(cols) != 1 or len(lits) != 1: continue
        col = f'{cols[0].table}.{cols[0].name}'; v = str(lits[0].this).lower().strip('%').strip()
        if lits[0].is_string:
            for u in domain(db, col):
                if len(u) >= 3 and u != v and re.search(rf'(?<![a-z0-9]){re.escape(u)}(?![a-z0-9])', qn): return True
        elif any(n != v for n in qnums): return True
    return False


DQ = defaultdict(dict)
for r in R: DQ[r['dialog_id']][r['turn_id']] = r['question']


def ungrounded(ast_atoms, only, qs, want_str, want_num):
    for s, cols, lits in ast_atoms:
        if s not in only: continue
        for l in lits:
            v = str(l.this).lower().strip('%').strip()
            if not v: continue
            if l.is_string and want_str and v not in qs: return True
            if (not l.is_string) and want_num and not re.search(rf'(?<![\d.]){re.escape(v)}(?![\d.])', qs): return True
    return False


# ---------------- 评测 ----------------
newpick = list(P); log = []; tiers = Counter()
for t in range(N):
    gcl = clusters(t)
    if len(gcl) < 2: tiers['第0级(无分歧)'] += 1; continue
    r = R[t]; db = r['db_id']; q = r['question']; ql = q.lower()
    order = sorted(gcl, key=KEY(gcl), reverse=True); j = rep(gcl[order[1]], t); w = P[t]
    wsql, jsql = r['cands'][w]['sql'], r['cands'][j]['sql']
    W, C = state(wsql, db), state(jsql, db)
    if W is None or C is None: tiers['解析失败'] += 1; continue
    L = diff(W, C, prev_state(t), q, r['turn_id'])
    dec, _ = decisions(W, C, L, usage(wsql, db), usage(jsql, db))
    tp = POS.get((r['dialog_id'], r['turn_id'] - 1))
    prev_sql = R[tp]['cands'][P[tp]]['sql'] if tp is not None else None
    cls = cue_class(q)
    wa, ja = parse(wsql, db), parse(jsql, db); pa = parse(prev_sql, db) if prev_sql else None
    votes = []; tier = None
    if '筛选范围' in dec:
        tier = '第1级'
        wneg, jneg, pneg = neg_of(wa), neg_of(ja), neg_of(pa)
        if wneg != jneg:
            qneg = any(re.search(NEG_CUES[k], ql) for k in NEG_ON)
            qneg_any = any(re.search(p_, ql) for p_ in NEG_CUES.values())
            if qneg or (pneg and cls in E1_INH_ON): votes.append(('E1否定', +1 if jneg else -1))
            elif E1_NO_ON and not qneg_any and not pneg: votes.append(('E1否定', +1 if not jneg else -1))
        if pa is not None:
            Pset = {s for s, _, _ in atoms_of(pa)}
            if Pset:
                iw = Pset & {s for s, _, _ in atoms_of(wa)}; ij = Pset & {s for s, _, _ in atoms_of(ja)}
                if iw != ij:
                    rp_ = q_replace(q, pa, db); wall, jall = iw == Pset, ij == Pset
                    if cls in E2_INH_ON and not rp_ and wall != jall:
                        votes.append(('E2继承', +1 if jall else -1))
                    elif cls == 'replace' and rp_ and E2_DROP_ON and wall != jall:
                        votes.append(('E2丢弃', +1 if not jall else -1))
        if E3_STR_ON or E3_NUM_ON:
            aw, aj = atoms_of(wa), atoms_of(ja)
            sw = {s for s, _, _ in aw} - {s for s, _, _ in aj}; sj = {s for s, _, _ in aj} - {s for s, _, _ in aw}
            qs = ' || '.join(norm_q(DQ[r['dialog_id']][k]) for k in sorted(DQ[r['dialog_id']]) if k <= r['turn_id'])
            uw = ungrounded(aw, sw, qs, E3_STR_ON, E3_NUM_ON); uj = ungrounded(aj, sj, qs, E3_STR_ON, E3_NUM_ON)
            if uw != uj: votes.append(('E3取值落地', +1 if uw else -1))
    if not votes and dec & {'输出目标', '筛选范围', '排序截断'}:
        tier = '第2级'
        if cls in A1_ON and prev_sql:
            sp = state(prev_sql, db); ep = ex_of(prev_sql, db); ew = ex_of(wsql, db); ej = ex_of(jsql, db)
            if sp is not None and W['proj'] == sp['proj'] == C['proj'] and ep and ep[0] and ew and ej:
                okw, okj = set(ew[0]) <= set(ep[0]), set(ej[0]) <= set(ep[0])
                if okw != okj: votes.append(('A1包含', +1 if okj else -1))
        ew, ej = ex_of(wsql, db), ex_of(jsql, db)
        if ew is not None and ej is not None:
            hit = (('how many(无 each/per)' in A2_ON and re.search(r'\bhow many\b', ql) and not re.search(EACH, ql)) or
                   ('最高级单数(无 each/per/top N)' in A2_ON and re.search(SUP, ql) and re.search(r'\b(which|what|who|whose)\b', ql)
                    and not re.search(PLURAL_TOP, ql) and not re.search(EACH, ql)))
            if hit:
                ow, oj = len(ew[0]) == 1, len(ej[0]) == 1
                if ow != oj: votes.append(('A2基数', +1 if oj else -1))
    if tier: tiers[tier + '(进入)'] += 1
    if votes: tiers[tier + '(有证据)'] += 1
    switch = bool(votes) and all(v == +1 for _, v in votes)
    if switch: newpick[t] = j
    log.append(dict(t=t, tier=tier, dec=sorted(dec), votes=votes, switch=switch,
                    w_ok=bool(TS[t][w]), j_ok=bool(TS[t][j])))

OK0 = np.array([TS[t][P[t]] for t in range(N)]); OK1 = np.array([TS[t][newpick[t]] for t in range(N)])
DLG = np.array([int(r['dialog_id']) for r in R])
def im(ok):
    d = defaultdict(list)
    for v, g_ in zip(ok, DLG): d[g_].append(v)
    return 100 * np.mean([all(v) for v in d.values()])
fix = int((OK1 & ~OK0).sum()); brk = int((~OK1 & OK0).sum())
print('\n=== 分级覆盖 ===')
for k, v in sorted(tiers.items()): print(f'  {k:<16}{v:>5}')
print('\n=== 每条证据:投票情况与在改选轮上的修好 / 改坏 ===')
ev = defaultdict(Counter)
for x in log:
    for name, v in x['votes']:
        ev[name]['投给次簇' if v > 0 else '投给胜出'] += 1
        if x['switch']:
            ev[name]['修好' if (x['j_ok'] and not x['w_ok']) else ('改坏' if (x['w_ok'] and not x['j_ok']) else '无影响')] += 1
        if v > 0 and not x['switch']: ev[name]['因冲突未改选'] += 1
    if x['votes'] and not x['switch']:
        for name, v in x['votes']:
            if v < 0: ev[name]['(投胜出时胜出确实对)' if x['w_ok'] and not x['j_ok'] else '(投胜出时胜出实际错)'] += (1 if not (x['w_ok'] == x['j_ok']) else 0)
for name, c in ev.items():
    print(f'  {name:<10} ' + '  '.join(f'{k} {v}' for k, v in c.items()))
q0, q1 = 100 * OK0.mean(), 100 * OK1.mean(); i0, i1 = im(OK0), im(OK1)
b = fix + brk; chi2 = (abs(fix - brk) - 1) ** 2 / b if b else 0.0
rng = np.random.default_rng(0); dl = np.unique(DLG); idx = {g_: np.where(DLG == g_)[0] for g_ in dl}; ds = []
for _ in range(2000):
    s_ = rng.choice(dl, len(dl)); ii = np.concatenate([idx[g_] for g_ in s_]); ds.append(100 * (OK1[ii].mean() - OK0[ii].mean()))
ds = np.array(ds)
sw = [x for x in log if x['switch']]
print('\n=== 端到端(全部 1203 轮)===')
print(f'  改选 {len(sw)} 轮:修好 {fix}(均来自失败轮)/ 改坏 {brk}(均来自成功轮)/ 无影响 {len(sw)-fix-brk}')
print(f'  QM-TS {q0:.2f} → {q1:.2f}({q1-q0:+.2f})   IM-TS {i0:.2f} → {i1:.2f}({i1-i0:+.2f})   McNemar χ²={chi2:.2f}')
print(f'  自助 95%CI [{np.percentile(ds,2.5):+.2f},{np.percentile(ds,97.5):+.2f}]  P(Δ>0)={100*(ds>0).mean():.1f}%')
gates = {'G1 净 ≥ +0.25pp': q1 - q0 >= 0.25, 'G2 改选精度 > 50%': (fix / b > 0.5) if b else False,
         'G3 IM 不降': i1 >= i0, 'G4 P(Δ>0) ≥ 90%': (ds > 0).mean() >= 0.90}
print('  门:', '  '.join(f'{k} {"PASS" if v else "FAIL"}' for k, v in gates.items()))
json.dump(dict(signals=dict(NEG_ON=NEG_ON, E1_INH_ON=sorted(E1_INH_ON), E1_NO_ON=E1_NO_ON, E2_INH_ON=sorted(E2_INH_ON),
                            E2_DROP_ON=E2_DROP_ON, E3_STR_ON=E3_STR_ON, E3_NUM_ON=E3_NUM_ON, A1_ON=sorted(A1_ON), A2_ON=sorted(A2_ON)),
               tiers=dict(tiers), evidence={k: dict(v) for k, v in ev.items()},
               result=dict(qm0=q0, qm1=q1, im0=i0, im1=i1, fix=fix, brk=brk, switched=len(sw), chi2=chi2,
                           ci=[float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], p_pos=float((ds > 0).mean()),
                           gates={k: bool(v) for k, v in gates.items()}),
               log=log), open(os.path.join(HERE, 'e110_evidence27.json'), 'w'), ensure_ascii=False, indent=1)
