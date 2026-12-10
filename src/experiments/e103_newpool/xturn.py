#!/usr/bin/env python3
"""跨轮结果关系一致性 —— 选择端的确定性新证据(纯执行,零模型成本)。

第 t 轮有三个确定性输入:
  R_{t-1}:上一轮**被接受**的 SQL 在库上的执行结果(锚结果;因果口径 —— 由同一选择规则在 t-1 选出)
  q_t    :当前问句
  τ      :追问类型,7 类 REFINE / PROJECT / AGGREGATE / SORT / COMPARE / SET / SCRATCH
为每类定义预期结果关系 E(τ);对每个候选执行得 R_t(c),做行元组集合运算 → +1 一致 / −1 违背 / 0 无证据:
  REFINE    加条件:R_t ⊆ R_{t-1};**空结果 = 子集,记一致**(合法证据,不是失败);
            "what about / how about / instead"类是**换**条件而非加条件,不设约束
  SORT      排序/取极值:R_t ⊆ R_{t-1} 且非空
  PROJECT   问前一结果的属性:|去重 R_t| ≤ |去重 R_{t-1}| 且非空
  AGGREGATE 无 each/per 时应为单行;"how many"且单列时,值 = |R_{t-1}|(或去重后)记一致
  COMPARE / SET / SCRATCH:不设约束
列对齐:先按列名(去表前缀、小写)取交集投影;无同名列但列数相同则按位置;否则无证据。
NULL:执行器把 NULL 规范为空串,两侧同样处理,集合运算下 NULL 与 NULL 视为相等。

规则成立率只在**训练集 gold 相邻两轮**上校准(140 库,与 dev 20 库交集 0),**零 dev 标注**;
dev gold 上的成立率仅作对照展示,不参与任何决策。
τ 两种来源:确定性规则分类器 / 各路线自报 OPERATION 的多数票(已生成,零额外成本)。
"""
import io, contextlib, json, os, re, sys
import numpy as np
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, HERE)
from mtsql.common import bootstrap_paths
bootstrap_paths()
from t2sql import executor
from mtsql.data.loader import load_dialogues
with contextlib.redirect_stdout(io.StringIO()):
    from diagnose import load

POOLS = {
    '新池(重组 6 条)': (f'{HERE}/cache27.jsonl',
                   ['r1_labelled_lexical_27b', 'r2_skeleton_semantic_27b', 'r3_plan_state_27b',
                    'r4_blueprint_iso_27b', 'r5_execfeedback_27b', 'r6_nothink_nlonly_27b']),
    '旧池(原 6 条)': (f'{HERE}/cache27_old.jsonl',
                  ['r1_labelled_lexical_27b', 'e057_retr_embed_27b', 'e005_full_qwen_27b',
                   'e007_mult_qwen_27b', 'e020_think_iso_retrieval_27b', 'e043_nlonly_27b']),
}
CLASSES = ['REFINE', 'PROJECT', 'AGGREGATE', 'SORT', 'COMPARE', 'SET', 'SCRATCH']
_E = {}


def _nc(c):
    c = str(c).strip().strip('"`[]').lower()
    if '(' not in c:
        c = c.split('.')[-1]
    return re.sub(r'\s+', '', c)


def res(sql, db):
    if not sql:
        return None
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql, db)
        _E[k] = None if e.status != 'ok' else ([_nc(c) for c in e.columns], [tuple(r) for r in e.rows])
    return _E[k]


_BACK = re.compile(r"\b(these|those|them|they|their|its|it|the above|the ones?|there|same|such|that one|which ones?)\b")


def tau7(q):
    s = ' ' + re.sub(r'\s+', ' ', (q or '').lower()) + ' '
    back = bool(_BACK.search(s))
    if re.search(r'\bhow many\b|\bnumber of\b|\bcount\b|\btotal number\b|\baverage\b|\bsum\b|\btotal\b', s):
        return 'AGGREGATE'
    if re.search(r'\border(ed)? (them |it )?by\b|\bsort(ed)?\b|\bhighest\b|\blowest\b|\bmost\b|\bleast\b|'
                 r'\bmaximum\b|\bminimum\b|\btop\b|\blargest\b|\bsmallest\b|\bascending\b|\bdescending\b|\balphabetical', s):
        return 'SORT'
    if re.search(r'\balso\b|\bas well\b|\bin addition\b|\btoo\b|\bother than\b|\bexcept\b|\bnot (in|one of)\b|'
                 r'\bboth\b|\beither\b', s):
        return 'SET'
    if re.search(r'\b(more|less|greater|fewer|higher|lower|larger|smaller|bigger|older|younger|longer|shorter|'
                 r'earlier|later) than\b|\bcompare', s):
        return 'COMPARE'
    if not back:
        return 'SCRATCH'
    if re.search(r"\b(only|among|which (is|are|was|were|has|have|had|one|ones|of)|who (is|are|was|were|has|have|had)|"
                 r"that (is|are|was|were|has|have|had)|whose|with|without|where|named|called|in the|from the|at the|"
                 r"before|after|between|equal|over|under|what about|how about|instead)\b", s):
        return 'REFINE'
    return 'PROJECT'


_CNT = re.compile(r'\bhow many\b|\bnumber of\b|\bcount\b|\btotal number\b')
_PER = re.compile(r'\beach\b|\bper\b|\bevery\b|\bfor all\b|\bgroup')
_REPL = re.compile(r'\bwhat about\b|\bhow about\b|\binstead\b|\brather\b')


def align(prev, cur):
    pc, prow = prev
    cc, crow = cur
    common = [x for x in dict.fromkeys(cc) if x in pc and x != '*']
    if common:
        pi = [pc.index(x) for x in common]; ci = [cc.index(x) for x in common]
        return {tuple(r[i] for i in pi) for r in prow}, {tuple(r[i] for i in ci) for r in crow}
    if len(pc) == len(cc):
        return set(prow), set(crow)
    return None


def rel(prev, cur, tau, q):
    """+1 一致 / −1 违背 / 0 无证据。"""
    if prev is None or cur is None:
        return 0
    s = (q or '').lower()
    pc, prow = prev
    cc, crow = cur
    if tau == 'REFINE':
        if _REPL.search(s):
            return 0
        if not crow:
            return 1                              # 加条件后为空 = 空集是任何集合的子集
        a = align(prev, cur)
        return 0 if a is None else (1 if a[1] <= a[0] else -1)
    if tau == 'SORT':
        if not prow:
            return 0
        if not crow:
            return -1
        a = align(prev, cur)
        return 0 if a is None else (1 if a[1] <= a[0] else -1)
    if tau == 'PROJECT':
        if not prow:
            return 0
        if not crow:
            return -1
        return 1 if len(set(crow)) <= len(set(prow)) else -1
    if tau == 'AGGREGATE':
        if _PER.search(s):
            return 0
        if len(crow) != 1:
            return -1
        if _CNT.search(s) and len(cc) == 1 and prow:
            try:
                v = float(crow[0][0])
            except Exception:
                return 0
            return 1 if v in (float(len(prow)), float(len(set(prow)))) else 0
        return 0
    return 0


_OPR = re.compile(r'(?im)^\s*\**\s*OPERATION\s*\**\s*:\s*\**\s*([A-Za-z]+)')


def tau_llm_map(runs):
    votes = defaultdict(Counter)
    for run in runs:
        for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
            if not l.strip():
                continue
            t = json.loads(l)
            m = _OPR.search(t.get('response') or '')
            if m and m.group(1).upper() in CLASSES:
                votes[(str(t['dialog_id']), t['turn_id'])][m.group(1).upper()] += 1
    return {k: c.most_common(1)[0][0] for k, c in votes.items()}


def calibrate(split):
    tab = defaultdict(Counter)
    for d in load_dialogues('sparc', split):
        db, it = d['database_id'], d['interaction']
        for j in range(1, len(it)):
            q = it[j]['utterance']; tau = tau7(q)
            tab[tau][rel(res(it[j - 1]['query'], db), res(it[j]['query'], db), tau, q)] += 1
    return tab


def hold(c):
    return c[1] / max(c[1] + c[-1], 1)


def im_of(ok, DLG):
    byd = defaultdict(list)
    for v, g in zip(ok, DLG):
        byd[g].append(v)
    return 100 * float(np.mean([all(v) for v in byd.values()]))


def ci(ok, base, DLG, n=2000):
    d = ok.astype(int) - base.astype(int)
    byd = defaultdict(list)
    for v, g in zip(d, DLG):
        byd[g].append(v)
    uq = sorted(byd); rng = np.random.RandomState(0); o = []
    for _ in range(n):
        s = rng.choice(uq, len(uq), replace=True)
        o.append(100 * sum(sum(byd[x]) for x in s) / max(sum(len(byd[x]) for x in s), 1))
    o = np.array(o)
    return np.percentile(o, 2.5), np.percentile(o, 97.5), 100 * (o > 0).mean()


# ================= 1. 规则校准(训练集 gold,零 dev 标注)=================
print('规则校准:执行训练集 gold 相邻两轮 …', flush=True)
TR = calibrate('train')
DV = calibrate('dev')
print(f'\n{"τ":<10}{"训练占比":>9}{"有证据率":>9}{"训练成立率":>10}{"│dev成立率(仅对照)":>18}')
ntr = sum(sum(c.values()) for c in TR.values())
for tau in CLASSES:
    c, d = TR[tau], DV[tau]
    tot = sum(c.values())
    ev = c[1] + c[-1]
    print(f'{tau:<10}{100*tot/max(ntr,1):8.1f}%{100*ev/max(tot,1):8.1f}%{100*hold(c):9.1f}%'
          f'{100*hold(d):17.1f}%' if ev else f'{tau:<10}{100*tot/max(ntr,1):8.1f}%{"—":>9}{"—":>10}{"—":>18}')
HP = {t for t in CLASSES if (TR[t][1] + TR[t][-1]) >= 50 and hold(TR[t]) >= 0.9}
ALLS = {t for t in CLASSES if (TR[t][1] + TR[t][-1]) > 0}
print(f'高成立率类(训练成立率 ≥90% 且有证据 ≥50 例,阈值事先固定):{sorted(HP)}')

OUT = {'train_hold': {t: hold(TR[t]) for t in CLASSES}, 'HP': sorted(HP), 'pools': {}}


# ================= 2. 逐池:判别力 + 端到端 =================
def run_pool(pname):
    cache, runs = POOLS[pname]
    NAMES, SIG, COL, FRM, TXT, TS, DLG = load(cache, sig_from_cache=False)
    R = [json.loads(l) for l in open(cache, encoding='utf-8')]
    NT, NC = TS.shape
    TL = tau_llm_map(runs)
    RES = [[res(c['sql'], r['db_id']) if c['cols'] is not None else None for c in r['cands']] for r in R]
    dl = defaultdict(list)
    for t, r in enumerate(R):
        dl[int(r['dialog_id'])].append((r['turn_id'], t))
    order = [[t for _, t in sorted(v)] for _, v in sorted(dl.items())]

    def clusters(t):
        g = defaultdict(list)
        for i, s in enumerate(SIG[t]):
            if s is not None:
                g[s].append(i)
        return g

    def rep_pick(t, mem):
        if len(mem) < 2:
            return min(mem)
        lv = [i for i in mem if COL[t][i] is not None]
        if len(lv) >= 2:
            cc = Counter(COL[t][i] for i in lv)
            top = max(cc.items(), key=lambda kv: kv[1])[0]
            lv = [i for i in lv if COL[t][i] == top] or mem
        else:
            lv = mem
        return max(lv, key=lambda i: (FRM[t][i], -i))

    def simulate(variant, tau_src='rule', anchor_mode='causal'):
        sel = np.zeros(NT, int); fired = 0
        for turns in order:
            anchor = None
            for t in turns:
                g = clusters(t)
                r = R[t]
                if g:
                    q = r['question']
                    tau = tau7(q) if tau_src == 'rule' else TL.get((r['dialog_id'], r['turn_id']), 'SCRATCH')
                    reps = {s: rep_pick(t, g[s]) for s in g}
                    cons = {s: (rel(anchor, RES[t][reps[s]], tau, q) if r['turn_id'] > 0 else 0) for s in g}
                    sb = variant(g, cons, tau)
                    base_b = max(g, key=lambda s: (len(g[s]), -min(g[s])))
                    fired += (sb != base_b)
                    sel[t] = reps[sb]
                if anchor_mode == 'causal':
                    anchor = RES[t][sel[t]] if SIG[t][sel[t]] is not None else None
                else:
                    anchor = res(r['gold'], r['db_id'])
        return np.array([TS[t][sel[t]] for t in range(NT)], bool), fired, sel

    V_base = lambda g, cons, tau: max(g, key=lambda s: (len(g[s]), -min(g[s])))

    def V_filter(scope):
        def f(g, cons, tau):
            cand = list(g)
            if tau in scope and any(cons[s] >= 0 for s in cand) and any(cons[s] < 0 for s in cand):
                cand = [s for s in cand if cons[s] >= 0]
            return max(cand, key=lambda s: (len(g[s]), -min(g[s])))
        return f

    def V_tie(scope):
        return lambda g, cons, tau: max(g, key=lambda s: (len(g[s]), cons[s] if tau in scope else 0, -min(g[s])))

    def V_bonus(scope, lam):
        return lambda g, cons, tau: max(g, key=lambda s: (len(g[s]) + (lam * cons[s] if tau in scope else 0),
                                                          -min(g[s])))

    base, _, bsel = simulate(V_base)
    print(f'\n{"="*100}\n【{pname}】基准(数票)QM-TS {100*base.mean():.2f} | IM-TS {im_of(base, DLG):.2f}')

    # ---- 判别力(基准选择下的因果锚)----
    bk = defaultdict(lambda: [0, 0]); bks = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    aw = an = cw = cn = 0
    taus = Counter()
    for turns in order:
        for k, t in enumerate(turns):
            if k == 0:
                continue
            p = turns[k - 1]
            anchor = RES[p][bsel[p]] if SIG[p][bsel[p]] is not None else None
            aok = '锚正确' if TS[p][bsel[p]] else '锚错误'
            q = R[t]['question']; tau = tau7(q); taus[tau] += 1
            g = clusters(t)
            sc = {}
            for s, mem in g.items():
                v = rel(anchor, RES[t][rep_pick(t, mem)], tau, q)
                for i in mem:
                    sc[i] = v
            for i, v in sc.items():
                bk[v][0] += TS[t][i]; bk[v][1] += 1
                bks[aok][v][0] += TS[t][i]; bks[aok][v][1] += 1
            ts = TS[t]
            if ts.all() or not ts.any():
                continue
            size = {s: len(m) for s, m in g.items()}
            for a in np.where(ts)[0]:
                for b in np.where(~ts)[0]:
                    if a not in sc or b not in sc:
                        continue
                    w = 1.0 if sc[a] > sc[b] else (0.5 if sc[a] == sc[b] else 0.0)
                    aw += w; an += 1
                    if SIG[t][a] != SIG[t][b] and size[SIG[t][a]] == size[SIG[t][b]]:
                        cw += w; cn += 1
    print('  追问类型分布(j≥1,规则τ):' + ' '.join(f'{t}:{taus[t]}' for t in CLASSES))
    print('  候选正确率 × 一致性判定:')
    for v, lab in ((1, '一致 +1'), (0, '无证据 0'), (-1, '违背 −1')):
        c, n = bk[v]
        extra = ' | '.join(f'{a} {100*bks[a][v][0]/max(bks[a][v][1],1):.1f}%(n={bks[a][v][1]})'
                           for a in ('锚正确', '锚错误'))
        print(f'    {lab:<8} n={n:5d}  正确率 {100*c/max(n,1):5.1f}%   [{extra}]')
    print(f'  轮内配对 AUC {100*aw/max(an,1):.1f}(配对 {an}) | ★控制簇大小后 {100*cw/max(cn,1):.1f}(配对 {cn})')

    # ---- 端到端 ----
    VARS = [('V1 违背即过滤·高成立率类', V_filter(HP), 'rule'),
            ('V2 违背即过滤·全部有约束类', V_filter(ALLS), 'rule'),
            ('V3 数票,平局看一致性', V_tie(ALLS), 'rule'),
            ('V4 数票 + 1.0×一致性', V_bonus(ALLS, 1.0), 'rule'),
            ('V5 数票 + 0.5×一致性', V_bonus(ALLS, 0.5), 'rule'),
            ('V6 违背即过滤·高成立率类(模型τ)', V_filter(HP), 'llm'),
            ('V7 数票 + 1.0×一致性(模型τ)', V_bonus(ALLS, 1.0), 'llm')]
    print(f'\n  {"规则":<30}{"QM-TS":>7}{"IM-TS":>7}{"Δ":>7}{"赢/输":>8}{"改选轮":>7}  95%CI           P(Δ>0)')
    res_p = {}
    for nm, fn, src in VARS:
        ok, fired, _ = simulate(fn, src)
        lo, hi, pp = ci(ok, base, DLG)
        w = int((ok & ~base).sum()); l = int((~ok & base).sum())
        print(f'  {nm:<28}{100*ok.mean():7.2f}{im_of(ok, DLG):7.2f}{100*(ok.mean()-base.mean()):+7.2f}'
              f'{w:>4}/{l:<3}{fired:7d}  [{lo:+.2f},{hi:+.2f}]  {pp:.0f}%')
        res_p[nm] = dict(qm=100 * ok.mean(), im=im_of(ok, DLG), d=100 * (ok.mean() - base.mean()),
                         ci=[lo, hi], p=pp, win=w, loss=l, fired=fired)
    print('  〔诊断·不可部署〕锚换成 gold 上一轮结果:')
    for nm, fn in (('V1 违背即过滤·高成立率类', V_filter(HP)), ('V2 违背即过滤·全部有约束类', V_filter(ALLS))):
        ok, fired, _ = simulate(fn, 'rule', anchor_mode='gold')
        w = int((ok & ~base).sum()); l = int((~ok & base).sum())
        print(f'    {nm:<26}{100*ok.mean():7.2f}  Δ {100*(ok.mean()-base.mean()):+.2f}  赢/输 {w}/{l}  改选 {fired}')
    OUT['pools'][pname] = dict(base_qm=100 * base.mean(), base_im=im_of(base, DLG), variants=res_p)


for p in POOLS:
    run_pool(p)
json.dump(OUT, open(f'{HERE}/xturn.json', 'w'), ensure_ascii=False, indent=1)
print(f'\n写出 {HERE}/xturn.json')
