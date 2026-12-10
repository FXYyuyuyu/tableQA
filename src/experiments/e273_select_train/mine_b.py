#!/usr/bin/env python3
"""e273 (b) 可证伪约束:规则 = (问句线索 c [∧ 线索 c2], 候选性质 p) —— "出现 c 时,gold 几乎从不具有 p"。
gold 统计:train 全部轮(gold 在原库执行);保留 gold 违反率 ≤1%、线索支持 ≥ 60 的规则。
候选侧:train 镜像 8 链候选(e273 cache)上开火数、开火即错的精确率(基率 = 候选错误率);按库留一(规则的 gold 统计排除被评估库)。
否决用法(同现有剪枝):去掉"全体成员都违反"的簇,其余照常选。报 train(留一)与 dev(全 train 规则)的 QM / 整段 / 赢输。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S
from mtsql.data.loader import load_dialogues
E = 'src/experiments/e273_select_train'
PX = S.PROPN + [p + '(无)' for p in S.PROPN]


def pv(a):
    sql, db, q = a
    p = S.props(sql, db); return list(p) + [not x for x in p]


# gold 侧
gp = f'{E}/gold_props_train.json'
if os.path.exists(gp): G = json.load(open(gp))
else:
    G = []
    for d in load_dialogues('sparc', 'train'):
        for t in d['interaction']: G.append((d['database_id'], t['utterance'], t['query']))
    with ProcessPoolExecutor(20) as ex: P = list(ex.map(pv, [(g, db, q) for db, q, g in G], chunksize=32))
    G = [dict(db=db, cue=S.cue_vec(q), p=p) for (db, q, g), p in zip(G, P)]; json.dump(G, open(gp, 'w'))
CU = np.array([g['cue'] for g in G], bool); GPm = np.array([g['p'] for g in G], bool); GDB = np.array([g['db'] for g in G])
CUES = S.CN + ['<any>']
CUE2 = lambda X: np.concatenate([X, np.ones((len(X), 1), bool)], 1)
CU = CUE2(CU)


def mine(mask):
    """在 mask 内的 gold 上挖规则:返回 [(ci, pi, 支持, 违反率)]。"""
    C = CU[mask]; P = GPm[mask]; out = []
    sup = C.sum(0)
    viol = C.T.astype(np.int32) @ P.astype(np.int32)       # [cue, prop]
    for ci in range(C.shape[1]):
        if sup[ci] < 60: continue
        for pi in range(P.shape[1]):
            r = viol[ci, pi] / sup[ci]
            if r <= 0.01: out.append((ci, pi, int(sup[ci]), float(r)))
    return out


ALL = mine(np.ones(len(G), bool))
print(f'gold(train 全部 {len(G)} 轮)上违反率 ≤1%、支持 ≥60 的规则 {len(ALL)} 条')
TT = {'train': S.prepare('train'), 'dev': S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')}
for sp, T in TT.items():
    allc = sorted({(c['sql'], t['db'], t['q']) for t in T for c in t['cands'] + ([t['route']] if t.get('route') else []) if c['sql']})
    with ProcessPoolExecutor(20) as ex: CP = dict(zip(allc, ex.map(pv, allc, chunksize=32)))
    TT[sp] = (T, CP)
# 候选侧精确率(train,全 train 规则;只作描述 —— 镜像库也在 gold 统计里)
T, CP = TT['train']
base_err = np.mean([not c['ok'] for t in T for c in t['cands']])
stat = []
for ci, pi, sup, r in ALL:
    f = w = 0
    for t in T:
        cv = S.cue_vec(t['q']) + [True]
        if not cv[ci]: continue
        for c in t['cands']:
            if c['sql'] and CP[(c['sql'], t['db'], t['q'])][pi]: f += 1; w += not c['ok']
    if f: stat.append((w / f, f, CUES[ci], PX[pi], sup, r))
stat.sort(key=lambda x: (-x[1]))
print(f'train 候选错误基率 {100*base_err:.1f}%;有开火的规则 {len(stat)} 条(按开火数):')
for p, f, c, x, sup, r in stat[:25]: print(f'   {c:<12} → 不应有 {x:<14} gold 违反 {100*r:.2f}%(支持 {sup})| 候选开火 {f:>4} 开火即错 {100*p:.0f}%')
json.dump([dict(cue=CUES[ci], prop=PX[pi], sup=sup, gold_viol=r) for ci, pi, sup, r in ALL], open(f'{E}/rules_b.json', 'w'), ensure_ascii=False, indent=0)


def veto_select(T, CP, rules_by_db):
    out = []
    for t in T:
        R_ = rules_by_db(t['db']); cv = S.cue_vec(t['q']) + [True]
        act = [pi for ci, pi in R_ if cv[ci]]
        def viol(sql): return bool(sql) and any(CP.get((sql, t['db'], t['q']), [False] * len(PX))[pi] for pi in act)
        out.append(S.select(t, prune=True, rules=[], cluster_key=None) if not act else _veto(t, viol))
    return out


def _veto(t, viol):
    # 与 S.select 相同,但"剪枝"改为:去掉全体成员都违反约束的簇
    t2 = dict(t); cands = [dict(c) for c in t['cands']]
    if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
    db = t['db']; g = defaultdict(list)
    for j, c in enumerate(cands):
        e = S.exq(c['sql'], db)
        if e is not None: g[e['sig']].append(j)
    if not g: return cands[0]
    if len(g) >= 2:
        surv = [s for s in g if not all(viol(cands[j]['sql']) for j in g[s])]
        if surv: g = {s: g[s] for s in surv}
    s_ = max(g, key=lambda s: (len(g[s]), -min(cands[j]['slot'] for j in g[s]))); mem = g[s_]
    if s_[0] == ():
        h = defaultdict(list)
        for j, c in enumerate(cands):
            e = S.exq(c['sql'], db)
            if e is not None: h[(e['sig'], S.K_p4(c['sql'], db))].append(j)
        if h: mem = h[max(h, key=lambda s: (len(h[s]), -min(cands[j]['slot'] for j in h[s])))]
    return S.stage2([cands[j] for j in mem], db)


def im(T, ch):
    D = defaultdict(list)
    for t, c in zip(T, ch): D[t['did']].append(c['ok'])
    return 100 * sum(all(v) for v in D.values()) / len(D)


# 留一:train 按被评估库重挖规则;dev 用全 train 规则
LO = {}
def rules_lodo(db):
    if db not in LO: LO[db] = [(ci, pi) for ci, pi, _, _ in mine(GDB != db)]
    return LO[db]
full = [(ci, pi) for ci, pi, _, _ in ALL]
for sp, (T, CP) in TT.items():
    b = [S.select(t) for t in T]; b0 = [S.select(t, prune=False) for t in T]
    v = veto_select(T, CP, rules_lodo if sp == 'train' else (lambda db: full))
    for nm, ref in (('对现役(含旧剪枝)', b), ('对无剪枝', b0)):
        w = sum(y['ok'] and not x['ok'] for x, y in zip(ref, v)); l = sum(x['ok'] and not y['ok'] for x, y in zip(ref, v))
        print(f'{sp} 硬约束否决(替换旧剪枝){nm}:QM {100*np.mean([c["ok"] for c in v])-100*np.mean([c["ok"] for c in ref]):+.2f} 整段 {im(T, v)-im(T, ref):+.2f} 赢/输 {w}/{l}')

# ---- 第二道筛选:候选侧开火即错 ≥ PREC、开火 ≥ 5(按库留一)----
print('\n== 加候选侧精确率筛选(留一)')
T, CP = TT['train']
FIRE = defaultdict(lambda: [0, 0])   # (ci,pi,db) -> [fire, wrong]
for t in T:
    cv = S.cue_vec(t['q']) + [True]
    for ci, pi, _, _ in ALL:
        if not cv[ci]: continue
        for c in t['cands']:
            if c['sql'] and CP[(c['sql'], t['db'], t['q'])][pi]:
                f = FIRE[(ci, pi, t['db'])]; f[0] += 1; f[1] += not c['ok']
tdbs = sorted({t['db'] for t in T})
for PREC in (0.6, 0.7, 0.8):
    def sel_rules(excl):
        base = set((ci, pi) for ci, pi in (rules_lodo(excl) if excl else full))
        out = []
        for ci, pi in base:
            f = sum(v[0] for (a, b, db), v in FIRE.items() if a == ci and b == pi and db != excl)
            w = sum(v[1] for (a, b, db), v in FIRE.items() if a == ci and b == pi and db != excl)
            if f >= 5 and w / f >= PREC: out.append((ci, pi))
        return out
    RL = {}
    def rl(db):
        if db not in RL: RL[db] = sel_rules(db)
        return RL[db]
    fullsel = sel_rules(None)
    print(f' 精确率 ≥{PREC}:全 train 选出 {len(fullsel)} 条:', [f'{CUES[c]}→{PX[p]}' for c, p in fullsel])
    for sp, (T2, CP2) in TT.items():
        b = [S.select(t) for t in T2]; b0 = [S.select(t, prune=False) for t in T2]
        v = veto_select(T2, CP2, rl if sp == 'train' else (lambda db: fullsel))
        for nm, ref in (('对现役', b), ('对无剪枝', b0)):
            w = sum(y['ok'] and not x['ok'] for x, y in zip(ref, v)); l = sum(x['ok'] and not y['ok'] for x, y in zip(ref, v))
            print(f'   {sp} {nm}:QM {100*np.mean([c["ok"] for c in v])-100*np.mean([c["ok"] for c in ref]):+.2f} 整段 {im(T2, v)-im(T2, ref):+.2f} 赢/输 {w}/{l}')
