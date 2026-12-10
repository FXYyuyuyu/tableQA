#!/usr/bin/env python3
"""候选池重设计(用户提案 1+2)。

用两把尺子把仓库里**所有合格候选**筛一遍:
  ★ 共识答错轮上的 TS  —— 第 29 节测得它与整体 TS 的相关是 **r = −0.941**,是真正决定池内价值的量
  ★ 对现池八员的平均错误一致率 —— 越低越解相关

合格 = 单一 Qwen3-8B + 免训练 + 因果口径(pred-history)+ 非 oracle。排除:gold-history 评测产物、
train 集 run、SFT/DPO/STaR 产物、e023(ds7b 不同模型)、e006f(deepseek)、e011/e042_prune_oracle
(用 gold)。

然后按用户的池设计约束做贪心重组:
  检索类只留"范式不同"的(k 粒度不同者只留一个)、NL-only 必留、no-think 留一种,
  再从其余范式(骨架优先、plan、派生、mschema、frame、rolestate、编辑式…)里选。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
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


SKIP = ('goldH', '_gold', 'b0_', 'b1_', 'dpo', 'sft', 'star_', 'planir', 'e024_train',
        'e031_', 'e038', 'e043_eval', 'e043_full', 'e043_roll', 'e023_ds7b', 'e006f',
        'e011_online_oracle', 'e042_prune_oracle', 'e017_goldH')
FAM = {  # 生成范式,用于池设计约束
    'e055_retr_k6': '检索k6', 'e054_retrieval': '检索k4', 'e056_retr_k8': '检索k8',
    'e057_retr_embed': '检索bge', 'e063_bm25': '检索bm25', 'e059_hybrid': '检索hybrid',
    'e013_iso_retrieval_qwen': '检索iso', 'e015_embed_retrieval_qwen': '检索emb',
    'e020_think_iso_retrieval': '检索iso+推理', 'e008c_transition_qwen': '检索转移',
    'e014_iso_reason_qwen': '检索iso推理', 'e060_derive': '检索派生',
    'e062_skeleton_demo': '检索骨架', 'e068_skel_join': '骨架+join', 'e058_e005_retr': '检索nothink',
    'e005_full_qwen': 'no-think', 'e007_mult_qwen': 'no-think多重性',
    'e067_nothink_skel': 'no-think骨架', 'e043_nlonly_clean': 'NL-only',
    'e017_think_qwen': '纯think', 'e018_plain_think_qwen': '纯think朴素',
    'e053_skeleton': '骨架优先', 'e053b_skelbal': '骨架均衡', 'e064_gplan': '查询计划',
    'e012_rolestate_qwen': 'RoleState', 'e028_frame_qwen': 'Frame', 'e029_mschema_qwen': 'M-Schema',
    'e065_softshape': '软形状', 'e044_projconv': '投影约定', 'e010_slotvalue_qwen': '槽值',
    'e008a_state_hist': '状态历史', 'e008b_binding': '绑定', 'e016_ctxembed_qwen': '上下文emb',
    'e030_online_repair': '在线修复', 'e030b_history_repair': '历史修复',
    'e042_layerA': '层A注入', 'e042_prune_heuristic': '剪枝启发', 'e042_prune_llm': '剪枝LLM',
    'e049_editmode': '编辑式(旧)', 'e001_m0_parity': '基线', 'e019_par_repro': '基线复现',
    'e082_negative': '负例提示', 'e083_execfeedback': '执行反馈', 'e084_denotation': '答案形态',
    'e085_planedit': 'plan六槽', 'e086_planedit2': 'plan修表', 'e087_planfull': 'plan全历史',
    'e088_plansoft3': 'plan软3槽', 'e089_plansoft5': 'plan软5槽',
    'e090_plansoft_e054': 'plan检索k4', 'e090_plansoft_e056': 'plan检索k8',
    'e090_plansoft_e057': 'plan检索bge',
    'e091_api_e055': 'API原版k6', 'e091_api_e054': 'API原版k4',
    'e091_api_e056': 'API原版k8', 'e091_api_e057': 'API原版bge',
}
runs = []
for d in sorted(os.listdir('src/runs')):
    p = f'src/runs/{d}/traces.jsonl'
    if not os.path.exists(p): continue
    if any(k in d for k in SKIP): continue
    n = sum(1 for _ in open(p, encoding='utf-8'))
    if n != 1203: continue
    # 单模型约束:配置里 model 必须是 Qwen3-8B(e001/e002/e006* 是 deepseek-v4-pro,e023 是 ds7b)
    cfg = f'src/runs/{d}/config.yaml'
    if os.path.exists(cfg):
        mm = [l.split(':', 1)[1].strip() for l in open(cfg, encoding='utf-8')
              if l.startswith('model:')]
        if mm and 'qwen3-8b' not in mm[0].lower():
            print(f'  剔除 {d}(model={mm[0]},违反单模型约束)'); continue
    runs.append(d)
print(f'合格候选 run:{len(runs)}')
L = {}
for d in runs:
    m = {}
    for l in open(f'src/runs/{d}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); m[(str(t['dialog_id']), t['turn_id'])] = t.get('pred_sql', '') or ''
    L[d] = m

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
KEY = [(r['dialog_id'], r['turn_id']) for r in R]


def work(a):
    k, db, gold, d = a
    raw = L[d].get(k, '')
    try: sql = repair(raw, db) if raw else ''
    except Exception: sql = raw
    e = executor.run(sql or '', db)
    cols = tuple(c.lower() for c in e.columns) if e.status == 'ok' else None
    sg = None if e.status != 'ok' else ((tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), cols))
    return (sql, bool(ex_correct(sql, gold, db)) if sql else False, sg, cols)


jobs = [(k, r['db_id'], r['gold'], d) for d in runs for k, r in zip(KEY, R)]
print(f'评测 {len(jobs)} 条…', flush=True)
with ProcessPoolExecutor(max_workers=20) as ex:
    res = list(ex.map(work, jobs, chunksize=32))
C = {}; i = 0
for d in runs:
    blk = res[i:i+len(R)]; i += len(R)
    C[d] = dict(sql=[b[0] for b in blk], ts=np.array([b[1] for b in blk], int),
                sig=[b[2] for b in blk], cols=[b[3] for b in blk])
json.dump({d: {'ts': C[d]['ts'].tolist()} for d in runs},
          open('src/experiments/e081_contrastive/_screen_ts.json', 'w'))

POOL = ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
        'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'e043_nlonly_clean']
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def ev(pool):
    out = []
    for qi in range(len(R)):
        g = defaultdict(list)
        for d in pool:
            if C[d]['sig'][qi] is not None: g[C[d]['sig'][qi]].append(d)
        if not g: out.append(C[pool[0]]['ts'][qi]); continue
        mem = g[max(g, key=lambda s: (len(g[s]), -pool.index(min(g[s], key=pool.index))))]
        if len(mem) >= 2:
            cc = Counter(C[d]['cols'][qi] for d in mem if C[d]['cols'][qi] is not None)
            if cc:
                top = max(cc.items(), key=lambda kv: kv[1])[0]
                mem2 = [d for d in mem if C[d]['cols'][qi] == top]
                if mem2: mem = mem2
            mem = sorted(mem, key=lambda d: (-float(SIGN @ form(C[d]['sql'][qi])), pool.index(d)))
        out.append(C[mem[0]]['ts'][qi])
    return np.array(out, int)


base = ev(POOL)
WON, LOST = base == 1, base == 0
print(f'\n现池(收空签名版)QM-TS {100*base.mean():.2f};共识答对 {WON.sum()} / 答错 {LOST.sum()}\n')


def agree(a, b):
    both = same = 0
    for qi in range(len(R)):
        ta, tb = C[a]['ts'][qi], C[b]['ts'][qi]
        if ta or tb or not C[a]['sql'][qi] or not C[b]['sql'][qi]: continue
        both += 1; same += (C[a]['sig'][qi] is not None and C[a]['sig'][qi] == C[b]['sig'][qi])
    return same / max(both, 1)


rows = []
for d in runs:
    ts = C[d]['ts']
    ag = np.mean([agree(d, p) for p in POOL if p != d])
    rows.append((100 * ts[LOST].mean(), 100 * ts.mean(), 100 * ag, d))
rows.sort(reverse=True)
print(f'{"候选":26s} {"范式":14s} {"★共识答错轮TS":>12s} {"整体TS":>7s} {"对现池错误一致率":>14s}')
for a, b, c, d in rows[:26]:
    mark = ' ←现池' if d in POOL else ''
    print(f'  {d:24s} {FAM.get(d,"?"):14s} {a:12.2f} {b:7.2f} {c:14.1f}{mark}')
print('  …')
for a, b, c, d in rows[-6:]:
    print(f'  {d:24s} {FAM.get(d,"?"):14s} {a:12.2f} {b:7.2f} {c:14.1f}'
          f'{" ←现池" if d in POOL else ""}')

# ================= 池搜索(逐对话 5 折 CV,防止在 dev 上挑运气) =================
print('\n' + '=' * 78)
print('池搜索:贪心前向选择,逐对话 5 折 GroupKFold —— 在 4/5 对话上选池,在留出的 1/5 上评测')
print('=' * 78)
IDs = np.array([int(r['dialog_id']) for r in R])
uniq = np.array(sorted(set(IDs.tolist())))
rng = np.random.RandomState(0); rng.shuffle(uniq)
folds = [set(uniq[i::5].tolist()) for i in range(5)]

# 预计算,让 ev 足够快
SIG = {d: np.array([-1 if C[d]['sig'][q] is None else 0 for q in range(len(R))]) for d in runs}
_sid = {}
for q in range(len(R)):
    for d in runs:
        s = C[d]['sig'][q]
        if s is not None:
            SIG[d][q] = _sid.setdefault((q, s), len(_sid))
COL = {d: np.array([-1 if C[d]['cols'][q] is None else 0 for q in range(len(R))]) for d in runs}
_cid = {}
for q in range(len(R)):
    for d in runs:
        c = C[d]['cols'][q]
        if c is not None:
            COL[d][q] = _cid.setdefault((q, c), len(_cid))
FRM = {d: np.array([float(SIGN @ form(C[d]['sql'][q])) for q in range(len(R))]) for d in runs}
TS = {d: C[d]['ts'] for d in runs}


def ev_fast(pool, mask=None):
    idx = range(len(R)) if mask is None else np.where(mask)[0]
    hit = 0; n = 0
    for q in idx:
        n += 1
        g = defaultdict(list)
        for pi, d in enumerate(pool):
            s = SIG[d][q]
            if s >= 0: g[s].append(pi)
        if not g:
            hit += TS[pool[0]][q]; continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) >= 2:
            cc = Counter(COL[pool[pi]][q] for pi in mem if COL[pool[pi]][q] >= 0)
            if cc:
                top = max(cc.items(), key=lambda kv: kv[1])[0]
                m2 = [pi for pi in mem if COL[pool[pi]][q] == top]
                if m2: mem = m2
            best = max(mem, key=lambda pi: (FRM[pool[pi]][q], -pi))
        else:
            best = min(mem)
        hit += TS[pool[best]][q]
    return hit / max(n, 1)


assert abs(ev_fast(POOL) - base.mean()) < 1e-9, (ev_fast(POOL), base.mean())
print(f'  自洽性检验:快速实现复现现池 {100*ev_fast(POOL):.2f} ✓')

MAXK = 9
oof = np.zeros(len(R), dtype=float); oof_n = np.zeros(len(R))
sel_per_fold = []
for fi, fo in enumerate(folds):
    te = np.isin(IDs, list(fo)); tr = ~te
    cur = []
    while len(cur) < MAXK:
        best = None
        for d in runs:
            if d in cur: continue
            v = ev_fast(cur + [d], tr)
            if best is None or v > best[0]: best = (v, d)
        if len(cur) >= 3:
            if best[0] <= ev_fast(cur, tr) + 1e-12: break
        cur.append(best[1])
    sel_per_fold.append(cur)
    oof[te] = ev_fast(cur, te); oof_n[te] = 1
    print(f'  折{fi+1} 选出 {len(cur)} 个 | 折内 {100*ev_fast(cur, tr):.2f} | '
          f'留出 {100*ev_fast(cur, te):.2f} | 现池留出 {100*ev_fast(POOL, te):.2f}')
    print(f'        {[FAM.get(x, x) for x in cur]}')
oof_ts = float(np.mean([ev_fast(sel_per_fold[fi], np.isin(IDs, list(folds[fi])))
                        * np.isin(IDs, list(folds[fi])).sum() for fi in range(5)]) * 5 / len(R))
poolo = float(np.mean([ev_fast(POOL, np.isin(IDs, list(folds[fi])))
                       * np.isin(IDs, list(folds[fi])).sum() for fi in range(5)]) * 5 / len(R))
print(f'\n  ★折外(无窥视)贪心池 {100*oof_ts:.2f}  vs  现池 {100*poolo:.2f}  '
      f'(Δ{100*(oof_ts-poolo):+.2f})')
cnt = Counter(x for c in sel_per_fold for x in c)
print(f'  5 折中被选中的次数:' + ', '.join(f'{FAM.get(d,d)}×{n}' for d, n in cnt.most_common(12)))

# 全量贪心(乐观,仅作参考与上界)
cur = []
while len(cur) < MAXK:
    best = max(((ev_fast(cur + [d]), d) for d in runs if d not in cur), key=lambda x: x[0])
    if len(cur) >= 3 and best[0] <= ev_fast(cur) + 1e-12: break
    cur.append(best[1])
print(f'\n  全量贪心(拟合 dev,乐观):{100*ev_fast(cur):.2f}  {[FAM.get(x,x) for x in cur]}')

# ================= 用户的先验池设计(非搜索,不受选择偏差影响) =================
print('\n' + '=' * 78)
print('用户提案 2 的先验池设计:检索类只留范式不同者 / NL-only 必留 / no-think 一种 /')
print('plan-then-SQL 留 / 骨架优先留 / 增量编辑式候选')
print('=' * 78)
N = dict(k6='e055_retr_k6', k4='e054_retrieval', k8='e056_retr_k8', bge='e057_retr_embed',
         iso='e020_think_iso_retrieval', nl='e043_nlonly_clean', nt='e005_full_qwen',
         nt2='e007_mult_qwen', plan='e088_plansoft3', skel='e053_skeleton',
         bind='e008b_binding', state='e008a_state_hist', frame='e028_frame_qwen',
         rs='e012_rolestate_qwen', slot='e010_slotvalue_qwen', isor='e014_iso_reason_qwen',
         gplan='e064_gplan', mschema='e029_mschema_qwen')
DESIGNS = [
    ('现池 8(基线)', POOL),
    ('用户设计 A:k6+bge+iso+NL+nt+plan+skel', [N[x] for x in ('k6','bge','iso','nl','nt','plan','skel')]),
    ('用户设计 B:A + 编辑式(binding)', [N[x] for x in ('k6','bge','iso','nl','nt','plan','skel','bind')]),
    ('用户设计 C:B 去 iso(检索只留 2 范式)', [N[x] for x in ('k6','bge','nl','nt','plan','skel','bind')]),
    ('用户设计 D:B + 状态历史', [N[x] for x in ('k6','bge','iso','nl','nt','plan','skel','bind','state')]),
    ('★对照 E:现池 8 + 编辑式(binding)', POOL + [N['bind']]),
    ('★对照 F:现池去 k4/k8,补 binding+state', [N[x] for x in ('k6','bge','iso','nl','nt','nt2','bind','state')]),
    ('对照 G:现池 8 + state', POOL + [N['state']]),
    ('对照 H:现池 8 + binding + state', POOL + [N['bind'], N['state']]),
    ('对照 I:去 k4/k8 只留 6', [d for d in POOL if d not in (N['k4'], N['k8'])]),
]
b0 = ev_fast(POOL)
tsb = np.array([TS[POOL[0]][q] for q in range(len(R))])  # 占位


def realized(pool):
    out = []
    for q in range(len(R)):
        g = defaultdict(list)
        for pi, d in enumerate(pool):
            s = SIG[d][q]
            if s >= 0: g[s].append(pi)
        if not g: out.append(TS[pool[0]][q]); continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) >= 2:
            cc = Counter(COL[pool[pi]][q] for pi in mem if COL[pool[pi]][q] >= 0)
            if cc:
                top = max(cc.items(), key=lambda kv: kv[1])[0]
                m2 = [pi for pi in mem if COL[pool[pi]][q] == top]
                if m2: mem = m2
            best = max(mem, key=lambda pi: (FRM[pool[pi]][q], -pi))
        else: best = min(mem)
        out.append(TS[pool[best]][q])
    return np.array(out, int)


bv = realized(POOL)
print(f'  {"设计":40s} {"n":>2s} {"QM-TS":>7s} {"Δ":>6s} {"oracle":>7s} {"赢/输":>9s}')
for nm, pool in DESIGNS:
    v = realized(pool)
    orc = 100 * np.mean([any(TS[d][q] for d in pool) for q in range(len(R))])
    w = int(((v == 1) & (bv == 0)).sum()); l = int(((v == 0) & (bv == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:40s} {len(pool):2d} {100*v.mean():7.2f} {100*(v.mean()-bv.mean()):+6.2f} '
          f'{orc:7.2f} {w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')

# ================= Q1:8 候选到底有多冗余 =================
print('\n' + '=' * 78)
print('Q1:现池 8 候选的冗余度')
print('=' * 78)
print('  两两错误一致率矩阵(都错时错到同一签名):')
SH = ['k6', 'k4', 'k8', 'bge', 'nt', 'nt2', 'iso', 'NL']
print('        ' + ' '.join(f'{x:>5s}' for x in SH))
M = np.zeros((8, 8))
for i, a in enumerate(POOL):
    row = []
    for j, b in enumerate(POOL):
        M[i, j] = 1.0 if i == j else agree(a, b)
        row.append('    -' if i == j else f'{100*M[i,j]:5.1f}')
    print(f'  {SH[i]:6s} ' + ' '.join(row))
off = M[~np.eye(8, dtype=bool)]
ret = [0, 1, 2, 3]
rr = [M[i, j] for i in ret for j in ret if i != j]
print(f'\n  全池平均 {100*off.mean():.1f}%;**检索四人组内部 {100*np.mean(rr):.1f}%**;'
      f'其余成员之间 {100*np.mean([M[i,j] for i in range(4,8) for j in range(4,8) if i!=j]):.1f}%')
# 有效独立候选数:1 + sum over members of (1 - max agreement with earlier members)
print(f'\n  独占贡献(移除该候选后 oracle 下降):')
o8 = np.mean([any(TS[d][q] for d in POOL) for q in range(len(R))])
for i, d in enumerate(POOL):
    o7 = np.mean([any(TS[x][q] for x in POOL if x != d) for q in range(len(R))])
    print(f'    {SH[i]:6s} {100*(o8-o7):+5.2f}pp')
print(f'  去掉整个检索四人组:oracle {100*o8:.2f} → '
      f'{100*np.mean([any(TS[x][q] for x in POOL[4:]) for q in range(len(R))]):.2f}')
