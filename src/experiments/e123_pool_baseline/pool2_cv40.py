#!/usr/bin/env python3
"""e123 池重组(当前环境·纯本地):去掉只差检索粒度的两条,加机制路线。
选择层 = 收空版(执行签名聚类→最大簇→列名多数→形式先验),与 e117/e118 同口径。"""
import json, os, sys, itertools, random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad'
CH = json.load(open(f'{S}/e115/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
# 当前环境·纯本地的候选全集
POOL = [('e055 词面k6', 'e115c_e055_local'), ('e054 词面k4', 'e115g_e054_local'), ('e056 词面k8', 'e115h_e056_local'),
        ('e057 向量k6', 'e115i_e057_local'), ('e005 无示例', 'e121c_e005_local'), ('e007 多重性', 'e121d_e007_local'),
        ('e020 同构k2', 'e121b_e020_local'), ('NL 仅问句', 'e121e_nl_local'),
        ('编辑式+展开', 'e119a_edit_think'), ('编辑式', 'e117b_edit'), ('两步规划', 'e118a_plan2'),
        ('问题展开', 'e118b_rewrite'), ('执行结果历史', 'e118c_exechist'), ('编辑词表', 'e118d_compedit'),
        ('链接前置', 'e117a_linkprune'), ('e055 首轮池', 'e115b_first_pool_form'), ('e057 首轮池', 'e120_e057_fp_embed')]
NM = [p[0] for p in POOL]; KEY = [p[1] for p in POOL]; M = len(POOL)
sql = lambda i, t: (CH[KEY[i]]['sql'].get(str(t), '') or '')
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = sorted({(sql(i, t), R[t]['db_id']) for i in range(M) for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = [[EXE[(sql(i, t), R[t]['db_id'])][0] for i in range(M)] for t in range(N)]
COL = [[EXE[(sql(i, t), R[t]['db_id'])][1] for i in range(M)] for t in range(N)]
FRM = [[float(E.SIGN @ E.form(sql(i, t))) for i in range(M)] for t in range(N)]
TS = [[bool(CH[KEY[i]]['ts'].get(str(t), False)) for i in range(M)] for t in range(N)]
def pick(t, sub):
    g = defaultdict(list)
    for i in sub:
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return sub[0]
    s = max(g, key=lambda s: (len(g[s]), -sub.index(min(g[s], key=sub.index)))); mem = g[s]
    if len(mem) < 2: return mem[0]
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv); top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -sub.index(i)))
qm = lambda sub, idx=None: 100 * sum(TS[t][pick(t, sub)] for t in (idx or range(N))) / len(idx or range(N))
orc = lambda sub: 100 * sum(any(TS[t][i] for i in sub) for t in range(N)) / N
def stats(sub):
    ag = [100 * sum(1 for t in range(N) if SIG[t][a] is not None and SIG[t][a] == SIG[t][b]) / N
          for a, b in itertools.combinations(sub, 2)]
    ncl = sum(len({SIG[t][i] for i in sub if SIG[t][i] is not None}) for t in range(N)) / N
    solo = sum(1 for t in range(N) if sum(TS[t][i] for i in sub) == 1)
    return sum(ag) / len(ag), ncl, solo
IDX = {n: i for i, n in enumerate(NM)}
def P(*names): return tuple(IDX[n] for n in names)
CUR = P('e055 词面k6', 'e054 词面k4', 'e056 词面k8', 'e057 向量k6', 'e005 无示例', 'e007 多重性', 'e020 同构k2', 'NL 仅问句')
CORE6 = P('e055 词面k6', 'e057 向量k6', 'e005 无示例', 'e007 多重性', 'e020 同构k2', 'NL 仅问句')
print('=== 单链(当前环境)===')
for i, n in enumerate(NM): print(f'  {n:<14}{100*sum(TS[t][i] for t in range(N))/N:6.2f}')
NAMED = [('现役 8 条(当前环境)', CUR), ('去掉 k4/k8 的 6 条', CORE6)]
ADDS = ['编辑式+展开', '编辑式', '两步规划', '问题展开', '编辑词表', '执行结果历史', '链接前置', 'e055 首轮池', 'e057 首轮池']
for a, b in itertools.combinations(ADDS, 2):
    NAMED.append((f'6 条 + {a} + {b}', CORE6 + P(a, b)))
for a in ADDS: NAMED.append((f'6 条 + {a}', CORE6 + P(a)))
print(f'\n{"池":<34}{"条":>3}{"QM-TS":>8}{"oracle":>8}{"未收割":>8}{"平均相同率":>11}{"平均簇数":>9}{"独票正解":>9}')
rows = []
for nm, sub in NAMED:
    q, o = qm(sub), orc(sub); ag, ncl, solo = stats(sub)
    rows.append((q, nm, sub, o, ag, ncl, solo))
    print(f'  {nm:<34}{len(sub):>3}{q:>8.2f}{o:>8.2f}{o-q:>8.2f}{ag:>10.1f}%{ncl:>9.2f}{solo:>9}')
print('\n=== 嵌套 CV:只在上面 40 个具名池里按 4/5 的库选最优,到留出库评分 ===')
DBS = sorted({r['db_id'] for r in R}); random.Random(0).shuffle(DBS)
folds = [DBS[i::5] for i in range(5)]
agg = [0, 0, 0]
for f in range(5):
    ho = set(folds[f])
    tr = [t for t in range(N) if R[t]['db_id'] not in ho]; te = [t for t in range(N) if R[t]['db_id'] in ho]
    best_nm, best_sub = max(NAMED, key=lambda x: qm(x[1], tr))
    a, b = qm(best_sub, te), qm(CUR, te)
    agg[0] += a * len(te); agg[1] += b * len(te); agg[2] += len(te)
    print(f'  折{f}({len(te)} 轮): 选中「{best_nm}」 留出 {a:.2f}(现役 {b:.2f},Δ{a-b:+.2f})')
print(f'  CV 合计:嵌套选池 {agg[0]/agg[2]:.2f}   现役 8 条 {agg[1]/agg[2]:.2f}   Δ {(agg[0]-agg[1])/agg[2]:+.2f}')
print('\n=== 每条候选在 40 个具名池中的边际贡献(留一:从最优池里去掉它)===')
top_nm, top_sub = max(NAMED, key=lambda x: qm(x[1]))
print(f'  全量最优具名池「{top_nm}」{qm(top_sub):.2f}')
for i in top_sub:
    rest = tuple(x for x in top_sub if x != i)
    print(f'    去掉 {NM[i]:<14} → {qm(rest):6.2f}  ({qm(rest)-qm(top_sub):+.2f})')
