#!/usr/bin/env python3
"""错误类 -> 可落到生成端还是选择端?

对 1203 轮 x 8 候选逐候选做 v2 错误分类(scripts/analyze_error_types.py 的 classify),
然后做二维分解:
  错误类 x {选择层(池中有正解) , 能力层(池中无正解)}
再分别问两个问题:
  选择端: 该类的选择层轮次里,正确/错误候选是否**轮内可分**(执行签名是否已不同 + gold-free 特征轮内 AUC)
  生成端: 该类的能力层轮次里,错误率在哪条**推理配置轴**上有差异 / 哪路候选独占救援
口径: SParC dev 全量,单一 Qwen3-8B,免训练,pred-history;选择规则=部署版(收空签名+最大簇+列名多数票+形式规则)
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'scripts')
from analyze_error_types import classify, build_schema
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

E081 = 'src/experiments/e081_contrastive'
R = [json.loads(l) for l in open(f'{E081}/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
SHORT = {'e055_retr_k6': '检索k6', 'e054_retrieval': '检索k4', 'e056_retr_k8': '检索k8',
         'e057_retr_embed': '检索k6向量', 'e005_full_qwen': '无think结构化',
         'e007_mult_qwen': '无think多重性', 'e020_think_iso_retrieval': '检索k2同构',
         'NL_only': '仅问句历史'}
SCHEMA = build_schema('data/sparc/tables.json')
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_EX = {}


def ex_of(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else \
            (tuple(sorted(e.rows)), len(e.columns), tuple(c.lower() for c in e.columns))
    return _EX[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def sig_of(e):
    return None if e is None else ((e[0], e[1]) if e[0] else ((), e[2]))


print('执行 + 逐候选分类…', flush=True)
SIG, COL, FRM, TS, CAT = [], [], [], [], []
for t, r in enumerate(R):
    db = r['db_id']
    ss, cc, ff, tt, kk = [], [], [], [], []
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        ss.append(sig_of(e)); cc.append(None if e is None else e[2])
        ff.append(float(SIGN @ form(c['sql']))); tt.append(bool(c['ts']))
        kk.append(None if c['ts'] else
                  classify({'db_id': db, 'pred': c['sql'], 'gold': r['gold']}, SCHEMA)['cat'])
    SIG.append(ss); COL.append(cc); FRM.append(ff); TS.append(tt); CAT.append(kk)
    if (t + 1) % 300 == 0: print(f'  {t+1}/{len(R)}', flush=True)
TSA = np.array(TS)


def pick(t, idxs=range(8)):
    g = defaultdict(list)
    for i in idxs:
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


P = [pick(t) for t in range(len(R))]
OK = np.array([TS[t][P[t]] for t in range(len(R))])
ORC = TSA.any(1)
print(f'\n部署 QM-TS {100*OK.mean():.2f}   oracle {100*ORC.mean():.2f}   '
      f'错误 {int((~OK).sum())} 轮')

LAB = {'schema_table': '表集合错(body 用错/漏表)', 'schema_col': '列选择错(body 用错/漏列)',
       'projection_only': '投影约定错(body 相同,只有 SELECT 列表不同)',
       'value_only': '字面量错', 'logic_other': '逻辑/结构错', 'parse_fail': '解析失败'}
ORDER = ['schema_table', 'schema_col', 'projection_only', 'value_only', 'logic_other', 'parse_fail']

# ---------- Part 1:错误类 x 失败层次 ----------
print('\n' + '=' * 96)
print('Part 1  失败面二维分解:错误类 x 层次')
print('=' * 96)
print(f"{'错误类':<34}{'错误轮':>7}{'占全量':>8}{'选择层':>8}{'能力层':>8}{'选择层占比':>10}")
rows1 = {}
for cat in ORDER:
    ts_ = [t for t in range(len(R)) if not OK[t] and CAT[t][P[t]] == cat]
    if not ts_: continue
    sel = [t for t in ts_ if ORC[t]]; cap = [t for t in ts_ if not ORC[t]]
    rows1[cat] = dict(turns=ts_, sel=sel, cap=cap)
    print(f'{LAB[cat]:<34}{len(ts_):>7}{100*len(ts_)/len(R):>7.2f}%{len(sel):>8}{len(cap):>8}'
          f'{100*len(sel)/len(ts_):>9.1f}%')
tot = sum(len(v['turns']) for v in rows1.values())
tsel = sum(len(v['sel']) for v in rows1.values())
print(f"{'合计':<34}{tot:>7}{100*tot/len(R):>7.2f}%{tsel:>8}{tot-tsel:>8}{100*tsel/tot:>9.1f}%")

json.dump({c: {k: [int(x) for x in v] for k, v in d.items()} for c, d in rows1.items()},
          open('src/experiments/e104_errclass/decomp.json', 'w'))

# ---------- Part 2:选择端 —— 该类在轮内是否可分 ----------
print('\n' + '=' * 96)
print('Part 2  选择端:选择层轮次里,正确候选相对被选候选处在什么位置')
print('=' * 96)


def clusters(t):
    g = defaultdict(list)
    for i in range(8):
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    return g


print(f"{'错误类':<30}{'选择层轮':>8}{'同簇':>7}{'异簇':>7}{'正解簇更小':>11}{'正解簇同大':>11}{'正解簇更大':>11}")
part2 = {}
for cat, d in rows1.items():
    ts_ = d['sel']
    same = diff = smaller = equal = bigger = 0
    for t in ts_:
        g = clusters(t); ps = SIG[t][P[t]]
        cor = [i for i in range(8) if TS[t][i]]
        if not cor: continue
        if any(SIG[t][i] == ps for i in cor): same += 1; continue
        diff += 1
        best = max((len(g[SIG[t][i]]) for i in cor if SIG[t][i] is not None), default=0)
        cur = len(g.get(ps, []))
        if best < cur: smaller += 1
        elif best == cur: equal += 1
        else: bigger += 1
    part2[cat] = dict(same=same, diff=diff, smaller=smaller, equal=equal, bigger=bigger)
    n = len(ts_)
    print(f'{LAB[cat]:<30}{n:>8}{same:>7}{diff:>7}{smaller:>11}{equal:>11}{bigger:>11}')
S = {k: sum(part2[c][k] for c in part2) for k in ('same', 'diff', 'smaller', 'equal', 'bigger')}
print(f"{'合计':<30}{tsel:>8}{S['same']:>7}{S['diff']:>7}{S['smaller']:>11}{S['equal']:>11}{S['bigger']:>11}")
print('\n  同簇 = 正确候选与被选候选执行结果相同 -> 计票分不开,只能靠簇内规则')
print('  异簇·正解簇更小 = 计票信号方向正确地指向了错误答案 -> 需要能推翻计数的证据')
print('  异簇·同大 = 并列,打破平局的规则决定成败')

# ---------- Part 3:生成端 —— 各配置轴上的类别错误率 ----------
print('\n' + '=' * 96)
print('Part 3  生成端:每一路候选在各错误类上的错误率(占全部 1203 轮的百分比)')
print('=' * 96)
hdr = ''.join(f'{LAB[c][:6]:>9}' for c in ORDER if c in rows1)
print(f"{'候选(配置)':<16}{'TS':>7}" + hdr)
percand = {}
for i in range(8):
    cnt = Counter(CAT[t][i] for t in range(len(R)) if not TS[t][i])
    percand[NAMES[i]] = {c: 100 * cnt.get(c, 0) / len(R) for c in ORDER}
    row = ''.join(f'{percand[NAMES[i]][c]:>8.2f}%' for c in ORDER if c in rows1)
    print(f'{SHORT[NAMES[i]]:<16}{100*TSA[:,i].mean():>6.2f}%' + row)

print('\n  按轴聚合:')
AX = {'think+检索 (5 路)': [0, 1, 2, 3, 6], '无think (2 路)': [4, 5], '仅问句历史 (1 路)': [7]}
print(f"{'轴':<20}{'TS':>7}" + hdr)
axv = {}
for nm, idx in AX.items():
    v = {c: float(np.mean([percand[NAMES[i]][c] for i in idx])) for c in ORDER}
    axv[nm] = v
    print(f'{nm:<20}{100*np.mean([TSA[:,i].mean() for i in idx]):>6.2f}%'
          + ''.join(f'{v[c]:>8.2f}%' for c in ORDER if c in rows1))

print('\n  各类上"某一路独占答对"的轮数(该类错误轮中,只有这一路答对):')
print(f"{'候选(配置)':<16}" + hdr)
for i in range(8):
    cnt = Counter()
    for t in range(len(R)):
        if TS[t][i] and not any(TS[t][j] for j in range(8) if j != i):
            others = [CAT[t][j] for j in range(8) if j != i and CAT[t][j]]
            if others: cnt[Counter(others).most_common(1)[0][0]] += 1
    print(f'{SHORT[NAMES[i]]:<16}' + ''.join(f'{cnt.get(c,0):>9}' for c in ORDER if c in rows1))

json.dump(dict(part2=part2, percand=percand, axis=axv),
          open('src/experiments/e104_errclass/route.json', 'w'), ensure_ascii=False, indent=1)
print('\n写出 decomp.json / route.json')

# ---------- Part 4:选择端可及面的理论上限 ----------
print('\n' + '=' * 96)
print('Part 4  选择端三条通道的理论上限(完美证伪 / 完美簇内区分 / 完美平局裁决)')
print('=' * 96)


def pick_excluding(t, banned):
    """把 banned 里的簇整簇剪掉后重新按部署规则选。"""
    g = defaultdict(list)
    for i in range(8):
        s = SIG[t][i]
        if s is not None and s not in banned: g[s].append(i)
    if not g: return None
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


sel_turns = [t for t in range(len(R)) if not OK[t] and ORC[t]]
print(f'选择层共 {len(sel_turns)} 轮({100*len(sel_turns)/len(R):.2f}pp)\n')

for nprune in (1, 2, 3):
    fixed = 0
    for t in sel_turns:
        banned, cur = set(), None
        for _ in range(nprune):
            i = pick_excluding(t, banned)
            if i is None: break
            if TS[t][i]: cur = i; break
            banned.add(SIG[t][i])
        else:
            i = pick_excluding(t, banned)
            if i is not None and TS[t][i]: cur = i
        if cur is not None: fixed += 1
    print(f'  完美证伪并剪掉最大的 {nprune} 个错误簇  -> 修好 {fixed:>3} 轮 '
          f'= +{100*fixed/len(R):.2f}pp   (QM-TS {100*OK.mean()+100*fixed/len(R):.2f})')

same_t = [t for t in sel_turns
          if any(SIG[t][i] == SIG[t][P[t]] and TS[t][i] for i in range(8))]
tie_t = []
for t in sel_turns:
    g = clusters(t); ps = SIG[t][P[t]]
    cor = [i for i in range(8) if TS[t][i]]
    if any(SIG[t][i] == ps for i in cor): continue
    best = max((len(g[SIG[t][i]]) for i in cor if SIG[t][i] is not None), default=0)
    if best == len(g.get(ps, [])): tie_t.append(t)
print(f'\n  完美簇内区分(正解与被选同簇)      -> 修好 {len(same_t):>3} 轮 = +{100*len(same_t)/len(R):.2f}pp')
print(f'  完美平局裁决(正解簇与被选簇同大)    -> 修好 {len(tie_t):>3} 轮 = +{100*len(tie_t)/len(R):.2f}pp')

print('\n  已部署的证伪剪枝(train 5 条语义规则)实测 +0.33pp,'
      f'占完美证伪上限的 {100*0.33/(100*len(sel_turns)/len(R)):.0f}%')

# ---------- Part 5:每类在"最大簇被证伪"时的可修复性 ----------
print('\n' + '=' * 96)
print('Part 5  按错误类看:剪掉被选中的错误簇之后,正确答案能否浮上来')
print('=' * 96)
print(f"{'错误类':<34}{'选择层轮':>9}{'剪1簇修好':>10}{'剪2簇修好':>10}{'累计修复率':>11}")
for cat, d in rows1.items():
    ts_ = d['sel']
    if not ts_: continue
    f1 = f2 = 0
    for t in ts_:
        i = pick_excluding(t, {SIG[t][P[t]]})
        if i is not None and TS[t][i]: f1 += 1; f2 += 1; continue
        if i is not None:
            j = pick_excluding(t, {SIG[t][P[t]], SIG[t][i]})
            if j is not None and TS[t][j]: f2 += 1
    print(f'{LAB[cat]:<34}{len(ts_):>9}{f1:>10}{f2:>10}{100*f2/len(ts_):>10.1f}%')
