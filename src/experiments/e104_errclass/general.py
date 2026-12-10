#!/usr/bin/env python3
"""两问:(1) 投影约定错是否为数据集特定的标注噪声?剪簇应如何设阈?
       (2) 有无与数据集无关、真正提升 text-to-SQL 能力的通用机制?
口径同 e103/route.py。"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from analyze_error_types import classify, build_schema, split_elements, _ast
import sqlglot
from sqlglot import exp
from t2sql import executor
from mtsql.common import bootstrap_paths
bootstrap_paths()

E081 = 'src/experiments/e081_contrastive'
R = [json.loads(l) for l in open(f'{E081}/cache.jsonl', encoding='utf-8')]
SCHEMA = build_schema('data/sparc/tables.json')
TYPES = {}
for db in json.load(open('data/sparc/tables.json')):
    tabs = [t.lower() for t in db['table_names_original']]
    m = {}
    for (ti, cn), ty in zip(db['column_names_original'], db['column_types']):
        if ti >= 0: m[cn.lower()] = ty
    TYPES[db['db_id']] = m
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


SIG, COL, FRM, TS = [], [], [], []
for r in R:
    db = r['db_id']; ss, cc, ff, tt = [], [], [], []
    for c in r['cands']:
        e = ex_of(c['sql'], db)
        ss.append(None if e is None else ((e[0], e[1]) if e[0] else ((), e[2])))
        cc.append(None if e is None else e[2]); ff.append(float(SIGN @ form(c['sql'])))
        tt.append(bool(c['ts']))
    SIG.append(ss); COL.append(cc); FRM.append(ff); TS.append(tt)
TSA = np.array(TS)


def clusters(t):
    g = defaultdict(list)
    for i in range(8):
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    return g


def rep(mem, t):
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def pick(t, banned=frozenset()):
    g = {s: m for s, m in clusters(t).items() if s not in banned}
    if not g: return None
    return rep(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))], t)


P = [pick(t) for t in range(len(R))]
OK = np.array([TS[t][P[t]] for t in range(len(R))])
ORC = TSA.any(1)
print(f'部署 QM-TS {100*OK.mean():.2f}  错误 {int((~OK).sum())}  选择层 {int((~OK & ORC).sum())}')

# ================= Part A:投影错误是不是"标注噪声" =================
print('\n' + '=' * 92)
print('Part A  118 个投影约定错的细分:哪些是约定分歧,哪些是真错')
print('=' * 92)
kind = Counter()
for t in range(len(R)):
    if OK[t]: continue
    c = classify({'db_id': R[t]['db_id'], 'pred': R[t]['cands'][P[t]]['sql'], 'gold': R[t]['gold']},
                 SCHEMA)
    if c['cat'] != 'projection_only': continue
    p = split_elements(R[t]['cands'][P[t]]['sql']); g = split_elements(R[t]['gold'])
    if p is None or g is None: kind['解析失败'] += 1; continue
    if p['star'] != g['star']:
        kind['SELECT * 与具名列之争'] += 1
    elif p['sel_cols'] == g['sel_cols']:
        kind['列集合相同(仅限定符/顺序差异)'] += 1
    elif p['sel_cols'] < g['sel_cols'] or g['sel_cols'] < p['sel_cols']:
        kind['列集合是包含关系(多输出/少输出一列)'] += 1
    else:
        kind['选了不同的列(真分歧)'] += 1
tot = sum(kind.values())
for k, v in kind.most_common():
    print(f'  {k:<34}{v:>5}  {100*v/tot:>5.1f}%')
print(f'  {"合计":<34}{tot:>5}')

print('\n--- 训练集标注自洽性:同一问句(规范化后完全相同)的 gold 投影形状是否一致 ---')
train = json.load(open('data/sparc/train.json'))
byq = defaultdict(list)
for d in train:
    for turn in d['interaction']:
        q = re.sub(r'[^a-z0-9 ]', ' ', turn['utterance'].lower())
        q = re.sub(r'\s+', ' ', q).strip()
        s = split_elements(turn['query'])
        if s is not None: byq[q].append(('*' if s['star'] else f"{len(s['sel_cols'])}列"))
grp = {q: v for q, v in byq.items() if len(v) >= 2}
cons = sum(1 for v in grp.values() if len(set(v)) == 1)
print(f'  出现 >=2 次的问句 {len(grp)} 组,覆盖 {sum(len(v) for v in grp.values())} 轮')
print(f'  投影形状完全一致的组 {cons} = {100*cons/len(grp):.1f}%  '
      f'-> 同一句话在标注里有 {100-100*cons/len(grp):.1f}% 的概率给出不同形状的投影')
star_split = [q for q, v in grp.items() if '*' in set(v) and len(set(v)) > 1]
print(f'  其中"同一问句既写 SELECT * 又写具名列"的 {len(star_split)} 组')

# --- A2:投影约定是不是"对话局部一致"的?前一轮能否预测当前轮? ---
print('\n--- A2  投影形状的轮间一致性(前一轮 gold 形状 -> 当前轮 gold 形状)---')
def shape(sql):
    s = split_elements(sql)
    return None if s is None else ('*' if s['star'] else f"{len(s['sel_cols'])}")
for split, path in (('train', 'data/sparc/train.json'), ('dev', 'data/sparc/dev.json')):
    D = json.load(open(path))
    pairs, same, star_pairs, star_same = 0, 0, 0, 0
    base = Counter()
    for d in D:
        sh = [shape(t['query']) for t in d['interaction']]
        for a, b in zip(sh, sh[1:]):
            if a is None or b is None: continue
            pairs += 1; same += (a == b); base[b] += 1
            if a == '*': star_pairs += 1; star_same += (b == '*')
    mfreq = max(base.values()) / sum(base.values())
    print(f'  {split}: 相邻轮对 {pairs}  形状相同 {100*same/pairs:.1f}%  '
          f'(常数基线 = 总是猜最常见形状 {100*mfreq:.1f}%)')
    print(f'         前一轮是 SELECT * 时,当前轮也是 * 的比例 {100*star_same/max(star_pairs,1):.1f}% '
          f'(n={star_pairs};全局 * 占比 {100*base.get("*",0)/sum(base.values()):.1f}%)')

print('\n--- A3  模型在这 75 个 * 之争上的方向 ---')
over = under = 0
for t in range(len(R)):
    if OK[t]: continue
    c = classify({'db_id': R[t]['db_id'], 'pred': R[t]['cands'][P[t]]['sql'], 'gold': R[t]['gold']},
                 SCHEMA)
    if c['cat'] != 'projection_only': continue
    p = split_elements(R[t]['cands'][P[t]]['sql']); g = split_elements(R[t]['gold'])
    if p is None or g is None or p['star'] == g['star']: continue
    if p['star'] and not g['star']: over += 1
    else: under += 1
print(f'  模型用了 * 但 gold 是具名列: {over}    模型用了具名列但 gold 是 *: {under}')

print('\n--- A4  池内是否已经存在"另一种投影形状"的候选? ---')
hit = 0; tot4 = 0
for t in range(len(R)):
    if OK[t] or not ORC[t]: continue
    c = classify({'db_id': R[t]['db_id'], 'pred': R[t]['cands'][P[t]]['sql'], 'gold': R[t]['gold']},
                 SCHEMA)
    if c['cat'] != 'projection_only': continue
    tot4 += 1
    ps = shape(R[t]['cands'][P[t]]['sql'])
    if any(TS[t][i] and shape(R[t]['cands'][i]['sql']) != ps for i in range(8)): hit += 1
print(f'  选择层的投影错 {tot4} 轮中,{hit} 轮池里存在"形状不同且正确"的候选 = {100*hit/max(tot4,1):.1f}%')

# ================= Part B:剪掉胜出簇的经济学 =================
print('\n' + '=' * 92)
print('Part B  剪掉胜出簇的收益与代价:盈亏平衡精度是多少')
print('=' * 92)


def margin(t):
    g = clusters(t)
    sz = sorted((len(v) for v in g.values()), reverse=True)
    return (sz[0] - sz[1]) if len(sz) > 1 else sz[0]


def after_prune(t):
    i = pick(t, {SIG[t][P[t]]})
    return None if i is None else TS[t][i]


gain = [t for t in range(len(R)) if not OK[t] and after_prune(t) is True]
loss = [t for t in range(len(R)) if OK[t] and after_prune(t) is not True]
neut = len(R) - len(gain) - len(loss)
print(f'  无条件剪掉胜出簇:  修好 {len(gain)} 轮   改坏 {len(loss)} 轮   无影响 {neut} 轮')
print(f'  (胜出簇本来就错的轮共 {int((~OK).sum())},其中剪后能修好的占 {100*len(gain)/int((~OK).sum()):.1f}%)')
be = len(loss) / (len(gain) + len(loss))
print(f'\n  ★盈亏平衡精度 = 改坏/(修好+改坏) = {100*be:.1f}%')
print(f'    即:证伪规则判定"胜出簇是错的"时,精度必须 > {100*be:.0f}% 才不亏。')
print(f'    已部署的 5 条 train 规则按 train 精度>=65% 选出 —— 恰好压在这条线上,'
      f'所以只拿到 +0.33pp。')

print('\n  按"胜出簇领先幅度"分层(领先 = 最大簇规模 − 次大簇规模):')
print(f"{'领先幅度':>8}{'轮数':>7}{'修好':>7}{'改坏':>7}{'盈亏平衡精度':>13}{'净收益(完美证伪)':>16}")
for m in (1, 2, 3, 4, 5):
    ts_ = [t for t in range(len(R)) if margin(t) == m]
    if len(ts_) < 8: continue
    gg = sum(1 for t in ts_ if not OK[t] and after_prune(t) is True)
    ll = sum(1 for t in ts_ if OK[t] and after_prune(t) is not True)
    b = ll / max(gg + ll, 1)
    print(f'{m:>8}{len(ts_):>7}{gg:>7}{ll:>7}{100*b:>12.1f}%{100*gg/len(R):>15.2f}pp')

# --- B2:针对投影偏置的定向规则 ---
print('\n--- B2  定向规则:胜出簇是"具名列"而池中存在"SELECT *"簇时,改选 * 簇 ---')
def is_star(t, i):
    s = split_elements(R[t]['cands'][i]['sql'])
    return bool(s and s['star'])
gg = ll = fire = 0
for t in range(len(R)):
    g = clusters(t)
    if is_star(t, P[t]): continue
    star_cl = [s for s, mem in g.items() if any(is_star(t, i) for i in mem)]
    if not star_cl: continue
    fire += 1
    j = rep(g[max(star_cl, key=lambda s: (len(g[s]), -min(g[s])))], t)
    if TS[t][j] and not OK[t]: gg += 1
    elif OK[t] and not TS[t][j]: ll += 1
print(f'  触发 {fire} 轮  修好 {gg}  改坏 {ll}  净 {gg-ll:+d} 轮 = {100*(gg-ll)/len(R):+.2f}pp')
print(f'  该规则精度 {100*gg/max(gg+ll,1):.1f}%  (盈亏线 {100*be:.0f}%)')

# ================= Part C:通用确定性约束(与数据集无关的 SQL 语义合法性) =================
print('\n' + '=' * 92)
print('Part C  通用约束的证伪精度(候选违反该约束 => 该候选错)。盈亏线 92.5%')
print('=' * 92)


def cons_violations(sql, db):
    """返回违反的通用约束名集合。全部只依赖 SQL 语义 + 数据库模式,与数据集无关。"""
    v = set()
    try:
        ast = sqlglot.parse_one(sql, read='sqlite')
    except Exception:
        return {'parse_fail'}
    if ast is None: return {'parse_fail'}
    sch = SCHEMA.get(db, {'tables': set(), 'cols': set(), 'by_tab': {}, 'fk_edges': set()})
    ty = TYPES.get(db, {})

    tabs = {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
    cols = {c.name.lower() for c in ast.find_all(exp.Column) if c.name and c.name != '*'}
    if tabs - sch['tables']: v.add('表不存在')
    if cols - sch['cols']: v.add('列不存在')

    for op in (exp.Union, exp.Except, exp.Intersect):
        for node in ast.find_all(op):
            try:
                l = len(node.this.selects); r = len(node.expression.selects)
                if l and r and l != r: v.add('集合算子两侧列数不等')
            except Exception: pass

    for sel in ast.find_all(exp.Select):
        gb = sel.args.get('group')
        if gb:
            gcols = {c.name.lower() for c in gb.find_all(exp.Column)}
            for e in sel.selects:
                if e.find(exp.AggFunc): continue
                pc = {c.name.lower() for c in e.find_all(exp.Column)}
                if pc and not pc <= gcols: v.add('SELECT 含非聚合且不在 GROUP BY 的列')
        if sel.args.get('having') is not None and not gb:
            v.add('HAVING 无 GROUP BY')
        frm = sel.args.get('from') or sel.args.get('from_')   # sqlglot 30.x 键名为 from_
        joins = sel.args.get('joins') or []
        if frm and joins and not any(j.args.get('on') or j.args.get('using') for j in joins):
            if not sel.find(exp.Where): v.add('多表无连接条件(笛卡尔积)')

    for fn in ast.find_all(exp.Sum, exp.Avg):
        for c in fn.find_all(exp.Column):
            if ty.get(c.name.lower()) == 'text': v.add('对文本列做 SUM/AVG')

    if len(tabs) >= 2:
        ok_fk = all(any(frozenset((a, b)) in sch['fk_edges'] for b in tabs if b != a) for a in tabs)
        if not ok_fk: v.add('多表连接无外键路径支撑')
    return v


print('逐候选检查…', flush=True)
VIO = [[cons_violations(R[t]['cands'][i]['sql'], R[t]['db_id']) for i in range(8)]
       for t in range(len(R))]
allc = [(t, i) for t in range(len(R)) for i in range(8)]
names = sorted({c for t in range(len(R)) for i in range(8) for c in VIO[t][i]})
print(f"\n{'约束':<30}{'触发候选':>9}{'其中答错':>9}{'证伪精度':>10}{'轮内可分':>9}")
usable = []
for c in names:
    fires = [(t, i) for t, i in allc if c in VIO[t][i]]
    wrong = sum(1 for t, i in fires if not TS[t][i])
    prec = 100 * wrong / len(fires)
    # 轮内可分:该轮里既有违反者也有不违反者
    disc = len({t for t, i in fires if any(c not in VIO[t][j] for j in range(8))})
    print(f'{c:<30}{len(fires):>9}{wrong:>9}{prec:>9.1f}%{disc:>9}')
    if prec >= 92.5 and len(fires) >= 5: usable.append(c)
print(f'\n  达到盈亏线(>=92.5%)且触发>=5 次的约束:{usable if usable else "无"}')

print('\n--- C2  把高精度约束当作簇级证伪(整簇成员全部违反才剪)---')
best = None
for c in names:
    fires = [(t, i) for t, i in allc if c in VIO[t][i]]
    if len(fires) < 5: continue
    gg = ll = fire = 0
    for t in range(len(R)):
        g = clusters(t)
        banned = {s for s, mem in g.items() if all(c in VIO[t][i] for i in mem)}
        if not banned or len(g) - len(banned) == 0: continue
        j = pick(t, banned)
        if j is None: continue
        if SIG[t][j] == SIG[t][P[t]]: continue
        fire += 1
        if TS[t][j] and not OK[t]: gg += 1
        elif OK[t] and not TS[t][j]: ll += 1
    if fire:
        print(f'  {c:<30} 触发 {fire:>3} 轮  修好 {gg}  改坏 {ll}  净 {100*(gg-ll)/len(R):+.2f}pp')

json.dump({'names': names}, open('src/experiments/e104_errclass/constraints.json', 'w'),
          ensure_ascii=False)

# ================= Part D:能力层 222 轮的内部结构 =================
print('\n' + '=' * 92)
print('Part D  能力层(池中无正解)222 轮:是"一致误读"还是"各错各的"')
print('=' * 92)
cap = [t for t in range(len(R)) if not ORC[t]]
nsig = [len({SIG[t][i] for i in range(8) if SIG[t][i] is not None}) for t in cap]
h = Counter(nsig)
print(f"{'该轮不同执行结果数':>18}{'轮数':>7}{'占比':>8}")
for k in sorted(h):
    print(f'{k:>18}{h[k]:>7}{100*h[k]/len(cap):>7.1f}%')
one = h.get(1, 0)
print(f'\n  8 个候选给出同一个(错的)答案:{one} 轮 = {100*one/len(cap):.1f}%  '
      f'= 全量 {100*one/len(R):.2f}pp  -> 一致误读')
print(f'  给出 >=3 种答案的:{sum(v for k,v in h.items() if k>=3)} 轮 '
      f'= {100*sum(v for k,v in h.items() if k>=3)/len(cap):.1f}%  -> 没有共识,属能力不足')

print('\n--- D2  一致误读轮 vs 分散轮:gold 的结构复杂度对比 ---')
def gfeat(sql):
    s = ' ' + re.sub(r'\s+', ' ', sql.lower()) + ' '
    return dict(表数=len(set(re.findall(r'from\s+(\w+)|join\s+(\w+)', s)) or [1]),
                嵌套=int(s.count('select') > 1), 集合算子=int(bool(re.search(r'except|intersect|union', s))),
                分组=int('group by' in s), 排序=int('order by' in s),
                聚合=int(bool(re.search(r'(count|sum|avg|min|max)\s*\(', s))))
grp1 = [t for t, n in zip(cap, nsig) if n == 1]
grp3 = [t for t, n in zip(cap, nsig) if n >= 3]
allt = list(range(len(R)))
print(f"{'gold 结构特征':<12}{'一致误读轮':>11}{'分散轮':>9}{'全量':>9}")
for k in ('嵌套', '集合算子', '分组', '排序', '聚合'):
    a = np.mean([gfeat(R[t]['gold'])[k] for t in grp1])
    b = np.mean([gfeat(R[t]['gold'])[k] for t in grp3])
    c = np.mean([gfeat(R[t]['gold'])[k] for t in allt])
    print(f'{k:<12}{100*a:>10.1f}%{100*b:>8.1f}%{100*c:>8.1f}%')
print(f"{'轮深(0起)':<12}{np.mean([R[t]['turn_id'] for t in grp1]):>10.2f}"
      f"{np.mean([R[t]['turn_id'] for t in grp3]):>8.2f}"
      f"{np.mean([R[t]['turn_id'] for t in allt]):>8.2f}")
print(f"{'问句词数':<12}{np.mean([len(R[t]['question'].split()) for t in grp1]):>10.2f}"
      f"{np.mean([len(R[t]['question'].split()) for t in grp3]):>8.2f}"
      f"{np.mean([len(R[t]['question'].split()) for t in allt]):>8.2f}")
