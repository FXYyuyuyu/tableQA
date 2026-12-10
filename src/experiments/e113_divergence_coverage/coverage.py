#!/usr/bin/env python3
"""e113 测量:已有证据能可靠区分多少候选分歧(定义与门槛见 MEASURE.md;测量,不是策略)。
① train 5 路池:每条证据在开火总体上的决定性精度 / 逆胜出精度 → 可靠 / 可逆多数集合
② dev 8B 与 train:分歧分量分布、证据覆盖分类及其对错构成、候选空间(失败轮中 W vs 正确簇)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dc as DC
E = DC.E
from mtsql.data.loader import load_dialogues
from t2sql.genutil import ex_correct


def sig_job(a):
    sql, db = a
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, dict(sig=(rows, len(cols)) if rows else ((), cols), cols=cols, rows=rows)


def ts_job(a): return a, bool(ex_correct(*a))


def pool_pick(sqls, rep, db, EX):
    SIG, COL, FRM = [], [], []
    for s in sqls:
        e = EX.get((s, db))
        SIG.append(None if e is None else e['sig']); COL.append(None if e is None else e['cols'])
        FRM.append(float(E.SIGN @ E.form(s)))
    g = defaultdict(list)
    for i, s in enumerate(SIG):
        if s is not None: g[s].append(i)
    out = []
    for s in sorted(g, key=lambda s: (len(g[s]), -min(g[s])), reverse=True):
        un = [i for i in g[s] if not rep[i]]
        out.append((E.rep_of(un or g[s], COL, FRM), len(g[s])))
    return out


# ------------------------------------------------------------------ train
D = load_dialogues('sparc', 'train')
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
cand = {}
for rn in TRUNS:
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); cand[(rn, int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
R4T = {k: E.r4_repair(s, D[k[1]]['database_id']) for k, s in cand.items()}
# ------------------------------------------------------------------ dev
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
R4D = [[E.r4_repair(c['sql'] or '', r['db_id']) for c in r['cands']] for r in R]

jobs = {(t['query'], d['database_id']) for d in D for t in d['interaction']}
jobs |= {(R4T[k][0], D[k[1]]['database_id']) for k in cand}
jobs |= {(s, r['db_id']) for r, rs in zip(R, R4D) for s, _ in rs}
tj = sorted({(s, r['gold'], r['db_id']) for r, rs in zip(R, R4D) for s, ch in rs if ch})
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(sig_job, sorted(jobs), chunksize=64))
    TSX = dict(ex.map(ts_job, tj, chunksize=4))
print(f'执行 {len(EX)} 条 SQL', flush=True)


def corr(s, gold, db):
    a, b = EX.get((s, db)), EX.get((gold, db))
    return a is not None and b is not None and a['rows'] == b['rows'] and len(a['cols']) == len(b['cols'])


tasks, META = [], {}
for di, d in enumerate(D):
    if (TRUNS[0], di, 0) not in cand: continue
    db = d['database_id']; prev = None
    for j, t in enumerate(d['interaction']):
        ks = [(rn, di, j) for rn in TRUNS]
        if any(k not in cand for k in ks): break
        sq = [R4T[k][0] for k in ks]; rf = [R4T[k][1] for k in ks]
        reps = pool_pick(sq, rf, db, EX)
        if not reps: prev = None; continue
        w = reps[0][0]; qs = ' || '.join(d['interaction'][k]['utterance'].lower() for k in range(j + 1))
        cw = corr(sq[w], t['query'], db)
        for rank, (x, size) in enumerate(reps[1:], 1):
            key = ('train', di, j, rank)
            tasks.append((key, db, t['utterance'], qs, prev, sq[w], sq[x]))
            META[key] = dict(cw=cw, cj=corr(sq[x], t['query'], db), rank=rank, wsz=reps[0][1], xsz=size)
        prev = sq[w]

POS = {(r['dialog_id'], r['turn_id']): i for i, r in enumerate(R)}
DQ = defaultdict(dict)
for r in R: DQ[r['dialog_id']][r['turn_id']] = r['question']
DEV = {}
for i, r in enumerate(R):
    sq = [s for s, _ in R4D[i]]; rf = [ch for _, ch in R4D[i]]
    ts = [TSX[(s, r['gold'], r['db_id'])] if ch else bool(c['ts']) for (s, ch), c in zip(R4D[i], r['cands'])]
    DEV[i] = (sq, ts, pool_pick(sq, rf, r['db_id'], EX))
n_dev_ok = 0
for i, r in enumerate(R):
    sq, ts, reps = DEV[i]
    if not reps: continue
    w = reps[0][0]; n_dev_ok += ts[w]
    ip = POS.get((r['dialog_id'], r['turn_id'] - 1))
    prev = DEV[ip][0][DEV[ip][2][0][0]] if ip is not None and DEV[ip][2] else None
    qs = ' || '.join(DQ[r['dialog_id']][k].lower() for k in sorted(DQ[r['dialog_id']]) if k <= r['turn_id'])
    for rank, (x, size) in enumerate(reps[1:], 1):
        key = ('dev', i, r['turn_id'], rank)
        tasks.append((key, r['db_id'], r['question'], qs, prev, sq[w], sq[x]))
        META[key] = dict(cw=bool(ts[w]), cj=bool(ts[x]), rank=rank, wsz=reps[0][1], xsz=size,
                         any_ok=any(ts[y] for y, _ in reps), t=f"{r['dialog_id']}-{r['turn_id']}")
print(f'dev 池(R4 + 代表偏好,收空版选择)QM-TS {100*n_dev_ok/len(R):.2f};分析分歧对 {len(tasks)}', flush=True)
with ProcessPoolExecutor(max_workers=20) as ex:
    RES = {k: (c, v) for k, c, v in ex.map(DC.analyze, tasks, chunksize=4)}

# ------------------------------------------------------------------ 可靠性
def rel(keys):
    st = defaultdict(Counter)
    for k in keys:
        comps, votes = RES[k]; m = META[k]
        for name, c, v in votes:
            s = st[name]; s['开火'] += 1
            if m['cw'] != m['cj']:
                good = (v > 0) == m['cj']; s['决定性'] += 1; s['决定性·对'] += good
                if v > 0: s['逆胜出'] += 1; s['逆胜出·对'] += good
    return st


KT = [k for k in RES if k[0] == 'train']; KD = [k for k in RES if k[0] == 'dev']
ST, SD = rel(KT), rel(KD)
pc = lambda s, a: (s[a + '·对'] / s[a]) if s[a] else float('nan')
RELIABLE = sorted(n for n, s in ST.items() if s['决定性'] >= 20 and pc(s, '决定性') >= 0.80)
SAFE = sorted(n for n, s in ST.items() if s['逆胜出'] >= 10 and pc(s, '逆胜出') >= 0.80)
print('\n' + '=' * 110 + '\nB. 证据可靠性(train 为准,dev 对照)\n' + '=' * 110)
print(f"{'证据':<22}{'train 开火':>9}{'决定性':>7}{'精度':>7}{'逆胜出':>7}{'精度':>7} |{'dev 开火':>8}{'决定性':>7}{'精度':>7}{'逆胜出':>7}{'精度':>7}  标记")
for n in sorted(set(ST) | set(SD), key=lambda n: (-ST[n]['决定性'], n)):
    a, b = ST[n], SD[n]
    f = ('可靠' if n in RELIABLE else '') + (' 可逆多数' if n in SAFE else '')
    print(f"{n:<22}{a['开火']:>9}{a['决定性']:>7}{100*pc(a,'决定性'):>6.1f}%{a['逆胜出']:>7}{100*pc(a,'逆胜出'):>6.1f}% |"
          f"{b['开火']:>8}{b['决定性']:>7}{100*pc(b,'决定性'):>6.1f}%{b['逆胜出']:>7}{100*pc(b,'逆胜出'):>6.1f}%  {f}")

# ------------------------------------------------------------------ 分量与覆盖
OUTC = lambda m: '胜出对' if m['cw'] and not m['cj'] else ('次簇对' if m['cj'] and not m['cw'] else ('都对' if m['cw'] else '都错'))
COLS = ['胜出对', '次簇对', '都错', '都对']
ORDER_CLS = ['可裁决(证伪)', '可裁决(全覆盖)', '部分覆盖', '证据冲突', '无可靠证据', '无影响答案的分量']


def side(votes):
    s = {v for n, _, v in votes if n in RELIABLE}
    return s.pop() if len(s) == 1 else 0


def table(title, keys, fn, order=None, top=None):
    cnt = defaultdict(Counter)
    for k in keys: cnt[fn(k)][OUTC(META[k])] += 1
    rows = order or [x for x, _ in sorted(cnt.items(), key=lambda kv: -sum(kv[1].values()))]
    if top: rows = rows[:top]
    print(f'\n  {title}(n={len(keys)})')
    print(f"  {'':<30}{'n':>6}" + ''.join(f'{c:>8}' for c in COLS))
    for x in rows:
        c = cnt.get(x, Counter()); n = sum(c.values())
        if n: print(f"  {str(x):<30}{n:>6}" + ''.join(f'{c[o]:>8}' for o in COLS))
    return cnt


def combo(k):
    c = RES[k][0]
    return '执行 / 解析异常' if '!' in c else ('+'.join(sorted(c)) or '无')


pops = {
    'dev · W vs 第二大簇': [k for k in KD if META[k]['rank'] == 1],
    'dev · 失败轮 W vs 正确簇(取排名最前的正确簇)': [],
    'dev · W vs 全部其他簇': KD,
    'train · W vs 第二大簇': [k for k in KT if META[k]['rank'] == 1],
}
first_ok = {}
for k in sorted(KD, key=lambda k: (k[1], k[3])):
    m = META[k]
    if not m['cw'] and m['cj'] and k[1] not in first_ok: first_ok[k[1]] = k
pops['dev · 失败轮 W vs 正确簇(取排名最前的正确簇)'] = list(first_ok.values())

print('\n' + '=' * 110 + '\nA. 影响答案的分量组合(E 空 / O 输出 / C 统计口径 / AV 聚合值 / K 基数 / S 行范围 / M 重复度 / ? 无法对齐)\n' + '=' * 110)
for name, keys in pops.items():
    table(name, keys, combo, top=14)
    marg = defaultdict(Counter)
    for k in keys:
        for c in RES[k][0]: marg[c][OUTC(META[k])] += 1
    print('    单分量出现(多标签):' + ';'.join(f"{c} {sum(v.values())}(次簇对 {v['次簇对']})" for c, v in sorted(marg.items(), key=lambda kv: -sum(kv[1].values()))))

print('\n' + '=' * 110 + f'\nC. 覆盖分类(只用可靠证据:{RELIABLE})\n' + '=' * 110)
CLS = {k: DC.classify(RES[k][0], RES[k][1], set(RELIABLE)) for k in RES}
for name, keys in pops.items():
    table(name, keys, lambda k: CLS[k], order=ORDER_CLS)

print('\n' + '=' * 110 + '\nD. 可裁决类的判定准确率(决定性对:可靠证据所投一侧确实对)\n' + '=' * 110)
for name, keys in pops.items():
    for cl in ORDER_CLS[:2]:
        xs = [k for k in keys if CLS[k] == cl and META[k]['cw'] != META[k]['cj']]
        good = sum(1 for k in xs if (side(RES[k][1]) > 0) == META[k]['cj'])
        tow = sum(1 for k in xs if side(RES[k][1]) > 0)
        print(f'  {name:<44}{cl:<14} 决定性 {len(xs):>4},判对 {good:>4}({100*good/max(len(xs),1):5.1f}%);其中投次簇 {tow}')

print('\n' + '=' * 110 + '\nE. 描述性:只在"可裁决 ∧ 投第二大簇 ∧ 所用可靠证据全部可逆多数"时改选(不是策略结论)\n' + '=' * 110)
for name in ('dev · W vs 第二大簇', 'train · W vs 第二大簇'):
    fx = bk = sw = 0
    for k in pops[name]:
        if CLS[k] not in ORDER_CLS[:2] or side(RES[k][1]) <= 0: continue
        used = {n for n, _, v in RES[k][1] if n in RELIABLE}
        if not used <= set(SAFE): continue
        sw += 1; m = META[k]; fx += (m['cj'] and not m['cw']); bk += (m['cw'] and not m['cj'])
    print(f'  {name:<28} 改选 {sw},修好 {fx} / 改坏 {bk}(可逆多数证据:{SAFE})')

json.dump(dict(reliable=RELIABLE, safe=SAFE, rel_train={k: dict(v) for k, v in ST.items()}, rel_dev={k: dict(v) for k, v in SD.items()},
               pairs=[dict(key=list(k), comps=RES[k][0], votes=RES[k][1], cls=CLS[k], **META[k]) for k in RES]),
          open(os.path.join(HERE, 'coverage.json'), 'w'), ensure_ascii=False, indent=1, default=str)
print('\n写出 coverage.json')
