#!/usr/bin/env python3
"""第二批生成范式的验证(17 条路线,同一 Qwen3.8-27B,修复后 test-suite 正确性,执行签名聚类)。

1. 单路线:Pass@1 / 第 0 轮 / j≥1 / 上轮对→对 / 上轮错→对 / 对话级
2. 干净消融:锚定执行反馈 vs 路线 1(只差历史末尾几行执行证据);模式链接前置 vs 路线 1(子图 + 提示);
   链接前置·只剪枝 vs 路线 1(只差子图);模式链接前置 vs 只剪枝(只差提示)
3. 错误相关性:新范式与"分析后生成"家族的错误一致率 —— 能否打断同范式"一起错"
4. 池组合:旧池 / 重组池 / 第二批 / 事先按范式各取一条 / 全部 16 条,及其 8→8b 替换版;Pass@K、收割率、配对区间
"""
import io, contextlib, itertools, json, os, re, sys
import numpy as np
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    from diagnose import load

CACHES = [('cache27.jsonl', ['r1', 'r2', 'r3', 'r4', 'r5', 'r6']),
          ('cache27_old.jsonl', ['r1', 'e057', 'e005', 'e007', 'e020', 'e043']),
          ('cache27_gen2.jsonl', ['r7', 'r8', 'r9', 'r10', 'r11']),
          ('cache27_r8b.jsonl', ['r8b'])]
LABEL = {'r1': '标注行·用词类比(锚)', 'r2': '骨架优先·语义类比', 'r3': '计划分解·状态历史',
         'r4': '结构蓝图·同型类比', 'r5': '执行反馈·丢弃指令版', 'r6': '不展开·仅问句',
         'e057': '检索k6-向量', 'e005': '不展开·完整输出', 'e007': '不展开+约定', 'e020': '检索k2-同构',
         'e043': '展开·仅问句', 'r7': '★锚定执行反馈', 'r8': '★模式链接前置', 'r8b': '★链接前置·只剪枝',
         'r9': '★两步规划→SQL', 'r10': '★问题展开', 'r11': '★编辑式生成'}
RUNID = {'r7': 'r7_evidence_27b', 'r8': 'r8_schemalink_27b', 'r8b': 'r8b_linkprune_27b'}
FAMILY_AG = ['r1', 'r2', 'r4', 'e057', 'e020']           # "一次调用里分析后生成"家族(展开推理 + 标注式程式)
ALL16 = ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'e057', 'e005', 'e007', 'e020', 'e043', 'r7', 'r8', 'r9', 'r10', 'r11']

SIG, COL, FRM, TS, RES = {}, {}, {}, {}, {}
DLG = None
for fn, ids in CACHES:
    if not os.path.exists(os.path.join(HERE, fn)):
        continue
    NAMES, S, C, F, T, TSA, D = load(os.path.join(HERE, fn), sig_from_cache=False)
    recs = [json.loads(l) for l in open(os.path.join(HERE, fn), encoding='utf-8')]
    DLG = D if DLG is None else DLG
    for k, rid in enumerate(ids):
        if rid in TS:
            continue
        SIG[rid] = [s[k] for s in S]; COL[rid] = [c[k] for c in C]; FRM[rid] = [f[k] for f in F]
        TS[rid] = TSA[:, k].astype(bool)
        RES[rid] = [(r['cands'][k]['status'], r['cands'][k]['n_rows']) for r in recs]
KEYS = [(int(r['dialog_id']), r['turn_id']) for r in
        (json.loads(l) for l in open(os.path.join(HERE, CACHES[0][0]), encoding='utf-8'))]
NT = len(KEYS)
IDX = {k: t for t, k in enumerate(KEYS)}
ALL = list(TS)
HAS_8B = 'r8b' in TS


def pick_ok(runs):
    ok = np.zeros(NT, bool)
    for t in range(NT):
        g = defaultdict(list)
        for k, r in enumerate(runs):
            if SIG[r][t] is not None:
                g[SIG[r][t]].append(k)
        if not g:
            ok[t] = TS[runs[0]][t]; continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) >= 2:
            lv = [k for k in mem if COL[runs[k]][t] is not None]
            if len(lv) >= 2:
                cc = Counter(COL[runs[k]][t] for k in lv)
                top = max(cc.items(), key=lambda kv: kv[1])[0]
                lv = [k for k in lv if COL[runs[k]][t] == top] or mem
            else:
                lv = mem
            k = max(lv, key=lambda k: (FRM[runs[k]][t], -k))
        else:
            k = min(mem)
        ok[t] = TS[runs[k]][t]
    return ok


def im_of(ok):
    byd = defaultdict(list)
    for v, g in zip(ok, DLG):
        byd[g].append(v)
    return 100 * float(np.mean([all(v) for v in byd.values()]))


def ci(a, b, n=2000):
    d = a.astype(int) - b.astype(int)
    byd = defaultdict(list)
    for v, g in zip(d, DLG):
        byd[g].append(v)
    uq = sorted(byd); rng = np.random.RandomState(0); o = []
    for _ in range(n):
        s = rng.choice(uq, len(uq), replace=True)
        o.append(100 * sum(sum(byd[x]) for x in s) / max(sum(len(byd[x]) for x in s), 1))
    o = np.array(o)
    return np.percentile(o, 2.5), np.percentile(o, 97.5), 100 * (o > 0).mean()


def cond(ok):
    oo, ow, t0 = [], [], []
    for (d, j), t in IDX.items():
        if j == 0:
            t0.append(ok[t])
        else:
            (oo if ok[IDX[(d, j - 1)]] else ow).append(ok[t])
    return 100 * np.mean(t0), 100 * np.mean(oo + ow), 100 * np.mean(oo), 100 * np.mean(ow)


def agree(a, b):
    bw = (~TS[a] & ~TS[b]).sum(); aw = (~TS[a] | ~TS[b]).sum()
    return 100 * bw / max(aw, 1)


OUT = {}
# ---------------- 1. 单路线 ----------------
print(f'{"路线":<22}{"Pass@1":>8}{"第0轮":>7}{"j≥1":>7}{"上对→对":>8}{"上错→对":>8}{"对话级":>7}'
      f'{"独有正解":>8}{"与分析后生成家族错误一致率":>16}')
for r in ALL:
    a0, a1, oo, ow = cond(TS[r])
    others = [x for x in ALL16 if x != r and not (r == 'r8b' and x == 'r8')]   # 8b 与 8 几乎同一子图,互相不计
    only = int((TS[r] & ~np.column_stack([TS[x] for x in others]).any(1)).sum())
    fam = [x for x in FAMILY_AG if x != r]
    ag = np.mean([agree(r, x) for x in fam])
    print(f'{LABEL[r]:<20}{100*TS[r].mean():8.2f}{a0:7.2f}{a1:7.2f}{oo:8.1f}{ow:8.1f}{im_of(TS[r]):7.2f}'
          f'{only:8d}{ag:15.1f}%')
    OUT.setdefault('routes', {})[r] = dict(pass1=100 * TS[r].mean(), t0=a0, t1=a1, ok_ok=oo, ok_wrong=ow,
                                           im=im_of(TS[r]), unique=only, agree_family=ag)
fam_in = np.mean([agree(a, b) for a, b in itertools.combinations(FAMILY_AG, 2)])
print(f'  参照:"分析后生成"家族内部两两错误一致率均值 {fam_in:.1f}%')

# ---------------- 2. 干净消融 ----------------
print('\n=== 干净消融(逐轮配对)===')
ABL = [('r7', 'r1', '只差:历史每轮末尾附执行结果'), ('r8', 'r1', '只差:先链接、在子图上生成并附链接提示'),
       ('r5', 'r1', '参照:第一批执行反馈(丢弃指令版)')]
if HAS_8B:
    ABL += [('r8b', 'r1', '只差:在链接子图上生成(不附提示)'), ('r8', 'r8b', '只差:附链接出的列/取值提示')]
for x, y, what in ABL:
    lo, hi, pp = ci(TS[x], TS[y])
    w = int((TS[x] & ~TS[y]).sum()); l = int((~TS[x] & TS[y]).sum())
    print(f'  {LABEL[x]} vs {LABEL[y]}({what}) Δ {100*(TS[x].mean()-TS[y].mean()):+.2f} | 赢/输 {w}/{l} '
          f'| 95%CI [{lo:+.2f},{hi:+.2f}] | P(Δ>0) {pp:.0f}%')
print('  按"本路线上一轮执行结果"分组的 j≥1 正确率(路线自身 vs 路线 1 同批轮):')
for r in ('r7', 'r5'):
    grp = defaultdict(list)
    for (d, j), t in IDX.items():
        if j == 0:
            continue
        st, n = RES[r][IDX[(d, j - 1)]]
        grp['报错' if st != 'ok' else ('空结果' if not n else '非空')].append(t)
    print(f'    {LABEL[r]}: ' + ' | '.join(f'上轮{g} n={len(ts)} {100*TS[r][ts].mean():.1f}% vs 路线1 {100*TS["r1"][ts].mean():.1f}%'
                                          for g, ts in grp.items()))

# 模式链接召回
try:
    from experiments.e042_density import prune as _prune
    n_all = {db['db_id']: len(db['table_names_original'])
             for db in json.load(open('data/sparc/tables.json', encoding='utf-8'))}
    for rid in [x for x in ('r8', 'r8b') if x in TS]:
        rec, kept = [], []
        for l in open(f'src/runs/{RUNID[rid]}/traces.jsonl', encoding='utf-8'):
            if not l.strip():
                continue
            t = json.loads(l)
            m = re.search(r'(?im)^LINKED:.*?kept=([^;]*);', t.get('response') or '')
            if not m:
                continue
            kt = m.group(1).strip()
            keep = set(kt.split(',')) if kt and kt != 'ALL' else None
            g = _prune.oracle_keep(t['gold']) or set()
            if keep is None or not g:
                continue
            rec.append(len(g & keep) / len(g)); kept.append(len(keep) / max(n_all.get(t['db_id'], 1), 1))
        print(f'  {LABEL[rid]}:gold 表召回 {100*np.mean(rec):.1f}%(完全召回 {100*np.mean([x == 1 for x in rec]):.1f}%)'
              f' | 保留表占全库 {100*np.mean(kept):.1f}% | n={len(rec)}')
except Exception as e:
    print('  (链接召回统计跳过:', str(e)[:80], ')')

# ---------------- 3. 池组合 ----------------
OLD = ['r1', 'e057', 'e005', 'e007', 'e020', 'e043']
POOLS = {'旧池 6': OLD,
         '重组池 6': ['r1', 'r2', 'r3', 'r4', 'r5', 'r6'],
         '第二批 6(锚+5 新范式)': ['r1', 'r7', 'r8', 'r9', 'r10', 'r11'],
         '按范式各取一条 6(事先指定)': ['r1', 'r6', 'r8', 'r9', 'r10', 'r11'],
         '全部 16': ALL16}
if HAS_8B:
    swap = lambda runs: [('r8b' if x == 'r8' else x) for x in runs]
    POOLS.update({'〔事后〕旧池 6,锚点 r1→8b': ['r8b'] + OLD[1:],
                  '〔事后〕旧池 6 + 8b': OLD + ['r8b'],
                  '〔事后〕重组池 6,锚点 r1→8b': ['r8b', 'r2', 'r3', 'r4', 'r5', 'r6'],
                  '第二批 6(8→8b)': swap(POOLS['第二批 6(锚+5 新范式)']),
                  '按范式各取一条 6(8→8b)': swap(POOLS['按范式各取一条 6(事先指定)']),
                  '全部 16(8→8b)': swap(ALL16)})
print(f'\n=== 池组合(执行签名聚类 + 数票 + 列名多数票 + 形式规则)===')
print(f'  {"池":<30}{"QM-TS":>7}{"IM-TS":>7}{"随机P@1":>8}{"Pass@K":>8}{"收割率":>7}{"未收割":>7}   vs 旧池 Δ / 95%CI / P')
base = pick_ok(OLD)
for nm, runs in POOLS.items():
    ok = pick_ok(runs)
    p1 = 100 * np.mean([TS[r].mean() for r in runs])
    pk = 100 * np.column_stack([TS[r] for r in runs]).any(1).mean()
    hv = 100 * (100 * ok.mean() - p1) / max(pk - p1, 1e-9)
    lo, hi, pp = ci(ok, base)
    print(f'  {nm:<28}{100*ok.mean():7.2f}{im_of(ok):7.2f}{p1:8.2f}{pk:8.2f}{hv:6.1f}%{pk-100*ok.mean():7.2f}'
          f'   {100*(ok.mean()-base.mean()):+.2f} [{lo:+.2f},{hi:+.2f}] {pp:.0f}%')
    OUT.setdefault('pools', {})[nm] = dict(qm=100 * ok.mean(), im=im_of(ok), p1=p1, passk=pk, harvest=hv,
                                           d_vs_old=100 * (ok.mean() - base.mean()), ci=[lo, hi], p=pp)

full = pick_ok(ALL16)
print('\n  全部 16 条的留一(移除该路线后池成绩的变化,正值 = 移除后反而升高;在 dev 上计算,仅作贡献排序,不作组池依据):')
loo = []
for r in ALL16:
    o = pick_ok([x for x in ALL16 if x != r])
    loo.append((r, 100 * (o.mean() - full.mean())))
for r, d in sorted(loo, key=lambda x: x[1]):
    print(f'    {LABEL[r]:<20} {d:+.2f}')
json.dump(OUT, open(os.path.join(HERE, 'gen2_eval.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出', os.path.join(HERE, 'gen2_eval.json'))
