#!/usr/bin/env python3
"""e335 用户 11-03 第 2–4 点(零 GPU):部署 7 链池(不同步、槽 1 plan1、槽 5 A7 去门控)四划分静态复刻选择。
A. 去门控 vs 带门控 A7(仅 dev 有带门控运行);
B. 逐链：单链、独有正解(7 链中只有它对)、留一 Δ(冗余度);新范式链的独有正解(对 7 链池)与替换各槽 Δ;
C. 首错轮解剖(IM 失败对话的第一个错轮;此前各轮都对，级联不在内):轮次、gold 锚点类、池内有无正解(正确簇票数 vs 胜簇)、胜者与 gold 的子句差异。
用法:pool7.py <sparc|cosql> <train|dev>"""
import os, sys, json, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
import sqlglot
from sqlglot import exp
ds, sp = sys.argv[1], sys.argv[2]
NEW = {'linkfirst': 'lf', 'subgoal': 'sg', 'delta': 'dl'}
NAMES = ['P0 六行+经验', 'P1 plan1', 'P2 edit', 'P3 e170fix', 'P4 e005', 'P5 A7无门控', 'P6 chainrw']

if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    from repr_rule import metr
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
    A = labeled(ds, BR[0].split(','), BR[1])
    pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
    SUF = os.environ.get('SUF', '_th')   # 11-03:'_dm' = 带示例版
    X = {k: [t['cands'][0] for t in labeled(ds, [pre + m + SUF] * 8, 'e334_' + pre + m + SUF)] for m, k in NEW.items() if os.path.exists(f'src/runs/{pre}{m}{SUF}')}
    GATED = None
else:
    sys.path.insert(0, 'src/experiments/e331_divergence_repair')
    from diag import S, labels, prep, metr, NP
    DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
    BR = {'sparc': 'e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2',
          'cosql': 'e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw'}[ds].split(',')
    base = json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if ds == "cosql" else "e329sr"}.json'))

    def _p(a): return a, prep(*a)

    def chain(run):
        tr = {(str(t['dialog_id']), str(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
        raws = [(tr[(str(t['did']), str(t['tid']))], t['db']) for t in base]
        with ProcessPoolExecutor(NP) as ex: P = dict(ex.map(_p, sorted(set(raws)), chunksize=16))
        out = [dict(raw=r, sql=P[(r, db)][0], r4=P[(r, db)][1]) for r, db in raws]
        L = labels(f'{DSN} dev', {(c['sql'], t['gold'], t['db']) for c, t in zip(out, base)})
        for c, t in zip(out, base): c['ok'] = bool(c['sql']) and L.get((c['sql'], t['gold'], t['db']), False)
        return out
    A = [dict(t, cands=list(cs)) for t, cs in zip(base, zip(*[chain(r) for r in BR]))]
    pre = {'sparc': 'e335sd_', 'cosql': 'e335cd_'}[ds]
    SUF = os.environ.get('SUF', '_th')
    X = {k: chain(pre + m + SUF) for m, k in NEW.items() if os.path.exists(f'src/runs/{pre}{m}{SUF}')}
    GATED = chain({'sparc': 'e316r_e179d_opfirst_a7', 'cosql': 'e316c_a7'}[ds])

sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
okv = lambda v: all((o[1] if isinstance(o, tuple) else o) for o in v)


def build(slots):
    """slots:长度 7 的候选来源列表(None = 原链;否则为候选列表)。"""
    T = []
    for i, t in enumerate(A):
        cs = [dict(t['cands'][k] if s is None else s[i], slot=k) for k, s in enumerate(slots)]
        T.append(dict(t, cands=cs))
    return S.set_ctx(T)


def score(T):
    W = sel(T); q, im, D = metr(T, [w['ok'] for w in W]); return W, q, im, D


def delta(W0, D0, q0, i0, W, q, im, D):
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, W)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, W))
    dw = sum(okv(D[d]) and not okv(D0[d]) for d in D0); dl = sum(okv(D0[d]) and not okv(D[d]) for d in D0)
    return f'{q - q0:+.2f}/{im - i0:+.2f}({w}/{l},{dw}/{dl})'


T0 = build([None] * 7); W0, q0, i0, D0 = score(T0); N = len(T0)
print(f'######## {ds} {sp}:7 链(A7 无门控)QM/IM {q0:.2f}/{i0:.2f}', flush=True)
if GATED is not None:
    print(f'  A. 槽 5 换回带门控 A7:{delta(W0, D0, q0, i0, *score(build([None] * 5 + [GATED, None])))}', flush=True)

# B. 逐链
print('  B. 逐链        单链   独有正解  留一 Δ(去掉该链,6 链)', flush=True)
for k in range(7):
    ok = [t['cands'][k]['ok'] for t in T0]
    uniq = sum(t['cands'][k]['ok'] and not any(c['ok'] for j, c in enumerate(t['cands']) if j != k) for t in T0)
    T = S.set_ctx([dict(t, cands=[c for j, c in enumerate(t['cands']) if j != k]) for t in T0])
    print(f'    {NAMES[k]:12s} {100 * sum(ok) / N:5.1f}   {uniq:4d}     {delta(W0, D0, q0, i0, *score(T))}', flush=True)
for m, key in NEW.items():
    if key not in X: continue
    c = X[key]
    uniq = sum(c[i]['ok'] and not any(x['ok'] for x in T0[i]['cands']) for i in range(N))
    reps = f'加为第 8:{delta(W0, D0, q0, i0, *score(build([None] * 7 + [c])))} ' + ' '.join(f'换P{k}:{delta(W0, D0, q0, i0, *score(build([None] * k + [c] + [None] * (6 - k))))}' for k in range(7))
    print(f'    {m:10s} 单链 {100 * sum(x["ok"] for x in c) / N:5.1f} 独有正解 {uniq:3d} | {reps}', flush=True)


# C. 首错轮解剖
def feat(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return set()
    return {'T:' + t.name.lower() for t in a.find_all(exp.Table)} | {'C:' + c.name.lower() for c in a.find_all(exp.Column)}


def parts(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if isinstance(a, (exp.Union, exp.Intersect, exp.Except)): return {'SETOP': type(a).__name__}
    if not isinstance(a, exp.Select): return None
    nz = lambda e: (e.sql(dialect='sqlite').lower() if e is not None else '')
    return {'SELECT': ' , '.join(sorted(nz(e) for e in a.expressions)),
            'FROM': ' '.join(sorted(t.name.lower() for t in a.find_all(exp.Table))),
            'WHERE': nz(a.args.get('where')), 'GROUP': nz(a.args.get('group')) + nz(a.args.get('having')),
            'ORDER': nz(a.args.get('order')) + nz(a.args.get('limit')), 'NEST': str(len(list(a.find_all(exp.Subquery))))}


J = lambda a, b: len(a & b) / max(1, len(a | b))
by = defaultdict(dict)
for i, t in enumerate(T0): by[str(t['did'])][int(t['tid'])] = i
anc = {}
for d, m in by.items():
    for j in m:
        if j == 0: continue
        g = feat(T0[m[j]]['gold']); s = [J(g, feat(T0[m[h]]['gold'])) for h in range(j) if h in m]
        if s: mx = max(s); anc[m[j]] = '无依赖' if mx < 0.2 else ('上一轮' if s[-1] >= mx - 1e-9 else '更早轮')
FE = []
for d, m in by.items():
    for j in sorted(m):
        if not W0[m[j]]['ok']: FE.append(m[j]); break
nd = len(by); print(f'  C. 首错轮:失败对话 {len(FE)}/{nd}', flush=True)
C = Counter(); dep = Counter(); an = Counter(); diff = Counter(); vot = Counter()
for i in FE:
    t = T0[i]; db = t['db']; tid = int(t['tid'])
    dep['首轮' if tid == 0 else f'第{min(tid + 1, 4)}{"+" if tid >= 3 else ""}轮'] += 1
    an[anc.get(i, '首轮')] += 1
    sig = [(S.exq(c['sql'], db) or {}).get('sig') for c in t['cands']]
    cnt = Counter(s for s in sig if s is not None)
    okc = {sig[k] for k, c in enumerate(t['cands']) if c['ok'] and sig[k] is not None}
    if not okc: C['池内无正解'] += 1
    else:
        v = max(cnt[s] for s in okc); top = max(cnt.values())
        C['池内有正解'] += 1; vot[f'{v}v{top}'] += 1
    pw, pg = parts(W0[i]['sql']), parts(t['gold'])
    if pw is None or pg is None or ('SETOP' in pw) != ('SETOP' in pg): diff['结构/集合运算不同或解析失败'] += 1
    elif 'SETOP' in pw: diff['集合运算内部'] += 1
    else:
        dd = [k for k in pw if pw[k] != pg[k]]
        diff['只差 ' + dd[0] if len(dd) == 1 else ('相同(EX/TS 口径差异)' if not dd else '多处(' + '+'.join(dd) + ')' if len(dd) == 2 else '三处以上')] += 1
fmt = lambda c: ', '.join(f'{k} {v}' for k, v in c.most_common())
print(f'    轮次:{fmt(dep)}\n    锚点类:{fmt(an)}\n    {fmt(C)};有正解时(正确簇票 v 胜簇):{fmt(vot)}\n    胜者 vs gold 子句差异:{fmt(diff)}', flush=True)
# 锚点类全体追问:错误率、池内有正解率(回答第 1 点)
for c_ in ('上一轮', '更早轮', '无依赖'):
    idx = [i for i, v in anc.items() if v == c_]
    if idx:
        err = sum(not W0[i]['ok'] for i in idx); p7 = sum(any(c['ok'] for c in T0[i]['cands']) for i in idx)
        fe = sum(i in set(FE) for i in idx)
        print(f'    锚点 {c_}: {len(idx)} 轮 错 {err}({100 * err / len(idx):.1f}%) pass@7 {100 * p7 / len(idx):.1f}% | 其中为首错轮 {fe}', flush=True)
