#!/usr/bin/env python3
"""e335 J5(零 GPU):槽 7 新链的天花板。部署 7 链池(不同步、plan1、A7 无门控)静态复刻选择上加一条"永远对"的第 8 链(= gold),
全部轮 / 只首轮 / 只追问，对 7 链 Δ QM/IM;再按"正确簇票数 v 与胜簇 w"报失败轮分布(一票可翻 = v + 1 ≥ w)。
任何真实新链的增益 ≤ 天花板 × 它在可翻轮上的正确率 − 它造成的翻错。用法:oracle8.py <sparc|cosql>"""
import os, sys, json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, labels, prep, metr, NP
ds = sys.argv[1]; DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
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


A = [list(cs) for cs in zip(*[chain(r) for r in BR])]
with ProcessPoolExecutor(NP) as ex: G = list(ex.map(prep, [t['gold'] for t in base], [t['db'] for t in base], chunksize=16))
GOLD = [dict(raw=t['gold'], sql=g[0], r4=g[1], ok=True) for t, g in zip(base, G)]
sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
okv = lambda v: all((o[1] if isinstance(o, tuple) else o) for o in v)


def run(use):
    T = S.set_ctx([dict(t, cands=[dict(c, slot=k) for k, c in enumerate(A[i] + ([GOLD[i]] if use(t) else []))]) for i, t in enumerate(base)])
    W = sel(T); q, im, D = metr(T, [w['ok'] for w in W]); return T, W, q, im, D


T0, W0, q0, i0, D0 = run(lambda t: False)
print(f'######## {ds} dev 7 链 QM/IM {q0:.2f}/{i0:.2f}', flush=True)
for nm, use in (('全部轮', lambda t: True), ('只首轮', lambda t: int(t['tid']) == 0), ('只追问', lambda t: int(t['tid']) > 0)):
    T, W, q, im, D = run(use)
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, W)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, W))
    dw = sum(okv(D[d]) and not okv(D0[d]) for d in D0)
    print(f'  天花板(第 8 链 = gold,{nm}):{q - q0:+.2f}/{im - i0:+.2f}(轮 {w}/{l},对话 +{dw})', flush=True)
# 失败轮的正确簇票数分布
C = Counter(); F = Counter()
for i, t in enumerate(T0):
    if W0[i]['ok']: continue
    sig = [(S.exq(c['sql'], t['db']) or {}).get('sig') for c in t['cands']]
    cnt = Counter(s for s in sig if s is not None); w = max(cnt.values()) if cnt else 0
    v = max([cnt[sig[k]] for k, c in enumerate(t['cands']) if c['ok'] and sig[k] is not None] or [0])
    key = '池无正解' if v == 0 else ('一票可翻(v+1≥w)' if v + 1 >= w else '差 ≥2 票')
    (F if int(t['tid']) == 0 else C)[key] += 1
fmt = lambda c: ', '.join(f'{k} {v}' for k, v in c.most_common())
print(f'  失败轮(首轮):{fmt(F)}\n  失败轮(追问):{fmt(C)}', flush=True)
# 失败对话里只错一轮的(修好这一轮该对话即对):位置(首轮 / 追问)× 池内状态;首轮全对的静态 IM 上界(不含级联恢复)
from collections import defaultdict
dlg = defaultdict(list)
for i, t in enumerate(T0): dlg[str(t['did'])].append(i)
one = Counter(); nfail = 0; nerr = []
for d, I in dlg.items():
    bad = [i for i in I if not W0[i]['ok']]
    if not bad: continue
    nfail += 1; nerr.append(len(bad))
    if len(bad) == 1:
        i = bad[0]; t = T0[i]
        sig = [(S.exq(c['sql'], t['db']) or {}).get('sig') for c in t['cands']]
        cnt = Counter(s for s in sig if s is not None); w = max(cnt.values()) if cnt else 0
        v = max([cnt[sig[k]] for k, c in enumerate(t['cands']) if c['ok'] and sig[k] is not None] or [0])
        one[('首轮' if int(t['tid']) == 0 else '追问') + '/' + ('池无正解' if v == 0 else ('一票可翻' if v + 1 >= w else '差≥2票'))] += 1
print(f'  失败对话 {nfail}/{len(dlg)},每个失败对话平均错 {sum(nerr) / max(1, nfail):.2f} 轮;只错一轮 {sum(one.values())}:{fmt(one)}', flush=True)
first_fix = sum(1 for d, I in dlg.items() if any(not W0[i]['ok'] for i in I) and all(W0[i]['ok'] for i in I if int(T0[i]['tid']) > 0))
print(f'  首轮全对的静态 IM 上界:+{first_fix} 对话(+{100 * first_fix / len(dlg):.2f});对 Rose 差距 SParC 2 / CoSQL 5 对话', flush=True)
