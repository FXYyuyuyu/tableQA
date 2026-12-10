#!/usr/bin/env python3
"""e335(零 GPU):7 链底池(不同步、槽 1 plan1)之上同时加入多条新范式链(槽 7、8、…),四划分静态复刻选择，对 7 链 Δ QM/IM。
检验"加一条只能翻平局"之外，两三条去相关链合起来能否成为可翻盘的票。用法:multi.py <sparc|cosql> <train|dev>"""
import os, sys, json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds, sp = sys.argv[1], sys.argv[2]
EX = {'lf': 'linkfirst', 'sg': 'subgoal', 'dl': 'delta'}
COMBOS = [['lf'], ['sg'], ['dl'], ['lf', 'sg'], ['lf', 'dl'], ['sg', 'dl'], ['lf', 'sg', 'dl']]

if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    from repr_rule import metr
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e179_opfirst_a7,e147_chainrw_v2,e147_compedit', 'e335u_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335u_ct')}[ds]
    A = labeled(ds, BR[0].split(','), BR[1])
    pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
    X = {k: [t['cands'][0] for t in labeled(ds, [pre + m + '_th'] * 8, 'e334_' + pre + m + '_th')] for k, m in EX.items()}
else:
    sys.path.insert(0, 'src/experiments/e331_divergence_repair')
    from diag import S, labels, prep, metr, NP
    DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
    BR = {'sparc': 'e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e316r_e179d_opfirst_a7,e316r_e142_chainrw_bankv2',
          'cosql': 'e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e316c_a7,e316c_chainrw'}[ds].split(',')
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
    A = [dict(t, cands=[dict(c, slot=k) for k, c in enumerate(cs)] + [None]) for t, cs in zip(base, zip(*[chain(r) for r in BR]))]
    pre = {'sparc': 'e335sd_', 'cosql': 'e335cd_'}[ds]
    X = {k: chain(pre + m + '_th') for k, m in EX.items()}

sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]


def build(keys):
    T = []
    for i, t in enumerate(A):
        cs = [dict(c, slot=k) for k, c in enumerate(t['cands'][:7])] + [dict(X[x][i], slot=7 + j) for j, x in enumerate(keys)]
        T.append(dict(t, cands=cs))
    return S.set_ctx(T)


T0 = build([]); W0 = sel(T0); q0, i0, D0 = metr(T0, [w['ok'] for w in W0])
print(f'{ds} {sp} 7 链 {q0:.2f}/{i0:.2f}', flush=True)
for ks in COMBOS:
    T = build(ks); W = sel(T); q, im, D = metr(T, [w['ok'] for w in W])
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, W)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, W))
    ok_ = lambda v: all((o[1] if isinstance(o, tuple) else o) for o in v)
    dw = sum(ok_(D[d]) and not ok_(D0[d]) for d in D0); dl = sum(ok_(D0[d]) and not ok_(D[d]) for d in D0)
    print(f'  +{"+".join(ks):10s} {len(ks) + 7} 链 {q - q0:+.2f}/{im - i0:+.2f}({w}/{l},{dw}/{dl})', flush=True)
