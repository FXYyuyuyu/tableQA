#!/usr/bin/env python3
"""e337(零 GPU):载入部署 7 链池(不同步、槽 1 plan1、槽 5 A7 无门控、槽 7 空)+ 储备链(e335 三范式 _th/_dm),四划分,存 pickle。
与 e335 pool7.py 同一套运行与标签缓存。用法:load.py <sparc|cosql> <train|dev>"""
import os, sys, json, pickle
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds, sp = sys.argv[1], sys.argv[2]
RES = ['linkfirst_th', 'subgoal_th', 'delta_th', 'linkfirst_dm', 'subgoal_dm']
OUT = f'src/experiments/e337_dynamic_pool/pool_{ds}_{sp}.pkl'

if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
    A = labeled(ds, BR[0].split(','), BR[1])
    for t in A: t['cands'] = t['cands'][:7]
    pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
    X = {m: [t['cands'][0] for t in labeled(ds, [pre + m] * 8, 'e334_' + pre + m)] for m in RES if os.path.exists(f'src/runs/{pre}{m}')}
else:
    sys.path.insert(0, 'src/experiments/e331_divergence_repair')
    from diag import S, labels, prep, NP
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
    A = S.set_ctx([dict(t, cands=list(cs)) for t, cs in zip(base, zip(*[chain(r) for r in BR]))])
    pre = {'sparc': 'e335sd_', 'cosql': 'e335cd_'}[ds]
    X = {m: chain(pre + m) for m in RES if os.path.exists(f'src/runs/{pre}{m}')}

keep = ('did', 'tid', 'q', 'db', 'gold', 'ctx')
P = []
for i, t in enumerate(A):
    d = {k: t.get(k) for k in keep}
    d['cands'] = [dict(raw=c.get('raw'), sql=c['sql'], r4=c.get('r4', False), ok=c['ok'], slot=k) for k, c in enumerate(t['cands'])]
    d['X'] = {m: dict(raw=X[m][i].get('raw'), sql=X[m][i]['sql'], r4=X[m][i].get('r4', False), ok=X[m][i]['ok']) for m in X}
    P.append(d)
pickle.dump(P, open(OUT, 'wb'))
print(f'{ds} {sp}: {len(P)} 轮, 储备 {list(X)} -> {OUT}', flush=True)
