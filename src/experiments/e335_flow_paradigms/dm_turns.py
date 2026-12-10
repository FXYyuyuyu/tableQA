#!/usr/bin/env python3
"""e335(零 GPU):dev 上 linkfirst / subgoal 无示例(_th)与带示例(_dm)单链按首轮 / 追问拆分，以及 7 链池加入后首轮数票的变化。用法:dm_turns.py <sparc|cosql>"""
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, labels, prep, NP
ds = sys.argv[1]; DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
BR = {'sparc': 'e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2',
      'cosql': 'e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw'}[ds].split(',')
base = json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if ds == "cosql" else "e329sr"}.json'))
pre = {'sparc': 'e335sd_', 'cosql': 'e335cd_'}[ds]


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
F = [i for i, t in enumerate(base) if int(t['tid']) == 0]; U = [i for i, t in enumerate(base) if int(t['tid']) > 0]
pct = lambda c, I: 100 * sum(c[i]['ok'] for i in I) / len(I)


def vote(extra):
    T = S.set_ctx([dict(t, cands=[dict(c, slot=k) for k, c in enumerate(A[i] + ([extra[i]] if extra else []))]) for i, t in enumerate(base)])
    W = [S.select(t, prune=False, use_route=False) for t in T]
    return 100 * sum(W[i]['ok'] for i in F) / len(F), 100 * sum(W[i]['ok'] for i in U) / len(U)


f0, u0 = vote(None)
print(f'######## {ds} dev 7 链池数票 首轮 {f0:.1f} 追问 {u0:.1f}', flush=True)
for m in ('linkfirst', 'subgoal'):
    for v in ('th', 'dm'):
        c = chain(f'{pre}{m}_{v}'); f, u = vote(c)
        print(f'  {m}_{v}:单链 首轮 {pct(c, F):.1f} 追问 {pct(c, U):.1f} | 作第 8 链后数票 首轮 {f:.1f}({f - f0:+.1f}) 追问 {u:.1f}({u - u0:+.1f})', flush=True)
