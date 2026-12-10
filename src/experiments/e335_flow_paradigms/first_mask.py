#!/usr/bin/env python3
"""e335 用户 11-03 首轮(零 GPU):关 think 的 P2 edit / P4 e005 首轮单链四划分都最弱(SParC dev 68.0/69.0、CoSQL dev 59.0/64.8,其余 70–80),
其价值在追问独有正解。预登记规则：首轮投票不计 P2、P4(追问照旧;不同步 ⇒ 不改任何生成，静态复刻即精确)。
对照(只描述):只去 P2、只去 P4、全部轮都去 P2+P4。槽号保持原值(平局按最低槽)。用法:first_mask.py <sparc|cosql> <train|dev>"""
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds, sp = sys.argv[1], sys.argv[2]
if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    from repr_rule import metr
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
    A = [dict(t, cands=t['cands'][:7]) for t in labeled(ds, BR[0].split(','), BR[1])]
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

sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
okv = lambda v: all((o[1] if isinstance(o, tuple) else o) for o in v)


def build(drop_first, drop_all=()):
    T = []
    for t in A:
        dr = set(drop_all) | (set(drop_first) if int(t['tid']) == 0 else set())
        T.append(dict(t, cands=[dict(c, slot=k) for k, c in enumerate(t['cands']) if k not in dr]))
    return S.set_ctx(T)


def score(T):
    W = sel(T); q, im, D = metr(T, [w['ok'] for w in W]); return W, q, im, D


F = [i for i, t in enumerate(A) if int(t['tid']) == 0]
W0, q0, i0, D0 = score(build(()))
f0 = 100 * sum(W0[i]['ok'] for i in F) / len(F)
print(f'######## {ds} {sp}:7 链 QM/IM {q0:.2f}/{i0:.2f} 首轮数票 {f0:.1f}', flush=True)
for nm, df, da in (('★首轮去 P2+P4(预登记)', (2, 4), ()), ('首轮去 P2', (2,), ()), ('首轮去 P4', (4,), ()), ('全部轮去 P2+P4', (), (2, 4))):
    W, q, im, D = score(build(df, da))
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, W)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, W))
    dw = sum(okv(D[d]) and not okv(D0[d]) for d in D0); dl = sum(okv(D0[d]) and not okv(D[d]) for d in D0)
    f = 100 * sum(W[i]['ok'] for i in F) / len(F)
    print(f'  {nm:18s} {q - q0:+.2f}/{im - i0:+.2f}(轮 {w}/{l},对话 {dw}/{dl})首轮数票 {f:.1f}({f - f0:+.1f})', flush=True)
