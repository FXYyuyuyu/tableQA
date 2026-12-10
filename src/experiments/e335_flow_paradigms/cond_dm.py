#!/usr/bin/env python3
"""e335 用户 11-04 第 2 点:条件化示例(首轮关、追问开)的静态近似 —— 新链 = 无示例版 _th 的首轮 + 带示例版 _dm 的追问。
近似处：真条件化运行的追问历史是 _th 首轮，这里追问输出来自 _dm 自身首轮之后(首轮两版不同的对话占少数，dev 首轮 _dm 本身更差，真运行应不差于近似)。
其余同 multi_dm.py(清单不变，另报首轮 / 追问数票)。原说明:
用户 11-03 第 4 点(零 GPU):带示例版 linkfirst_dm / subgoal_dm 的入池方式，部署 7 链池(不同步、槽 1 plan1、A7 无门控)静态复刻选择。
方式在 train 上预登记(两 train 都 QM、IM 双正的单项 + 由它们拼成的不超过 8 链的组合),dev 照同一清单报告，不在 dev 上另挑。
记法:sg8 = subgoal_dm 作第 8 链;sg→P6 = 替换槽 6(占该槽位次);lf 同理。用法:multi_dm.py <sparc|cosql> <train|dev>"""
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds, sp = sys.argv[1], sys.argv[2]
NEW = {'lf': 'linkfirst', 'sg': 'subgoal'}
# (替换 {槽: 链}, 追加 [链])
OPTS = [({}, ['sg']), ({}, ['lf']), ({6: 'sg'}, []), ({4: 'sg'}, []), ({3: 'sg'}, []), ({3: 'lf'}, []),
        ({6: 'sg'}, ['lf']), ({4: 'sg'}, ['lf']), ({3: 'sg'}, ['lf']), ({3: 'lf'}, ['sg']), ({3: 'lf', 4: 'sg'}, []), ({3: 'lf', 6: 'sg'}, [])]

if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    from repr_rule import metr
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
    A = labeled(ds, BR[0].split(','), BR[1])
    pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
    def chain(run): return [t['cands'][0] for t in labeled(ds, [run] * 8, 'e334_' + run)]
    FT = [int(t['tid']) == 0 for t in A]
    X = {k: [a if f else b for a, b, f in zip(chain(pre + m + '_th'), chain(pre + m + '_dm'), FT)] for k, m in NEW.items()}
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
    FT = [int(t['tid']) == 0 for t in A]
    X = {k: [a if f else b for a, b, f in zip(chain(pre + m + '_th'), chain(pre + m + '_dm'), FT)] for k, m in NEW.items()}

sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
okv = lambda v: all((o[1] if isinstance(o, tuple) else o) for o in v)


def build(rep, add):
    T = []
    for i, t in enumerate(A):
        cs = [dict(X[rep[k]][i] if k in rep else t['cands'][k], slot=k) for k in range(7)] + [dict(X[x][i], slot=7 + j) for j, x in enumerate(add)]
        T.append(dict(t, cands=cs))
    return S.set_ctx(T)


def score(T):
    W = sel(T); q, im, D = metr(T, [w['ok'] for w in W]); return W, q, im, D


W0, q0, i0, D0 = score(build({}, []))
for k, v in X.items(): print(f'  {k}_cond 单链 {100 * sum(c["ok"] for c in v) / len(v):.1f}', flush=True)
print(f'######## {ds} {sp}:7 链 {q0:.2f}/{i0:.2f}', flush=True)
for rep, add in OPTS:
    if not set(rep.values()) | set(add) <= set(X): continue
    W, q, im, D = score(build(rep, add))
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, W)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, W))
    dw = sum(okv(D[d]) and not okv(D0[d]) for d in D0); dl = sum(okv(D0[d]) and not okv(D[d]) for d in D0)
    name = ' '.join([f'{v}→P{k}' for k, v in sorted(rep.items())] + [f'{x}8' for x in add])
    fw = sum(y['ok'] and not x['ok'] for x, y, f in zip(W0, W, FT) if f); fl = sum(x['ok'] and not y['ok'] for x, y, f in zip(W0, W, FT) if f)
    print(f'  {name:16s} {7 + len(add)} 链 {q - q0:+.2f}/{im - i0:+.2f}({w}/{l},{dw}/{dl})首轮 {fw}/{fl} 追问 {w - fw}/{l - fl}', flush=True)
