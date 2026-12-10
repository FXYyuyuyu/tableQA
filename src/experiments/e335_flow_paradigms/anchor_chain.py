#!/usr/bin/env python3
"""e335 用户 11-03 锚点(零 GPU,合理性门):只锚定上一轮 SQL 的链(P2 edit / P5 A7 / P6 chainrw)与完整历史链(P0/P1/P3/P4)
在追问轮按 gold 锚点类(上一轮 / 更早轮 / 无依赖,表+列 Jaccard,同 e322)的单链正确率;
更早轮上的"过度继承":链答案与上一轮 gold 的 Jaccard 高于当前 gold 与上一轮 gold(把上一轮的表列带进来了)。
另测程序定锚(按问句词 Jaccard 选最相近的此前问句)对 gold 锚点标签的准确率。用法:anchor_chain.py <sparc|cosql> <train|dev>"""
import os, sys, json, re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
import sqlglot
from sqlglot import exp
ds, sp = sys.argv[1], sys.argv[2]
NAMES = ['P0 六行+经验', 'P1 plan1', 'P2 edit*', 'P3 e170fix', 'P4 e005', 'P5 A7*', 'P6 chainrw*']   # * = 只锚定上一轮 SQL

if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
    T = [dict(t, cands=t['cands'][:7]) for t in labeled(ds, BR[0].split(','), BR[1])]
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
    T = [dict(t, cands=list(cs)) for t, cs in zip(base, zip(*[chain(r) for r in BR]))]


def feat(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return set()
    return {'T:' + t.name.lower() for t in a.find_all(exp.Table)} | {'C:' + c.name.lower() for c in a.find_all(exp.Column)}


J = lambda a, b: len(a & b) / max(1, len(a | b))
tok = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower())) - set('the a an of in on for to is are what which who how many show list me all and with by please can you tell that those these them it their there'.split())
by = defaultdict(dict)
for i, t in enumerate(T): by[str(t['did'])][int(t['tid'])] = i
cat, anc_turn = {}, {}
for d, m in by.items():
    for j in m:
        if j == 0: continue
        g = feat(T[m[j]]['gold']); s = [J(g, feat(T[m[h]]['gold'])) for h in range(j) if h in m]
        if not s: continue
        mx = max(s); cat[m[j]] = '无依赖' if mx < 0.2 else ('上一轮' if s[-1] >= mx - 1e-9 else '更早轮')
        anc_turn[m[j]] = max(range(len(s)), key=lambda h: (s[h], h))
print(f'######## {ds} {sp} 追问单链正确率(按 gold 锚点类)', flush=True)
C = ('上一轮', '更早轮', '无依赖')
idx = {c: [i for i, v in cat.items() if v == c] for c in C}
print('    ' + ' ' * 12 + '  '.join(f'{c}(n={len(idx[c])})' for c in C) + '   更早轮−上一轮   更早轮过度继承', flush=True)
for k in range(7):
    acc = {c: 100 * sum(T[i]['cands'][k]['ok'] for i in idx[c]) / max(1, len(idx[c])) for c in C}
    oc = 0
    for i in idx['更早轮']:
        t = T[i]; c = t['cands'][k]
        if c['ok']: continue
        prev = T[by[str(t['did'])][int(t['tid']) - 1]]['gold']
        oc += J(feat(c['sql']), feat(prev)) > J(feat(t['gold']), feat(prev)) + 1e-9
    print(f'    {NAMES[k]:12s} ' + '  '.join(f'{acc[c]:9.1f}' for c in C) + f'   {acc["更早轮"] - acc["上一轮"]:+8.1f}       {oc:3d}', flush=True)
# 程序定锚:按问句词 Jaccard 选此前最相近的问句(并列取最近)
hit = defaultdict(lambda: [0, 0])
for i, c in cat.items():
    t = T[i]; m = by[str(t['did'])]; j = int(t['tid'])
    qs = [J(tok(t['q']), tok(T[m[h]]['q'])) for h in range(j)]
    pick = max(range(j), key=lambda h: (qs[h], h))
    hit[c][0] += pick == anc_turn[i]; hit[c][1] += 1
    hit['全部'][0] += pick == anc_turn[i]; hit['全部'][1] += 1
print('  程序定锚(问句词 Jaccard)选中 gold 锚点轮:' + ', '.join(f'{c} {100 * a / max(1, b):.1f}%(n={b})' for c, (a, b) in hit.items()), flush=True)
