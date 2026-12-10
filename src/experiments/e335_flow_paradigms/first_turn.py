#!/usr/bin/env python3
"""e335 用户 11-03 第 3 点(零 GPU):首轮解剖。部署 7 链池(不同步、槽 1 plan1、A7 无门控)复刻选择，四划分。
首轮 = 单轮 Text-to-SQL;SParC dev 逐轮对 Rose 只在首轮落后(TS 81.5 vs 82.9、EX 83.4 vs 86.5)。
报:数票 / 最强单链 / pass@7;错轮分 池内无正解 / 有正解(正确簇票 v 胜簇);胜者 vs gold 子句差异;投影细分(gold * / 预测 * / 多列 / 少列 / COUNT)。
用法:first_turn.py <sparc|cosql> <train|dev>"""
import os, sys, json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
import sqlglot
from sqlglot import exp
ds, sp = sys.argv[1], sys.argv[2]

if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
    A = [dict(t, cands=t['cands'][:7]) for t in labeled(ds, BR[0].split(','), BR[1])]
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
    A = [dict(t, cands=[dict(c, slot=k) for k, c in enumerate(cs)]) for t, cs in zip(base, zip(*[chain(r) for r in BR]))]

T = S.set_ctx(A); W = [S.select(t, prune=False, use_route=False) for t in T]
F = [i for i, t in enumerate(T) if int(t['tid']) == 0]
n = len(F); vote = sum(W[i]['ok'] for i in F)
single = [sum(T[i]['cands'][k]['ok'] for i in F) for k in range(7)]
p7 = sum(any(c['ok'] for c in T[i]['cands']) for i in F)
print(f'######## {ds} {sp} 首轮 {n} 轮:数票 {100 * vote / n:.1f} 最强单链 {100 * max(single) / n:.1f}(各链 ' +
      ' '.join(f'{100 * s / n:.1f}' for s in single) + f')pass@7 {100 * p7 / n:.1f}', flush=True)


def parts(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if isinstance(a, (exp.Union, exp.Intersect, exp.Except)): return {'SETOP': type(a).__name__}
    if not isinstance(a, exp.Select): return None
    nz = lambda e: (e.sql(dialect='sqlite').lower() if e is not None else '')
    return {'SELECT': ' , '.join(sorted(nz(e) for e in a.expressions)), 'DISTINCT': str(bool(a.args.get('distinct'))),
            'FROM': ' '.join(sorted(t.name.lower() for t in a.find_all(exp.Table))),
            'WHERE': nz(a.args.get('where')), 'GROUP': nz(a.args.get('group')) + nz(a.args.get('having')),
            'ORDER': nz(a.args.get('order')) + nz(a.args.get('limit')), 'NEST': str(len(list(a.find_all(exp.Subquery)))), '_a': a}


def proj(pw, pg):
    sw, sg = pw['_a'].expressions, pg['_a'].expressions
    star = lambda L: any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in L)
    if star(sg) and not star(sw): return 'gold * / 预测列名'
    if star(sw) and not star(sg): return '预测 * / gold 列名'
    cnt = lambda L: any(isinstance(x, exp.Count) for e in L for x in e.find_all(exp.Count))
    if cnt(sg) != cnt(sw): return 'COUNT 有无不同'
    if len(sw) > len(sg): return '预测多列'
    if len(sw) < len(sg): return '预测少列'
    return '列数相同、列不同'


C = Counter(); vot = Counter(); diff = Counter(); pj = Counter()
for i in F:
    if W[i]['ok']: continue
    t = T[i]; db = t['db']
    sig = [(S.exq(c['sql'], db) or {}).get('sig') for c in t['cands']]
    cnt = Counter(s for s in sig if s is not None)
    okc = {sig[k] for k, c in enumerate(t['cands']) if c['ok'] and sig[k] is not None}
    if not okc: C['池内无正解'] += 1
    else:
        C['池内有正解'] += 1; vot[f'{max(cnt[s] for s in okc)}v{max(cnt.values())}'] += 1
    pw, pg = parts(W[i]['sql']), parts(t['gold'])
    if pw is None or pg is None or ('SETOP' in pw) != ('SETOP' in pg): diff['结构/集合运算不同或解析失败'] += 1; continue
    if 'SETOP' in pw: diff['集合运算内部'] += 1; continue
    dd = [k for k in pw if k != '_a' and pw[k] != pg[k]]
    lab = '只差 ' + dd[0] if len(dd) == 1 else ('相同写法(TS 区分)' if not dd else '+'.join(dd) if len(dd) == 2 else '三处以上')
    diff[lab] += 1
    if 'SELECT' in dd: pj[proj(pw, pg)] += 1
fmt = lambda c: ', '.join(f'{k} {v}' for k, v in c.most_common())
err = n - vote
print(f'  错 {err} 轮:{fmt(C)}\n  有正解时(正确簇票 v 胜簇):{fmt(vot)}\n  胜者 vs gold:{fmt(diff)}\n  涉及 SELECT 的细分:{fmt(pj)}', flush=True)
