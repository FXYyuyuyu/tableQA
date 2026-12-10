#!/usr/bin/env python3
"""e335 用户 11-04 新增监控(零 GPU):首轮 / 追问分开报 —— 各链单链正确率、池召回 pass@7(TS 正解是否在 7 条输出里)、数票正确率、
召回→数票转化缺口;失败轮按池内状态分(池无正解 / 一票可翻 / 差 ≥2 票);首轮"池无正解"再按执行结果分：只差投影(列多/列少/列序，行一致)、
gold 用 *、其余。可选额外链：替换槽或作第 8 链，报同一套监控(新链要看召回是否升、数票是否升)。
用法:recall_mon.py <sparc|cosql> <train|dev> [名=运行@槽|8 ...]  例:sgc=e335s_subgoal_cond@8"""
import os, sys, json
from collections import Counter
from itertools import permutations
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds, sp = sys.argv[1], sys.argv[2]; EXTRA = sys.argv[3:]
if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    from repr_rule import metr
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
    A = [dict(t, cands=t['cands'][:7]) for t in labeled(ds, BR[0].split(','), BR[1])]
    def chain(run): return [t['cands'][0] for t in labeled(ds, [run] * 8, 'e334_' + run)]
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
    A = [dict(t, cands=[dict(c, slot=k) for k, c in enumerate(cs)]) for t, cs in zip(base, zip(*[chain(r) for r in BR]))]

sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
FIRST = [int(t['tid']) == 0 for t in A]


def rows(sql, db):
    try:
        e = S.executor.run(sql or '', db)
        return (e.rows, len(e.columns)) if e.status == 'ok' else None
    except Exception: return None


def proj_only(c_sql, g_sql, db):
    """候选与 gold 只差投影：一方的列子集(任意顺序)上行多重集 = 另一方全部行。列 ≤ 6 才枚举。"""
    c, g = rows(c_sql, db), rows(g_sql, db)
    if not c or not g or c[1] == 0 or g[1] == 0 or len(c[0]) != len(g[0]): return False
    def cover(big, small):
        if big[1] < small[1] or big[1] > 6: return False
        tgt = Counter(tuple(r) for r in small[0])
        return any(Counter(tuple(r[i] for i in p) for r in big[0]) == tgt for p in permutations(range(big[1]), small[1]))
    return cover(c, g) or cover(g, c)


def monitor(T, tag):
    W = sel(S.set_ctx(T)); q, im, D = metr(S.set_ctx(T), [w['ok'] for w in W])
    n = len(T[0]['cands'])
    print(f'#### {tag}({n} 链)QM/IM {q:.2f}/{im:.2f}', flush=True)
    for part, msk in (('首轮', True), ('追问', False)):
        I = [i for i, f in enumerate(FIRST) if f == msk]; N = len(I)
        per = ' / '.join(f'{100 * sum(T[i]["cands"][k]["ok"] for i in I) / N:.1f}' for k in range(n))
        rec = 100 * sum(any(c['ok'] for c in T[i]['cands']) for i in I) / N
        vote = 100 * sum(W[i]['ok'] for i in I) / N
        cat = Counter()
        for i in I:
            if W[i]['ok']: continue
            t = T[i]; sig = [(S.exq(c['sql'], t['db']) or {}).get('sig') for c in t['cands']]
            cnt = Counter(s for s in sig if s is not None); w = max(cnt.values()) if cnt else 0
            v = max([cnt[sig[k]] for k, c in enumerate(t['cands']) if c['ok'] and sig[k] is not None] or [0])
            cat['池无正解' if v == 0 else ('一票可翻' if v + 1 >= w else '差≥2票')] += 1
        print(f'  {part}(n={N}):单链 {per}\n    召回 pass@{n} {rec:.1f} | 数票 {vote:.1f} | 召回未转化 {rec - vote:.1f} | 失败 {dict(cat)}', flush=True)
    return W


W0 = monitor(A, f'{ds} {sp} 部署 7 链')
# 首轮池无正解按执行结果分类(只对基线做)
F = [i for i, t in enumerate(A) if FIRST[i] and not any(c['ok'] for c in t['cands'])]
cat = Counter(); DUMP = []
for i in F:
    t = A[i]; g = t['gold']
    star = 'select *' in ' '.join(g.lower().split()) or '.*' in g
    pj = any(proj_only(c['sql'], g, t['db']) for c in t['cands'] if c['sql'])
    k = 'gold 用 *' if star else ('只差投影' if pj else '其余'); cat[k] += 1
    DUMP.append(dict(cat=k, did=str(t['did']), db=t['db'], q=t['q'], gold=g, win=W0[i]['sql'], cands=sorted({c['sql'] for c in t['cands'] if c['sql']})))
for i, t in enumerate(A):                      # 首轮输票(池有正解但数票错)
    if FIRST[i] and not W0[i]['ok'] and any(c['ok'] for c in t['cands']):
        okc = [c for c in t['cands'] if c['ok']]
        DUMP.append(dict(cat='输票', did=str(t['did']), db=t['db'], q=t['q'], gold=t['gold'], win=W0[i]['sql'], nwin=sum(c['sql'] == W0[i]['sql'] for c in t['cands']),
                         ok=okc[0]['sql'], nok=len(okc), slots_ok=[c['slot'] for c in okc], proj=proj_only(W0[i]['sql'], t['gold'], t['db'])))
json.dump(DUMP, open(f'src/experiments/e335_flow_paradigms/first_nocorrect_{ds}_{sp}.json', 'w'), ensure_ascii=False, indent=1)
print(f'  首轮池无正解 {len(F)}:{dict(cat)}(只差投影 = 某候选在列子集上行一致)', flush=True)

for e in EXTRA:
    nm, rest = e.split('='); run, slot = rest.split('@'); X = chain(run)
    k = int(slot)
    T = [dict(t, cands=[dict(c, slot=j) for j, c in enumerate(t['cands'] if k == 8 else t['cands'][:k] + [X[i]] + t['cands'][k + 1:])]
                      + ([dict(X[i], slot=7)] if k == 8 else [])) for i, t in enumerate(A)]
    W = monitor(T, f'{nm}({run} {"作第 8 链" if k == 8 else f"换槽 {k}"})')
    for part, msk in (('首轮', True), ('追问', False)):
        I = [i for i, f in enumerate(FIRST) if f == msk]
        print(f'    {part} 翻对/翻错 {sum(W[i]["ok"] and not W0[i]["ok"] for i in I)}/{sum(W0[i]["ok"] and not W[i]["ok"] for i in I)}', flush=True)
