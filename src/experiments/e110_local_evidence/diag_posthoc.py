#!/usr/bin/env python3
"""e110 事后诊断(探索性,不作结论依据):预注册的局部证据为什么够不着"次簇才对"的筛选范围分歧。"""
import json, os, re, sys, io, contextlib
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, 'e110_evidence.py')
src = open(EV, encoding='utf-8').read()
E = {'__name__': 'e110_ev', '__file__': EV}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:src.index('# ---------------- 评测 ----------------')], 'e110_ev', 'exec'), E)
R, TS, P, POS = E['R'], E['TS'], E['P'], E['POS']
clusters, rep, KEY, state, diff, prev_state, usage, decisions = (E[k] for k in
    ('clusters', 'rep', 'KEY', 'state', 'diff', 'prev_state', 'usage', 'decisions'))
cue_class, parse, atoms_of, neg_of, q_replace = (E[k] for k in ('cue_class', 'parse', 'atoms_of', 'neg_of', 'q_replace'))
NEG_CUES, NEG_ON, E1_INH_ON, E2_INH_ON = E['NEG_CUES'], E['NEG_ON'], E['E1_INH_ON'], E['E2_INH_ON']

rows = []
for t in range(len(R)):
    gcl = clusters(t)
    if len(gcl) < 2: continue
    r = R[t]; db = r['db_id']; q = r['question']; ql = q.lower()
    order = sorted(gcl, key=KEY(gcl), reverse=True); j = rep(gcl[order[1]], t); w = P[t]
    wsql, jsql = r['cands'][w]['sql'], r['cands'][j]['sql']
    W, C = state(wsql, db), state(jsql, db)
    if W is None or C is None: continue
    L = diff(W, C, prev_state(t), q, r['turn_id'])
    dec, _ = decisions(W, C, L, usage(wsql, db), usage(jsql, db))
    if '筛选范围' not in dec: continue
    wok, jok = bool(TS[t][w]), bool(TS[t][j])
    out = '胜出对' if wok and not jok else ('次簇对' if jok and not wok else ('都对' if wok else '都错'))
    tp = POS.get((r['dialog_id'], r['turn_id'] - 1)); prev_sql = R[tp]['cands'][P[tp]]['sql'] if tp is not None else None
    wa, ja, pa = parse(wsql, db), parse(jsql, db), (parse(prev_sql, db) if prev_sql else None)
    cls = cue_class(q)
    # 子决策
    sub = []
    for s in L.get('条件范围', []): sub.append('条件:' + s)
    for s in L.get('集合嵌套', []): sub.append('集合:' + s)
    if 'JOIN' in L: sub.append('JOIN:' + L['JOIN'][0])
    # E1 原因
    wneg, jneg, pneg = neg_of(wa), neg_of(ja), neg_of(pa)
    if wneg == jneg: e1 = '两侧否定状态相同'
    else:
        qneg = any(re.search(NEG_CUES[k], ql) for k in NEG_ON); qany = any(re.search(p_, ql) for p_ in NEG_CUES.values())
        if qneg: e1 = '投票:问句否定线索'
        elif pneg and cls in E1_INH_ON: e1 = '投票:继承前轮否定'
        elif not qany and not pneg: e1 = '投票:期望无否定'
        elif qany: e1 = '未投:只有未启用的否定词(如 no)'
        else: e1 = f'未投:前轮有否定但追问类别={cls}'
    # E2 原因
    if pa is None: e2 = '无前一轮'
    else:
        Pset = {s for s, _, _ in atoms_of(pa)}
        if not Pset: e2 = '前一轮无 WHERE'
        else:
            iw = Pset & {s for s, _, _ in atoms_of(wa)}; ij = Pset & {s for s, _, _ in atoms_of(ja)}
            if iw == ij: e2 = '两侧继承前轮条件相同'
            else:
                rp_ = q_replace(q, pa, db); wall, jall = iw == Pset, ij == Pset
                if wall == jall: e2 = '两侧都只部分继承'
                elif cls in E2_INH_ON and not rp_: e2 = '投票:细化/回指/only 应继承'
                elif cls in E2_INH_ON and rp_: e2 = '未投:细化类但问句提到新取值'
                elif cls == 'replace' and rp_: e2 = '投票:替换类应丢弃'
                elif cls == 'replace': e2 = '未投:替换类但问句未提新取值'
                else: e2 = f'未投:追问类别={cls} 未启用'
    rows.append(dict(t=t, out=out, cls=cls, sub=sub, e1=e1, e2=e2, q=q, prev=prev_sql, w=wsql, j=jsql,
                     dialog=r['dialog_id'], turn=r['turn_id']))

print(f'筛选范围分歧对 {len(rows)};结果 {dict(Counter(x["out"] for x in rows))}')
def tab(key, title):
    print(f'\n=== {title} ===')
    cats = sorted({x[key] for x in rows})
    print(f"  {'':<34}{'胜出对':>6}{'次簇对':>7}{'都错':>6}{'都对':>6}")
    for c in cats:
        cc = Counter(x['out'] for x in rows if x[key] == c)
        print(f"  {c:<34}{cc['胜出对']:>6}{cc['次簇对']:>7}{cc['都错']:>6}{cc['都对']:>6}")
tab('e1', 'E1 否定证据的状态 × 结果')
tab('e2', 'E2 继承证据的状态 × 结果')
tab('cls', '追问类别 × 结果')
subc = defaultdict(Counter)
for x in rows:
    for s in x['sub']: subc[s][x['out']] += 1
print('\n=== 筛选范围内部的子决策 × 结果(多标签)===')
print(f"  {'':<34}{'胜出对':>6}{'次簇对':>7}{'都错':>6}")
for s, cc in sorted(subc.items(), key=lambda kv: -sum(kv[1].values())):
    print(f"  {s:<34}{cc['胜出对']:>6}{cc['次簇对']:>7}{cc['都错']:>6}")
print('\n=== 次簇才对的筛选范围分歧(逐条)===')
for x in [x for x in rows if x['out'] == '次簇对']:
    print(f"\n[{x['dialog']}-{x['turn']}] 类别={x['cls']}  子决策={x['sub']}  E1={x['e1']}  E2={x['e2']}")
    print(f"  Q  : {x['q']}")
    if x['prev']: print(f"  前轮: {x['prev'][:130]}")
    print(f"  胜出: {x['w'][:130]}")
    print(f"  次簇: {x['j'][:130]}")
json.dump(rows, open(os.path.join(HERE, 'diag_posthoc.json'), 'w'), ensure_ascii=False, indent=1)
