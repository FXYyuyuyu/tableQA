#!/usr/bin/env python3
"""e335 用户 11-04 第 2 点 CoSQL 单独 ablation(零 GPU,诊断):带示例单链增益(_dm − _th,subgoal+linkfirst 合计)在 CoSQL 上为何消失。
三个假设各给一个分层，同时对照 SParC(同划分):
  H-风格   标注风格：示例库与 gold 习惯不一致 → (a) 带示例版的新错误里"只差投影"占比;(b) 示例 SQL 与 gold 的投影习惯差(SELECT * / DISTINCT / 列数)
  H-上下文 对话上下文粒度：按问句词数、轮次深度、是否含指代词分层
  H-schema schema 复杂度：按库表数、gold 用表数分层
只用追问轮(条件化方案首轮不给示例)。用法:cosql_abl.py <sparc|cosql> <train|dev>"""
import os, sys, re, json
from collections import Counter, defaultdict
from itertools import permutations
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds, sp = sys.argv[1], sys.argv[2]
if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
    LAB = {}; T = None
    for m in ('subgoal', 'linkfirst'):
        for v in ('th', 'dm'):
            X = labeled(ds, [pre + f'{m}_{v}'] * 8, 'e334_' + pre + f'{m}_{v}'); T = T or X
            LAB[(m, v)] = [(t['cands'][0]['ok'], t['cands'][0]['sql']) for t in X]
else:
    sys.path.insert(0, 'src/experiments/e331_divergence_repair')
    from diag import S, labels, prep
    DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
    T = json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if ds == "cosql" else "e329sr"}.json'))
    pre = {'sparc': 'e335sd_', 'cosql': 'e335cd_'}[ds]; LAB = {}
    for m in ('subgoal', 'linkfirst'):
        for v in ('th', 'dm'):
            tr = {(str(t['dialog_id']), str(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{pre}{m}_{v}/traces.jsonl'))}
            P = [prep(tr[(str(t['did']), str(t['tid']))], t['db'])[0] for t in T]
            L = labels(f'{DSN} dev', {(s, t['gold'], t['db']) for s, t in zip(P, T)})
            LAB[(m, v)] = [(bool(s) and L.get((s, t['gold'], t['db']), False), s) for s, t in zip(P, T)]
NT = {}
for f in ('data/sparc/tables.json', 'data/cosql/tables.json', 'data/cosql_dataset/tables.json'):
    if os.path.exists(f):
        for d in json.load(open(f)): NT[d['db_id']] = len(d['table_names_original'])
I = [i for i, t in enumerate(T) if int(t['tid']) > 0]
toks = lambda s: re.findall(r"[a-z0-9']+", (s or '').lower())
PRON = re.compile(r"\b(those|these|them|they|that|this|it|its|their|ones?|same|also|above|previous|among)\b", re.I)


def gtabs(sql):
    return len(set(re.findall(r'\b(?:from|join)\s+([a-z_0-9]+)', (sql or '').lower())))


def rows(sql, db):
    try:
        e = S.executor.run(sql or '', db); return (e.rows, len(e.columns)) if e.status == 'ok' else None
    except Exception: return None


def proj_only(c_sql, g_sql, db):
    c, g = rows(c_sql, db), rows(g_sql, db)
    if not c or not g or c[1] == 0 or g[1] == 0 or len(c[0]) != len(g[0]): return False
    def cover(big, small):
        if big[1] < small[1] or big[1] > 6: return False
        tgt = Counter(tuple(r) for r in small[0])
        return any(Counter(tuple(r[i] for i in p) for r in big[0]) == tgt for p in permutations(range(big[1]), small[1]))
    return cover(c, g) or cover(g, c)


def gain(idx):
    w = l = 0
    for m in ('subgoal', 'linkfirst'):
        th, dm = LAB[(m, 'th')], LAB[(m, 'dm')]
        w += sum(dm[i][0] and not th[i][0] for i in idx); l += sum(th[i][0] and not dm[i][0] for i in idx)
    return w, l, 100 * (w - l) / max(1, 2 * len(idx))


def strata(nm, key):
    G = defaultdict(list)
    for i in I: G[key(T[i], i)].append(i)
    out = []
    for k in sorted(G):
        w, l, g = gain(G[k]); out.append(f'{k}(n={len(G[k])}) {w}/{l} {g:+.1f}')
    print(f'  {nm}:' + ' | '.join(out), flush=True)


print(f'######## {ds} {sp} 追问 {len(I)} 轮;增益 = 两链合计 错→对/对→错 净(每链每轮 %)', flush=True)
w, l, g = gain(I); print(f'  总计 {w}/{l} {g:+.1f}', flush=True)
# H-上下文
strata('问句词数', lambda t, i: '≤6' if len(toks(t['q'])) <= 6 else ('7–12' if len(toks(t['q'])) <= 12 else '>12'))
strata('轮次', lambda t, i: str(min(int(t['tid']), 3)) + ('+' if int(t['tid']) >= 3 else ''))
strata('含指代词', lambda t, i: '有' if PRON.search(t['q']) else '无')
# H-schema
strata('库表数', lambda t, i: '≤4' if NT.get(t['db'], 0) <= 4 else ('5–8' if NT.get(t['db'], 0) <= 8 else '>8'))
strata('gold 用表数', lambda t, i: str(min(gtabs(t['gold']), 3)) + ('+' if gtabs(t['gold']) >= 3 else ''))
# H-风格:带示例版"对→错"与"仍错"里只差投影的比例(对照无示例版自己的错)
for m in ('subgoal', 'linkfirst'):
    th, dm = LAB[(m, 'th')], LAB[(m, 'dm')]
    brk = [i for i in I if th[i][0] and not dm[i][0]]; fix = [i for i in I if dm[i][0] and not th[i][0]]
    wd = [i for i in I if not dm[i][0]]; wt = [i for i in I if not th[i][0]]
    pd = sum(proj_only(dm[i][1], T[i]['gold'], T[i]['db']) for i in wd); pt = sum(proj_only(th[i][1], T[i]['gold'], T[i]['db']) for i in wt)
    pb = sum(proj_only(dm[i][1], T[i]['gold'], T[i]['db']) for i in brk)
    print(f'  {m}:错轮只差投影 th {pt}/{len(wt)}({100 * pt / max(1, len(wt)):.0f}%)→ dm {pd}/{len(wd)}({100 * pd / max(1, len(wd)):.0f}%);'
          f'dm 打错的 {len(brk)} 轮里只差投影 {pb}', flush=True)
star = lambda s: bool(re.search(r'select\s+(distinct\s+)?(\w+\.)?\*', (s or '').lower()))
dis = lambda s: 'distinct' in (s or '').lower()
print(f'  gold 习惯(追问):SELECT * {100 * sum(star(T[i]["gold"]) for i in I) / len(I):.1f}% DISTINCT {100 * sum(dis(T[i]["gold"]) for i in I) / len(I):.1f}%', flush=True)
