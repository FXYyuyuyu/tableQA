#!/usr/bin/env python3
"""汇总 one_edit.json:单点编辑能变对的错误候选按决策类别计数;挂错列 / 表角色处的示例行与库内取值可见性;
选择层失败轮(部署收空版胜出错、池中有对)上的胜出 SQL 单独再统计一次。"""
import json, os, sys, io, contextlib, re
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, REPO + '/src')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = 'src/experiments/e109_logic_divergence/logic_divergence.py'
src = open(SRC, encoding='utf-8').read(); cut = src.index('# ================================================================== 视角一')
g = {'__name__': 'e109_core', '__file__': SRC}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src[:cut], 'e109_core', 'exec'), g)
R, TS, P = g['R'], g['TS'], g['P']
from types import SimpleNamespace
from util.prompt import PromptMaker
a = SimpleNamespace(dataset='sparc', api_doc=False, pf='eot', content=3)
pm = PromptMaker(a)
def shown(db, tab, col):
    for tn in pm.db_prompts[db]['tabs']:
        if tn.lower() == tab:
            return {str(row.get(c, '')).strip().lower() for row in pm.db_prompts[db][tn]['contents'][:3] for c in row if c.lower() == col}
    return set()
import one_edit as M
X = json.load(open(os.path.join(HERE, 'one_edit.json')))
ORDER = ['反连接', '表角色', '同表换列', '取值', '类型', '删条件', '补前轮条件']
def summarize(xs, title):
    n = len(xs); fixed = [x for x in xs if x['hits']]
    print(f'\n=== {title}:错误 SQL {n} 条,只改一个条件决策即可变对 {len(fixed)} 条({100*len(fixed)/max(n,1):.1f}%)')
    multi = Counter(c for x in fixed for c in {h[0] for h in x['hits']})
    first = Counter(next(c for c in ORDER if any(h[0] == c for h in x['hits'])) for x in fixed)
    print(f"  {'类别':<10}{'可修(多标签)':>12}{'按优先序归属':>12}{'占可修':>8}")
    for c in ORDER: print(f"  {c:<10}{multi[c]:>12}{first[c]:>12}{100*first[c]/max(len(fixed),1):>7.1f}%")
    return fixed, first
allx = [x for x in X if x['st'] == 'ok']
fixed, first = summarize(allx, '全部错误候选(8 路,同轮去重)')
# 挂错列 / 表角色 的可见性
vis = defaultdict(Counter)
for x in fixed:
    r = R[x['t']]; db = r['db_id']
    cat = next(c for c in ORDER if any(h[0] == c for h in x['hits']))
    if cat not in ('同表换列', '表角色'): continue
    h = next(h for h in x['hits'] if h[0] == cat); info = h[1]; T = info['T']
    if cat == '同表换列':
        for lv in info['lit']:
            v = lv.strip().lower().strip('%')
            vis[cat]['字面量出现在正确列的 3 行示例中' if v in shown(db, T, info['to']) else '字面量不在正确列的 3 行示例中'] += 1
            dw, dc = M.domain(db, T, info['frm']), M.domain(db, T, info['to'])
            vis[cat][('错列库内有' if v in dw else '错列库内无') + ' / ' + ('对列库内有' if v in dc else '对列库内无')] += 1
    else:
        dw, dc = set(M.domain(db, T, info['frm'])), set(M.domain(db, T, info['to']))
        vis[cat]['两列取值域重叠(同一主键的外键)' if dw & dc else '两列取值域不重叠'] += 1
for c, cc in vis.items():
    print(f'\n  {c} 可见性:'); [print(f'    {k:<34}{v:>5}') for k, v in cc.most_common()]
# 选择层失败轮的胜出 SQL
sel = []
for t in range(len(R)):
    if TS[t][P[t]] or not any(TS[t]): continue
    w = R[t]['cands'][P[t]]['sql']
    sel.extend(x for x in allx if x['t'] == t and x['sql'] == w)
sfixed, sfirst = summarize(sel, '选择层失败轮的胜出 SQL(池中有对)')
json.dump(dict(all=dict(n=len(allx), fixed=len(fixed), first=first), sel=dict(n=len(sel), fixed=len(sfixed), first=sfirst),
               vis={k: dict(v) for k, v in vis.items()}), open(os.path.join(HERE, 'one_edit_report.json'), 'w'), ensure_ascii=False, indent=1)
for x in sfixed[:40]:
    r = R[x['t']]; print(' ', r['dialog_id'], r['turn_id'], [(h[0], h[1]) for h in x['hits']][:2])
