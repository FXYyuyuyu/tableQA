#!/usr/bin/env python3
"""e335 用户 11-04 晚第 2 点(零 GPU):对话差分校验头。delta 链(无示例、开 think,一次调用)已显式输出 CHANGES(五成分 keep/add/replace/drop)。
校验 = 声明改动的成分集合 vs 本链上一轮 SQL → 本轮 SQL 的实际 AST 差分成分集合(FROM 表集 / OUTPUT 投影 / WHERE 合取项 / GROUP+HAVING / ORDER+LIMIT)。
  一致 = 两集合相等;漏报 = 实际改了但未声明;虚报 = 声明改了但 SQL 没改。
量：①delta 追问单链正确率按校验分层;②入池(部署 7 链 + delta 作第 8 链，不同步 ⇒ 静态精确):不门控 / 校验不一致时撤票 / 仅漏报撤票。
用法:delta_check.py <sparc|cosql> <train|dev>"""
import os, sys, re, json
from collections import Counter
src = open('src/experiments/e335_flow_paradigms/multi_dm.py').read().split('FT = [')[0]
src = src.replace("NEW = {'lf': 'linkfirst', 'sg': 'subgoal'}", "NEW = {'dl': 'delta'}").replace("os.environ.get('SUF', '_dm')", "'_th'")
exec(src)
import sqlglot
from sqlglot import exp
run = pre + 'delta_th'
TRC = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
key = lambda t: (str(t.get('did', t.get('dialog_id'))), int(t.get('tid', t.get('turn_id'))))


def nrm(e):
    e = e.copy()
    for c in e.find_all(exp.Column): c.set('table', None)
    return e.sql(dialect='sqlite').lower()


def parts(sql):
    try:
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
        sel = a if isinstance(a, exp.Select) else (a.find(exp.Select) or a); w = sel.args.get('where')
        return dict(FROM=frozenset(t.name.lower() for t in a.find_all(exp.Table)) | ({'#set'} if isinstance(a, (exp.Union, exp.Intersect, exp.Except)) else set()),
                    OUTPUT=frozenset(nrm(e) for e in sel.expressions),
                    WHERE=frozenset(nrm(c) for c in (w.this.flatten() if isinstance(w.this, exp.And) else [w.this])) if w else frozenset(),
                    GROUP=(nrm(sel.args['group']) if sel.args.get('group') else '') + '|' + (nrm(sel.args['having']) if sel.args.get('having') else ''),
                    ORDER=(nrm(sel.args['order']) if sel.args.get('order') else '') + '|' + (nrm(sel.args['limit']) if sel.args.get('limit') else ''))
    except Exception: return None


def claimed(resp):
    m = re.search(r'(?im)^\s*CHANGES\s*:(.*)$', resp or '')
    if not m: return None
    c = set()
    for p, d, rest in re.findall(r'\b(FROM|OUTPUT|WHERE|GROUP|ORDER)\b\s*:?\s*(keep|add|replace|drop)\b([^;]*)', m.group(1), re.I):
        if d.lower() != 'keep' and rest.strip().strip('"').lower() not in ('', 'none', 'nothing'): c.add(p.upper())
        elif d.lower() != 'keep' and d.lower() in ('add', 'replace'): c.add(p.upper())
    return c


CAT = []
for t in A:
    d, j = key(t)
    if j == 0: CAT.append('首轮'); continue
    cur, prv = TRC.get((d, j)), TRC.get((d, j - 1))
    cl = claimed(cur and cur.get('response')); pa, pb = parts(prv and prv['pred_sql']), parts(cur and cur['pred_sql'])
    if cl is None or pa is None or pb is None: CAT.append('无法解析'); continue
    act = {k for k in pa if pa[k] != pb[k]}
    CAT.append('一致' if act == cl else ('漏报' if act - cl else '虚报'))
dl = X['dl']; FT = [int(t['tid']) == 0 for t in A]
print(f'######## {ds} {sp} delta 单链 {100 * sum(c["ok"] for c in dl) / len(dl):.1f}(追问 {100 * sum(c["ok"] for c, f in zip(dl, FT) if not f) / max(1, sum(not f for f in FT)):.1f})', flush=True)
sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]


def build(mask):
    return S.set_ctx([dict(t, cands=[dict(c, slot=k) for k, c in enumerate(t['cands'][:7])] + ([dict(dl[i], slot=7)] if mask(i) else [])) for i, t in enumerate(A)])


def score(T):
    W = sel(T); q, im, D = metr(T, [w['ok'] for w in W]); return W, q, im
W0, q0, i0 = score(build(lambda i: False))
print(f'  7 链 {q0:.2f}/{i0:.2f}', flush=True)
for c, n in Counter(CAT).most_common():
    I = [i for i, x in enumerate(CAT) if x == c]
    print(f'  {c:6s} n={n:4d} delta 对 {100 * sum(dl[i]["ok"] for i in I) / n:5.1f} | 7 链数票对 {100 * sum(W0[i]["ok"] for i in I) / n:5.1f}', flush=True)


for nm, mk in (('+delta 不门控', lambda i: True), ('+delta 不一致撤票', lambda i: CAT[i] in ('首轮', '一致')), ('+delta 仅漏报撤票', lambda i: CAT[i] != '漏报'),
               ('+delta 只在一致追问投票', lambda i: CAT[i] == '一致')):
    W, q, im = score(build(mk))
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, W)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, W))
    print(f'  {nm:22s} {q - q0:+.2f}/{im - i0:+.2f}({w}/{l})', flush=True)
