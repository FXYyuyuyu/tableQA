#!/usr/bin/env python3
"""Q1:轮1→轮2 为何骤降?(a) 上游构成 vs 恢复能力 的分解;(b) gold 复杂度随深度;(c) "上一轮对但本轮错"的错误类型。"""
import json, sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
import sqlglot
from sqlglot import exp
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); K = 'e120_e057_fp_embed'
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
D = lambda t: min(R[t]['turn_id'], 3)
print('(a) 轮1→轮2 的 −8.67 分解(e057 首轮池)')
rows = {}
for d in (1, 2, 3):
    idx = [t for t in range(N) if D(t) == d]
    pc = [t for t in idx if ts(K, t - 1)]; pw = [t for t in idx if not ts(K, t - 1)]
    rows[d] = (len(pc) / len(idx), sum(ts(K, t) for t in pc) / len(pc), sum(ts(K, t) for t in pw) / max(len(pw), 1),
               sum(ts(K, t) for t in idx) / len(idx))
s1, b1, c1, a1 = rows[1]; s2, b2, c2, a2 = rows[2]
print(f'  轮1:P(上轮对)={100*s1:.1f}% 恢复率(上轮错时)={100*c1:.1f}% 保持率(上轮对时)={100*b1:.1f}% ⇒ {100*a1:.1f}')
print(f'  轮2:P(上轮对)={100*s2:.1f}% 恢复率={100*c2:.1f}% 保持率={100*b2:.1f}% ⇒ {100*a2:.1f}')
print(f'  只改上游构成(s1→s2,条件概率用轮1 的):{100*(s2*b1+(1-s2)*c1):.1f} ⇒ 贡献 {100*(s2*b1+(1-s2)*c1-a1):+.2f}')
print(f'  只改恢复率(c1→c2):{100*(s1*b1+(1-s1)*c2):.1f} ⇒ 贡献 {100*(s1*b1+(1-s1)*c2-a1):+.2f}')
print(f'  只改保持率(b1→b2):{100*(s1*b2+(1-s1)*c1):.1f} ⇒ 贡献 {100*(s1*b2+(1-s1)*c1-a1):+.2f}')
def feats(s):
    try: a = sqlglot.parse_one(s, read='sqlite')
    except Exception: return None
    w = a.args.get('where')
    conj = len(list(w.this.flatten())) if w and isinstance(w.this, exp.And) else (1 if w else 0)
    return dict(tabs=len({x.name.lower() for x in a.find_all(exp.Table)}), conj=conj,
                grp=bool(a.args.get('group')), order=bool(a.args.get('order')), lim=bool(a.args.get('limit')),
                agg=bool(list(a.find_all(exp.AggFunc))), nest=len(list(a.find_all(exp.Select))) - 1,
                cols=len(a.args.get('expressions') or []))
print('\n(b) gold 复杂度随深度(均值)')
print(f'{"深度":<6}{"表数":>7}{"条件数":>8}{"投影列数":>9}{"含聚合":>8}{"含分组":>8}{"含排序":>8}{"含子查询":>9}')
for d in (0, 1, 2, 3):
    fs = [feats(R[t]['gold']) for t in range(N) if D(t) == d]
    fs = [f for f in fs if f]
    g = lambda k: sum(f[k] for f in fs) / len(fs)
    print(f'{("首轮" if d==0 else "轮"+str(d) if d<3 else "轮3+"):<6}{g("tabs"):>7.2f}{g("conj"):>8.2f}{g("cols"):>9.2f}'
          f'{100*g("agg"):>7.0f}%{100*g("grp"):>7.0f}%{100*g("order"):>7.0f}%{100*g("nest"):>8.2f}')
print('\n(c) "上一轮答对但本轮错"的错误类型(按 e124 承接关系:候选关系是否与 gold 一致)')
def rel(p, c):
    fp, fc = feats(p), feats(c)
    if not fp or not fc: return 'unparsed'
    try:
        a, b = sqlglot.parse_one(p, read='sqlite'), sqlglot.parse_one(c, read='sqlite')
    except Exception: return 'unparsed'
    ta = {x.name.lower() for x in a.find_all(exp.Table)}; tb = {x.name.lower() for x in b.find_all(exp.Table)}
    if ta != tb: return 'switch 换表'
    sa = tuple(sorted(e.sql().lower() for e in (a.args.get('expressions') or [])))
    sb = tuple(sorted(e.sql().lower() for e in (b.args.get('expressions') or [])))
    wa, wb = a.args.get('where'), b.args.get('where')
    ca = frozenset(x.sql().lower() for x in (wa.this.flatten() if wa and isinstance(wa.this, exp.And) else ([wa.this] if wa else [])))
    cb = frozenset(x.sql().lower() for x in (wb.this.flatten() if wb and isinstance(wb.this, exp.And) else ([wb.this] if wb else [])))
    if sa == sb and ca < cb: return 'refine 加条件'
    if sa == sb and cb < ca: return 'relax 去条件'
    if sa == sb and ca != cb: return 'replace 换条件'
    if ca == cb and sa != sb: return 'proj 换投影'
    return 'mixed 混合'
for d in (1, 2, 3):
    idx = [t for t in range(N) if D(t) == d and ts(K, t - 1) and not ts(K, t)]
    cc = Counter()
    for t in idx:
        gr = rel(R[t-1]['gold'], R[t]['gold']); cr = rel(sql(K, t-1), sql(K, t))
        cc['承接关系判错' if gr != cr else '承接关系判对但 SQL 仍错'] += 1
        if gr != cr: cc[f'  gold={gr} 判成 {cr}'] += 1
    tot = cc['承接关系判错'] + cc['承接关系判对但 SQL 仍错']
    print(f'  {"轮"+str(d) if d<3 else "轮3+"}({tot} 轮):承接判错 {cc["承接关系判错"]}({100*cc["承接关系判错"]/max(tot,1):.0f}%)'
          f',判对但 SQL 错 {cc["承接关系判对但 SQL 仍错"]}')
    for k, v in [x for x in cc.most_common() if x[0].startswith('  ')][:3]: print(f'     {k}: {v}')
