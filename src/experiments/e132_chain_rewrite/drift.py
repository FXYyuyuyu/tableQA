#!/usr/bin/env python3
"""e132 诊断:深轮失分是不是"改写链丢了该继承的条件"。
gold 继承上一轮全部 WHERE 条件的追问轮上,候选是否也保留了它自己上一轮的全部条件。"""
import json, sys
from collections import defaultdict
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
import sqlglot
from sqlglot import exp
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
def conj(s):
    try: a = sqlglot.parse_one(s, read='sqlite')
    except Exception: return None
    w = a.args.get('where')
    if not w: return frozenset()
    xs = w.this.flatten() if isinstance(w.this, exp.And) else [w.this]
    return frozenset(' '.join(x.sql().lower().split()) for x in xs)
ROUTES = [('e057 首轮池', 'e120_e057_fp_embed'), ('问题展开', 'e118b_rewrite'),
          ('A 链式改写', 'e132a_chainrw'), ('B 链式+上轮SQL', 'e132b_chainrw_prevsql'),
          ('C = B+检索示例', 'e133c_chainrw_demos'),
          ('D = B+KEEP清单', 'e135a_chainrw_checklist'),
          ('B(确定性引擎)', 'e139_chainrw_b'),
          ('e057首轮池(确定性)', 'e138a_full_hist'),
          ('B+改写示例(确定性)', 'e141_chainrw_rwdemos'),
          ('B+改写示例v2 含难例', 'e142_chainrw_bankv2')]
# gold 继承上一轮全部条件且上一轮本身有条件的追问轮
INH = []
for t in range(N):
    if R[t]['turn_id'] == 0: continue
    gp, gc = conj(R[t-1]['gold']), conj(R[t]['gold'])
    if gp and gc is not None and gp <= gc: INH.append(t)
print(f'gold 继承上一轮全部 WHERE 条件的追问轮:{len(INH)}(按深度 轮1 {sum(R[t]["turn_id"]==1 for t in INH)} / 轮2 {sum(R[t]["turn_id"]==2 for t in INH)} / 轮3+ {sum(R[t]["turn_id"]>=3 for t in INH)})')
print(f'{"路线":<16}{"候选也保留了自己上一轮全部条件":>22}{"保留时正确率":>12}{"丢条件时正确率":>14}{"轮3+ 保留率":>12}')
for nm, k in ROUTES:
    keep = drop = kc = dc = 0; d3k = d3n = 0
    for t in INH:
        p, c = conj(sql(k, t-1)), conj(sql(k, t))
        if p is None or c is None or not p: continue
        if p <= c:
            keep += 1; kc += ts(k, t)
            if R[t]['turn_id'] >= 3: d3k += 1
        else:
            drop += 1; dc += ts(k, t)
        if R[t]['turn_id'] >= 3: d3n += 1
    print(f'{nm:<18}{100*keep/max(keep+drop,1):>18.1f}%({keep}/{keep+drop}){100*kc/max(keep,1):>10.1f}%{100*dc/max(drop,1):>13.1f}%{100*d3k/max(d3n,1):>11.1f}%')
