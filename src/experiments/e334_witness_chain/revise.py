#!/usr/bin/env python3
"""e334 步骤 6:证据是否改变了解释。比较第一步 POSITIVE 探查与最终 SQL 的 表集合 + WHERE 谓词集合(忽略投影 / 聚合 / 排序):
相同 = 证据只作确认;不同 = 看证据后改了解释。按正见证状态分，报各自本链对错。"""
import json, re, sys, os
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attrib import labeled
import sqlglot
from sqlglot import exp


def core(s):
    try: r = sqlglot.parse_one(s, read='sqlite')
    except Exception: return None
    tb = frozenset(t.name.lower() for t in r.find_all(exp.Table))
    w = r.find(exp.Where)
    pr = frozenset(re.sub(r'\b\w+\.', '', p.sql(dialect='sqlite').lower()) for p in (w.this.flatten() if w and isinstance(w.this, exp.And) else [w.this] if w else []))
    return tb, pr


X = [t['cands'][0] for t in labeled('cosql', ['e334t_witness_nl'] * 8, 'e327_e334t_witness_nl')]
A = labeled('cosql', ['e327t_plain'] * 8, 'e327_e327t_plain'); Y = [t['cands'][0] for t in A]
tr = {(str(t['dialog_id']), t['turn_id']): t['response'] or '' for t in map(json.loads, open('src/runs/e334t_witness_nl/traces.jsonl'))}
C = Counter()
for i, t in enumerate(A):
    r = tr[(t['did'], t['tid'])]
    m = re.search(r'(?m)^POSITIVE:\s*(.+)$', r); ev = next((l for l in r.split('\n') if 'POSITIVE records:' in l), '')
    st = '空/错' if ('; 0 rows' in ev.split('NEGATIVE records:')[0] or '(error' in ev.split('NEGATIVE records:')[0]) else '有行'
    a, b = core(m.group(1)) if m else None, core(X[i]['sql'])
    k = '无探查' if a is None or b is None else '同解释' if a == b else '只改表' if a[1] == b[1] else '改条件'
    C[(st, k, 'n')] += 1; C[(st, k, 'w')] += X[i]['ok']; C[(st, k, 'p')] += Y[i]['ok']
for st in ('有行', '空/错'):
    print(st + ':' + ' | '.join(f'{k} {C[(st,k,"n")]} 本链对 {100*C[(st,k,"w")]/max(1,C[(st,k,"n")]):.0f}% plain 对 {100*C[(st,k,"p")]/max(1,C[(st,k,"n")]):.0f}%' for k in ('同解释', '只改表', '改条件', '无探查')))
