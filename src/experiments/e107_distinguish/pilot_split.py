#!/usr/bin/env python3
"""e107 试点 V1 的分组报告(不改门槛):按成对类型 × 是否违反外键,报两序一致率、决定性对判准、与实例上 gold 一致率。"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e105_vote_refine'))
from common import TS

recs = {}
for l in open(os.path.join(HERE, 'judge_small_records.jsonl'), encoding='utf-8'):
    r = json.loads(l)
    if r.get('o1') and r.get('o2'):
        recs[(r['t'], r['kind'])] = r
fk = json.load(open(os.path.join(HERE, 'fk_viol.json'), encoding='utf-8'))
only_trig = '--all' not in sys.argv

rows = []
for (t, kind), r in recs.items():
    if only_trig and not r['trig']:
        continue
    sw = r['o1'] == 'B' and r['o2'] == 'A'
    cons = sw or (r['o1'] == 'A' and r['o2'] == 'B')
    rows.append(dict(kind=kind[:1], fk=fk.get(f'{t}|{kind}', False), sw=sw, cons=cons,
                     dec=bool(TS[r['w']][t]) != bool(TS[r['r']][t]), r_ok=bool(TS[r['r']][t]),
                     gdec=r['r_eq_gold'] != r['w_eq_gold'], r_gold=r['r_eq_gold']))


def line(name, rr):
    if not rr:
        return
    dc = [x for x in rr if x['dec'] and x['cons']]
    gc = [x for x in rr if x['gdec'] and x['cons']]
    acc = 100 * np.mean([x['sw'] == x['r_ok'] for x in dc]) if dc else float('nan')
    accg = 100 * np.mean([x['sw'] == x['r_gold'] for x in gc]) if gc else float('nan')
    print(f'  {name}: 成对 {len(rr)} | 两序一致 {100 * np.mean([x["cons"] for x in rr]):.0f}% | 改判 {sum(x["sw"] for x in rr)}'
          f' | 决定性对判准 {acc:.1f}%(n={len(dc)})| 与实例 gold 一致 {accg:.1f}%(n={len(gc)})')


print(f'范围:{"票数不可信轮" if only_trig else "全部轮"};已判 {len(rows)} 对')
for kname, kf in (('X+R', lambda x: True), ('X 团间', lambda x: x['kind'] == 'X'), ('R 团内', lambda x: x['kind'] == 'R')):
    for fname, ff in (('全部', lambda x: True), ('违反外键', lambda x: x['fk']), ('不违反外键', lambda x: not x['fk'])):
        line(f'{kname}·{fname}', [x for x in rows if kf(x) and ff(x)])
