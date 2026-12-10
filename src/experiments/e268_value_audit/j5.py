#!/usr/bin/env python3
"""e268 J5:R2'(value2.repair2)替换现役 R2 —— 原始候选上比较 R1+R2'(新)与 R1+R2(现役) —— 开火次数、改对 / 改错(train 官方语义;dev TS)。
train = e247t5 池 8 链全部轮;dev = chan_eval 里 e241 池 8 链(已含 R1+R2)+ 现役提交。用法:j5.py train|dev"""
import json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
SP = sys.argv[1]
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e268_value_audit', 'src/experiments/e022_constraint_audit', 'src/experiments/e193_baserate',
                'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
_a = sys.argv; sys.argv = ['repair.py']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from repair import repair_join, repair_value, full_support, train_join_support
from audit import load_schema
sys.argv = _a
import value2 as V
DBP = lambda db: f'data/sparc/database/{db}/{db}.sqlite'


def jtrain(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def jdev(a):
    from first_error import ts
    return bool(ts(a))


CH = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
      'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SP]
PRE = {'train': 'e247t5_', 'dev': 'e241_'}[SP]
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}


def r1(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    return repair_join(sql, SCH[db], FS[db])[0] or sql


items = []
for c in CH:
    for t in map(json.loads, open(f'src/runs/{PRE}{c}/traces.jsonl')):
        s = t['pred_sql'] or ''
        if s: s = r1(s, t['db_id']); items.append((c, repair_value(s, DBP(t['db_id']))[0] or s, s, t['gold'], t['db_id'], t['question']))
judge = jtrain if SP == 'train' else jdev
fires = []
for c, s, raw, g, db, q in items:
    if os.environ.get('USE_FLAG') == '1':      # 部署实现:repair.py 的 R2_PREC 开关(列名值域,与 value2 的表感知值域对照)
        os.environ['R2_PREC'] = '1'; new = repair_value(raw, DBP(db))[0] or raw; os.environ.pop('R2_PREC'); ch = [('', '', '开关')] if new != s else []
    else:
        new, ch = V.repair2(raw, DBP(db), q)
        new = new or raw
    if new != s: fires.append((c, s, new, g, db, q, ch))
jobs = sorted({(x[1], x[3], x[4]) for x in fires} | {(x[2], x[3], x[4]) for x in fires})
with ProcessPoolExecutor(16) as ex: RES = dict(zip(jobs, ex.map(judge, jobs, chunksize=4)))
cnt = Counter()
for c, s, new, g, db, q, ch in fires:
    a, b = RES[(s, g, db)], RES[(new, g, db)]
    tag = '改对' if b and not a else '改错' if a and not b else '都对' if a else '都错'
    cnt[tag] += 1; cnt[('类型', ch[0][2] if ch else 'R2 改了 / R2\' 不改', tag)] += 1
    if tag in ('改对', '改错'): print(f'[{c} {tag}] {db} | {q}\n   R2: {s[-90:]}\n   R2\': {new[-90:]}')
print(f'{SP}:候选 {len(items)},R2\' 开火 {len(fires)}')
for k, v in sorted(cnt.items(), key=str): print('  ', k, v)
