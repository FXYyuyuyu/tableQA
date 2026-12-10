#!/usr/bin/env python3
"""e171 诊断:CARRY 行遵从 vs 不遵从轮的正确率(与同一轮全加形状链对比);各维度保留率(是否被推向"多继承");CARRY 写的决定与 SQL 实际是否一致。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e171_shape_carry']
import anatomy as A
import flip_band as F
from repair_mirror import rep
from j5 import shape
F.VARIANTS = {'全加形状': ('e160_shape', 'e057首轮池', None), 'CARRY': ('e171_carry', 'e057首轮池', None)}
keys, OK, SIG, FORM = F.load_train()
_, META, SQL, _ = A.load('train')
S, R = {}, {}
for v, (rn, _, _) in F.VARIANTS.items():
    d = {}
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
    R[v] = {k: d[k].get('response') or '' for k in keys}
    with ProcessPoolExecutor(max_workers=16) as ex:
        S[v] = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
uk = [k for k in keys if k[1] > 0]
comp = [k for k in uk if 'CARRY:' in R['CARRY'][k]]; nonc = [k for k in uk if k not in set(comp)]
acc = lambda v, ks: 100 * sum(OK[(v, k)] for k in ks) / max(len(ks), 1)
print(f'追问轮 遵从 {len(comp)}:CARRY {acc("CARRY", comp):.2f} vs 全加形状 {acc("全加形状", comp):.2f}')
print(f'追问轮 未遵从 {len(nonc)}:CARRY {acc("CARRY", nonc):.2f} vs 全加形状 {acc("全加形状", nonc):.2f}')
keep = defaultdict(Counter)
for k in uk:
    p = (k[0], k[1] - 1)
    for name, cur, prev in (('gold', META[k]['gold'], META[p]['gold']), ('全加形状', S['全加形状'][k], S['全加形状'][p]), ('CARRY', S['CARRY'][k], S['CARRY'][p])):
        a, b = shape(cur), shape(prev)
        if a is None or b is None: continue
        for dim in a: keep[name][dim] += a[dim] == b[dim]
        keep[name]['n'] += 1
print('保留率(本轮与上一轮相同):' + ' | '.join(f'{n}: ' + ' '.join(f'{d} {100*keep[n][d]/keep[n]["n"]:.0f}%' for d in ('列', '分组', '排序条数', '形式')) for n in keep))
# CARRY 文本里写 columns=keep 的轮,SQL 实际是否保留了列
c = Counter()
for k in comp:
    m = re.search(r'columns\s*=\s*([^;\n]+)', R['CARRY'][k])
    if not m: c['无 columns 字段'] += 1; continue
    say = 'keep' if m.group(1).strip().lower().startswith('keep') else 'change'
    a, b = shape(S['CARRY'][k]), shape(S['CARRY'][(k[0], k[1] - 1)])
    if a is None or b is None: continue
    did = 'keep' if a['列'] == b['列'] else 'change'
    g = 'keep' if shape(META[k]['gold']) and shape(META[(k[0], k[1] - 1)]['gold']) and shape(META[k]['gold'])['列'] == shape(META[(k[0], k[1] - 1)]['gold'])['列'] else 'change'
    c[f'写{say}·做{did}·gold{g}'] += 1
print('CARRY 列决定(写 / SQL 实际 / gold):')
for key, v in sorted(c.items()): print(f'  {key:<26} {v}')
