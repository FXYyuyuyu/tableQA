#!/usr/bin/env python3
"""e177 J5:A3 的 SELECT 里多放"只用于排序 / HAVING 的聚合"有多少。无条件去掉该聚合(H1a 式,另加 HAVING 版)后,
A3 单链 追问 / 首轮 改对 / 改坏(train 镜像原库口径);触发短语精度(镜像外 train gold)。"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror', 'src/experiments/e158_calibration_hints', 'src/experiments/e176_op_first']
import anatomy as A
from repair_mirror import rep
from transform_probe import canon, run
from h1_rule import rewrite as h1
import sqlglot
from sqlglot import exp


def drop_having_agg(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    s = t if isinstance(t, exp.Select) else None
    if s is None or not s.args.get('having') or s.args.get('order'): return None
    hag = {a.sql().lower() for a in s.args['having'].find_all(exp.AggFunc)}
    keep = [e for e in s.expressions if not ((e.this if isinstance(e, exp.Alias) else e).sql().lower() in hag)]
    if len(keep) == len(s.expressions) or not keep or any(x.find(exp.AggFunc) for x in keep): return None
    s.set('expressions', keep); return t.sql(dialect='sqlite')


keys, META, _, _ = A.load('train')
d = {}
for l in open('src/runs/e176_opfirst_a3/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
with ProcessPoolExecutor(max_workers=16) as ex:
    S = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
NEW = {}
for k in keys:
    s = S[k]; n = h1(s, '', False) or drop_having_agg(s)
    if n and n != s: NEW[k] = n
jobs = sorted({(S[k], META[k]['db']) for k in NEW} | {(NEW[k], META[k]['db']) for k in NEW} | {(META[k]['gold'], META[k]['db']) for k in NEW})
with ProcessPoolExecutor(max_workers=16) as ex: RAW = dict(ex.map(run, jobs, chunksize=8))
def ok(s, k):
    g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
    if r is None or g is None or canon(r) != canon(g): return False
    return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
c = Counter()
for k, n in NEW.items():
    t = '首轮' if k[1] == 0 else '追问'; a, b = ok(S[k], k), ok(n, k)
    c[(t, 'n')] += 1; c[(t, '改对')] += b and not a; c[(t, '改坏')] += a and not b
for t in ('首轮', '追问'):
    print(f'A3 {t}:SELECT 含只用于排序/HAVING 的聚合 {c[(t,"n")]} 轮,去掉后 改对 {c[(t,"改对")]} / 改坏 {c[(t,"改坏")]}')
# 触发短语精度(镜像外 train gold)
cat = json.load(open('src/experiments/e176_op_first/catalog_v2.json'))
from mtsql.data.loader import load_dialogues
from j5 import comps
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")
D = load_dialogues('sparc', 'train'); mirror = set(json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')))
hit = Counter(); good = Counter()
for i, dl in enumerate(D):
    if i in mirror: continue
    it = dl['interaction']
    for j in range(1, len(it)):
        g, gp = comps(it[j]['query']), comps(it[j - 1]['query'])
        if g is None or gp is None: continue
        ws = ' ' + ' '.join(TOK.findall(it[j]['utterance'].lower())) + ' '
        for c_ in cat['followup']:
            for ph in c_['cues']:
                if f' {ph} ' in ws:
                    hit[(c_['key'], ph)] += 1; good[(c_['key'], ph)] += c_['key'] in (g - gp)
keep = {}
for (key, ph), n in hit.items():
    p = good[(key, ph)] / n
    if p >= 0.4 and n >= 10: keep.setdefault(key, []).append((round(p, 2), ph))
print('\n触发短语精度 ≥0.40(镜像外 train,出现 ≥10 次):')
for key, v in keep.items(): print(f'  {key:<18} ' + ', '.join(f'{ph}({p})' for p, ph in sorted(v, reverse=True)))
dropped = sorted({(key, ph) for (key, ph) in hit} - {(key, ph) for key, v in keep.items() for _, ph in v})
print(f'剔除 {len(dropped)} 个:' + ', '.join(f'{k}:{p}' for k, p in dropped))
json.dump({k: [ph for _, ph in sorted(v, reverse=True)] for k, v in keep.items()}, open('src/experiments/e177_a3_followup/triggers_pruned.json', 'w'), ensure_ascii=False, indent=1)
