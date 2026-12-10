#!/usr/bin/env python3
"""e113 逐例:失败轮(池中有对)胜出 vs 正确簇,按决定答案的分量分组列出。
只读 decomp_gold.py 写出的缓存,自身串行执行(不建进程池;此前 import decomp_gold 会在导入期建池,造成死锁)。"""
import json, os, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dc as DC
E = DC.E

CACHE = json.load(open(os.path.join(HERE, 'decomp_gold_cache.json'), encoding='utf-8'))
TURN = {int(i): T for i, T in CACHE['turn'].items()}
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
DQ = defaultdict(dict)
for r in R: DQ[r['dialog_id']][r['turn_id']] = r['question']


def side(sql, db):
    e = DC.ex(sql, db)
    return None if e is None else dict(sql=sql, rows=e[0], ncols=e[1], prov=DC.provenance(sql, db))


def o_detail(A, B, db):
    pa, pb = A['prov'], B['prov']
    if pa is None or pb is None: return '无法解析'
    sa, sb = bool((E.state(A['sql'], db) or {}).get('star')), bool((E.state(B['sql'], db) or {}).get('star'))
    if sa != sb: return '* 与具名列'
    aa, ab = any(p[0] == 'AGG' for p in pa), any(p[0] == 'AGG' for p in pb)
    if aa != ab: return '聚合与明细'
    oa, ob = set(pa), set(pb)
    if oa < ob or ob < oa: return '多 / 少输出列'
    ta = {p[1] for p in pa if p[0] == 'COL'}; tb = {p[1] for p in pb if p[0] == 'COL'}
    if ta != tb: return '输出实体(表)不同'
    return '同表不同属性 / 聚合对象不同'


groups = defaultdict(list)
for i, T in TURN.items():
    reps, ts = T['reps'], T['ts']
    if ts[reps[0]] or not any(ts[x] for x in reps): continue        # 只看失败轮且池中有对
    w = reps[0]; x = next(y for y in reps[1:] if ts[y]); db = R[i]['db_id']
    A, B = side(T['sq'][w], db), side(T['sq'][x], db)
    if A is None or B is None: continue
    c = DC.decompose(A, B)
    if 'O' in c:
        sub = o_detail(A, B, db)
        if sub != '* 与具名列': groups['输出目标 · ' + sub].append((i, w, x, c))
    if 'S' in c: groups['行范围 · ' + c['S']].append((i, w, x, c))
    if not ('O' in c or 'S' in c): groups['其他 · ' + '+'.join(sorted(c))].append((i, w, x, c))
print('分组规模:' + ';'.join(f'{g} {len(v)}' for g, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))), flush=True)
for g in sorted(groups, key=lambda g: -len(groups[g])):
    print(f'\n######## {g}(n={len(groups[g])})')
    for i, w, x, c in groups[g]:
        r = R[i]; T = TURN[i]
        print(f"--- {T['t']}  分量 {c}  胜出票 {T['sizes'][0]} / 正确簇票 {T['sizes'][T['reps'].index(x)]}")
        for k in sorted(DQ[r['dialog_id']]):
            if k <= r['turn_id']: print(f'   Q{k}: {DQ[r["dialog_id"]][k]}')
        print(f"   胜: {T['sq'][w]}\n   对: {T['sq'][x]}\n   gold: {r['gold']}")
