#!/usr/bin/env python3
"""e247 诊断:共识纠偏在 train 上单链升、池持平,在 dev 上池升——收益在哪一层被吸收。
对每个划分比较 原池 与 纠偏池(train: orig vs e247t5;dev: orig vs e241),按轮分:
  开火轮(本轮至少一条链被替换了上一轮 SQL)/ 下游轮(同段后续未开火但本链历史已变)/ 未受影响轮;
  开火轮上:上一轮强多数是否正确、被替换链单链 修好/改坏、池答案 赢/输、原池是否已对(吸收)。
用法:diag_split.py train|dev [tag]"""
import json, os, sys
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy',
                'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR

SPLIT = sys.argv[1]
POOL = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
        'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
TAG = sys.argv[2] if len(sys.argv) > 2 else {'train': 'e247t5', 'dev': 'e241'}[SPLIT]


def judge(a):
    s, g, db = a
    if SPLIT == 'dev':
        from first_error import ts
        return ts((s, g, db))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def load(runs):
    return [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in runs]


def vote(T, k, db):
    sq = [t[k]['pred_sql'] or '' for t in T]; grp = {}
    for i, s in enumerate(sq):
        g = SR.sig(s, db, 'sparc')
        if g is not None: grp.setdefault(g, []).append(i)
    if not grp: return sq[0], 0, None
    w = max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))
    return sq[min(grp[w])], len(grp[w]), w


O, X = load(POOL), load([f'{TAG}_{r}' for r in POOL])
keys = sorted(O[0], key=lambda k: (int(k[0]), k[1]))
G = {k: (O[0][k]['gold'], O[0][k]['db_id']) for k in keys}
vo = {k: vote(O, k, G[k][1]) for k in keys}; vx = {k: vote(X, k, G[k][1]) for k in keys}
jobs = [(vo[k][0], *G[k]) for k in keys] + [(vx[k][0], *G[k]) for k in keys]
jobs += [(T[k]['pred_sql'] or '', *G[k]) for T in O + X for k in keys]
with ProcessPoolExecutor(16) as ex: R = list(ex.map(judge, jobs, chunksize=16))
n = len(keys); po = dict(zip(keys, R[:n])); px = dict(zip(keys, R[n:2 * n]))
co = [dict(zip(keys, R[2 * n + c * n: 2 * n + (c + 1) * n])) for c in range(8)]
cx = [dict(zip(keys, R[10 * n + c * n: 10 * n + (c + 1) * n])) for c in range(8)]

fired = {k for k in keys if any(X[c][k].get('consensus_replaced') for c in range(8))}
touched = set()                                         # 开火轮及同段之后各轮(历史已变)
for k in keys:
    if any(f[0] == k[0] and f[1] <= k[1] for f in fired): touched.add(k)
down = touched - fired
print(f'== {SPLIT}  原池 vs {TAG}  轮 {n}  开火轮 {len(fired)}  下游轮 {len(down)}')
for name, S in (('开火轮', fired), ('下游轮', down), ('其余', set(keys) - touched)):
    w = sum(px[k] and not po[k] for k in S); l = sum(po[k] and not px[k] for k in S)
    ch = sum(vx[k][2] != vo[k][2] for k in S)
    print(f'  {name:<5} {len(S):>4} 轮  池答案变 {ch:>3}  池 赢/输 {w}/{l}  原池已对 {sum(po[k] for k in S)}')

# 开火轮细分:上一轮强多数是否正确
prevok = {}
for k in fired:
    pk = (k[0], k[1] - 1); prevok[k] = po[pk] if vo[pk][1] >= 5 else None   # 原池上一轮多数与纠偏池上一轮一致(开火前同步)
rep_fix = Counter(); rep_brk = Counter(); poolwl = Counter(); absorbed = Counter()
for k in fired:
    pk = (k[0], k[1] - 1)
    mj_ok = px[pk]                                       # 纠偏池上一轮多数答案是否正确(即被注入的共识)
    tag = '共识对' if mj_ok else '共识错'
    for c in range(8):
        if X[c][k].get('consensus_replaced'):
            rep_fix[tag] += cx[c][k] and not co[c][k]; rep_brk[tag] += co[c][k] and not cx[c][k]
    poolwl[tag + '赢'] += px[k] and not po[k]; poolwl[tag + '输'] += po[k] and not px[k]
    absorbed[tag + '_原池已对'] += po[k]; absorbed[tag] += 1
print('  开火轮按被注入共识是否正确:', {t: absorbed[t] for t in ('共识对', '共识错')})
for t in ('共识对', '共识错'):
    print(f'    {t}:被替换链 修好 {rep_fix[t]} / 改坏 {rep_brk[t]};池 赢/输 {poolwl[t + "赢"]}/{poolwl[t + "输"]};原池本轮已对 {absorbed[t + "_原池已对"]} / {absorbed[t]}')
# 被替换链修好的轮里,原池多数是否已对(吸收)
fx = [(k, c) for k in fired for c in range(8) if X[c][k].get('consensus_replaced') and cx[c][k] and not co[c][k]]
print(f'  被替换链修好 {len(fx)} 次,所在轮原池已对 {sum(po[k] for k, _ in fx)};所在轮纠偏池对 {sum(px[k] for k, _ in fx)}')
# 单链平均(全部追问)
fo = [k for k in keys if k[1] > 0]
print(f'  单链追问平均 原 {100*sum(sum(c[k] for k in fo) for c in co)/8/len(fo):.2f} → {100*sum(sum(c[k] for k in fo) for c in cx)/8/len(fo):.2f};'
      f' 池追问 {100*sum(po[k] for k in fo)/len(fo):.2f} → {100*sum(px[k] for k in fo)/len(fo):.2f}')
# 开火轮上正确票数变化:正确组票数增加多少(纠偏是否把票加在已赢的组上)
gain = Counter()
for k in fired:
    a = sum(co[c][k] for c in range(8)); b = sum(cx[c][k] for c in range(8))
    gain[(min(a, 8), min(b, 8))] += 1
inc = Counter()
for (a, b), m in gain.items():
    zone = '原≥5票' if a >= 5 else ('原4票' if a == 4 else '原≤3票')
    inc[zone, 'n'] += m; inc[zone, 'up'] += m * (b > a); inc[zone, 'down'] += m * (b < a); inc[zone, 'cross'] += m * (a < 4 <= b) - m * (b < 4 <= a)
for z in ('原≤3票', '原4票', '原≥5票'):
    print(f'  开火轮正确票 {z}: {inc[z, "n"]} 轮,票增 {inc[z, "up"]} / 票减 {inc[z, "down"]}')
