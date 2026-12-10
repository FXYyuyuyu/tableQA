#!/usr/bin/env python3
"""e128-④ 重组池是否给选择端更多可用信息(收空层,dev 描述性):
票数校准 / 可收割率 / 胜出簇的"跨机制支持数" / 少数派正解是否有 ≥2 票可救。"""
import json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOLS = {
 '现役 8 条': ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local', 'e121c_e005_local', 'e121d_e007_local', 'e121b_e020_local', 'e121e_nl_local'],
 '重组池 e127': ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed', 'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e118d_compedit'],
}
FAM = {'e115c_e055_local': '检索', 'e115g_e054_local': '检索', 'e115h_e056_local': '检索', 'e115i_e057_local': '检索',
       'e121b_e020_local': '检索', 'e115b_first_pool_form': '检索', 'e120_e057_fp_embed': '检索',
       'e121c_e005_local': '不展开', 'e121d_e007_local': '不展开', 'e121e_nl_local': '仅问句',
       'e118a_plan2': '两步规划', 'e117b_edit': '编辑式', 'e118b_rewrite': '问题展开', 'e118d_compedit': '编辑词表'}
KEYS = sorted({k for v in POOLS.values() for k in v})
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols))
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in KEYS for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])]
for nm, pool in POOLS.items():
    fams = sorted({FAM[k] for k in pool})
    print(f'\n######## {nm}(机制族 {len(fams)} 个:{"/".join(fams)})')
    byk = defaultdict(lambda: [0, 0]); byf = defaultdict(lambda: [0, 0]); bym = defaultdict(lambda: [0, 0])
    orc = harv = rec2 = rec1 = 0
    famvote_ok = vote_ok = 0
    for t in range(N):
        g = defaultdict(list)
        for k in pool:
            if SIG(k, t) is not None: g[SIG(k, t)].append(k)
        if not g: continue
        cl = sorted(g.items(), key=lambda kv: (-len(kv[1]), min(pool.index(k) for k in kv[1])))
        top = cl[0][1]; ok = ts(top[0], t)
        second = len(cl[1][1]) if len(cl) > 1 else 0
        nf = len({FAM[k] for k in top})
        byk[len(top)][0] += ok; byk[len(top)][1] += 1
        byf[nf][0] += ok; byf[nf][1] += 1
        m = min(len(top) - second, 4); bym[m][0] += ok; bym[m][1] += 1
        vote_ok += ok
        # 按"支持的机制族数"投票(平手再按票数)
        cf = max(cl, key=lambda kv: (len({FAM[k] for k in kv[1]}), len(kv[1]), -min(pool.index(k) for k in kv[1])))
        famvote_ok += ts(cf[1][0], t)
        good = [mem for s, mem in cl if ts(mem[0], t)]
        if good:
            orc += 1
            if ok: harv += 1
            elif max(len(m_) for m_ in good) >= 2: rec2 += 1
            else: rec1 += 1
    print(f'  胜出簇正确(纯数票){100*vote_ok/N:6.2f}   oracle {100*orc/N:6.2f}   可收割率(oracle 轮里胜出簇即正解){100*harv/orc:5.1f}%')
    print(f'  未收割 {orc-harv} 轮:其中正解簇 ≥2 票 {rec2} 轮 / 正解只有 1 票 {rec1} 轮')
    print('  票数校准  ' + '  '.join(f'{k}票:{100*c/n:4.1f}%({n})' for k, (c, n) in sorted(byk.items())))
    print('  领先票差  ' + '  '.join(f'{("≥4" if k==4 else k)}:{100*c/n:4.1f}%({n})' for k, (c, n) in sorted(bym.items())))
    print('  胜出簇的支持机制族数  ' + '  '.join(f'{k}族:{100*c/n:4.1f}%({n})' for k, (c, n) in sorted(byf.items())))
    print(f'  若改按"支持机制族数"投票:{100*famvote_ok/N:6.2f}(Δ {100*(famvote_ok-vote_ok)/N:+.2f})')
