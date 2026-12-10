#!/usr/bin/env python3
"""e335 用户第 4 点(零 GPU,train,两链历史相同的追问轮):骨架重排(cs)vs 词面(dm)按"推理时可得的路由信号"分层。
路由信号:R1 问句含回指词(transition._BACKREF,现役 classify_op 用的同一正则);R2 问句与上一问词 Jaccard ≥0.3(同模板平行改写);
另报 gold 代理"上一轮 gold 的 WHERE 条件全部不在本轮"(新条件 / 新问题)。用法:route_check.py <sparc|cosql>"""
import os, sys, re, json
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path[:0] = ['.', 'src', 'src/experiments/e326_cosql_train_mirror']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
from slot_swap import labeled
src = open('src/experiments/e335_flow_paradigms/diag_retr.py').read()
ns = {'exp': __import__('sqlglot').exp, 'sqlglot': __import__('sqlglot')}; exec(src[src.index('def nrm('):src.index('TOK = lambda')], ns); feats = ns['feats']
ds = sys.argv[1]; pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
L = {v: labeled(ds, [pre + 'subgoal_' + v] * 8, 'e334_' + pre + 'subgoal_' + v) for v in ('th', 'dm', 'cs')}
RAW = {v: {(str(t['dialog_id']), int(t['turn_id'])): (t['pred_sql'] or '').strip() for t in map(json.loads, open(f'src/runs/{pre}subgoal_{v}/traces.jsonl'))} for v in ('dm', 'cs')}
OK = {v: [t['cands'][0]['ok'] for t in L[v]] for v in L}
T = L['dm']; Q = {(str(t['did']), int(t['tid'])): t for t in T}
qt = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower())); J = lambda a, b: len(a & b) / max(1, len(a | b))
G = {}
for k, t in enumerate(T):
    j = int(t['tid'])
    if j == 0: continue
    p = Q[(str(t['did']), j - 1)]
    if RAW['dm'][(str(t['did']), j - 1)] != RAW['cs'][(str(t['did']), j - 1)]: continue
    back = bool(TR._BACKREF.search(' ' + t['q'].lower() + ' ')); par = J(qt(t['q']), qt(p['q'])) >= 0.3
    fp, fc = feats(p['gold']), feats(t['gold'])
    drop = bool(fp and fc and fp['where'] and not (fp['where'] & fc['where']))
    for key in (f'R1 回指词{"有" if back else "无"}', f'R2 与上一问相似{"高" if par else "低"}', f'R1×R2 {"有" if back else "无"}回指·{"高" if par else "低"}相似', f'gold:上一轮条件全丢{"是" if drop else "否"}'):
        G.setdefault(key, []).append(k)
print(f'######## {ds} train 历史相同追问 n={len(G["R1 回指词有"]) + len(G["R1 回指词无"])}')
for key in sorted(G):
    I = G[key]; n = len(I); w = sum(OK['cs'][k] and not OK['dm'][k] for k in I); l = sum(OK['dm'][k] and not OK['cs'][k] for k in I)
    wd = sum(OK['dm'][k] and not OK['th'][k] for k in I); ld = sum(OK['th'][k] and not OK['dm'][k] for k in I)
    print(f'  {key:22s} n={n:4d} th {100*sum(OK["th"][k] for k in I)/n:5.1f} dm {100*sum(OK["dm"][k] for k in I)/n:5.1f} cs {100*sum(OK["cs"][k] for k in I)/n:5.1f} | 示例 dm−th {wd}/{ld} | 骨架重排 cs−dm {w}/{l}({100*(w-l)/n:+.1f})')
