#!/usr/bin/env python3
"""e335:_cs vs _dm 单链追问差异按"两链上一轮预测是否相同"分解;历史不同的轮再按各自上一轮对错分(级联 vs 检索)。用法:hist_split.py <sparc|cosql>"""
import os, sys, json
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path[:0] = ['.', 'src', 'src/experiments/e326_cosql_train_mirror']
from slot_swap import labeled
ds = sys.argv[1]; pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
L = {v: labeled(ds, [pre + 'subgoal_' + v] * 8, 'e334_' + pre + 'subgoal_' + v) for v in ('dm', 'cs')}
RAW = {v: {(str(t['dialog_id']), int(t['turn_id'])): (t['pred_sql'] or '').strip() for t in map(json.loads, open(f'src/runs/{pre}subgoal_{v}/traces.jsonl'))} for v in L}
ix = {(str(t['did']), int(t['tid'])): k for k, t in enumerate(L['dm'])}
OK = {v: [t['cands'][0]['ok'] for t in L[v]] for v in L}
F = [k for k, t in enumerate(L['dm']) if int(t['tid']) == 0]
print(f'######## {ds} train 首轮 dm {100*sum(OK["dm"][k] for k in F)/len(F):.1f} cs {100*sum(OK["cs"][k] for k in F)/len(F):.1f};首轮两链 SQL 相同 {100*sum(RAW["dm"][(str(L["dm"][k]["did"]),0)]==RAW["cs"][(str(L["dm"][k]["did"]),0)] for k in F)/len(F):.1f}%')
G = {}
for k, t in enumerate(L['dm']):
    j = int(t['tid'])
    if j == 0: continue
    p = (str(t['did']), j - 1); pk = ix[p]
    same = RAW['dm'][p] == RAW['cs'][p]
    key = '历史相同' if same else f'历史不同 上一轮 dm{"对" if OK["dm"][pk] else "错"}/cs{"对" if OK["cs"][pk] else "错"}'
    G.setdefault(key, []).append(k)
N = sum(len(v) for v in G.values())
for key in sorted(G):
    I = G[key]; n = len(I); w = sum(OK['cs'][k] and not OK['dm'][k] for k in I); l = sum(OK['dm'][k] and not OK['cs'][k] for k in I)
    print(f'  {key:24s} n={n:4d} dm {100*sum(OK["dm"][k] for k in I)/n:5.1f} cs {100*sum(OK["cs"][k] for k in I)/n:5.1f} 翻对/翻错 {w}/{l} 对全部追问贡献 {100*(w-l)/N:+.2f}')
I = [k for v in G.values() for k in v]
print(f'  全部追问 n={N} dm {100*sum(OK["dm"][k] for k in I)/N:.1f} cs {100*sum(OK["cs"][k] for k in I)/N:.1f}')
