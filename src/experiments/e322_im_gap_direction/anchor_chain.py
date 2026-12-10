"""追问轮的 gold 依赖锚点:与之前各轮 gold 的 表+列 Jaccard 最大者。分 上一轮 / 更早轮 / 无依赖(最大 J<0.2),按类看池表现。"""
import json, os, sys, itertools
import numpy as np
from collections import defaultdict
REPO='/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0]=[REPO,'src','src/experiments/e273_select_train','src/experiments/e316_paper_runs']
import sel as S, sqlglot
from sqlglot import exp
def feat(sql):
    try: a=sqlglot.parse_one(sql,read='sqlite')
    except Exception: return set()
    return {'T:'+t.name.lower() for t in a.find_all(exp.Table)}|{'C:'+c.name.lower() for c in a.find_all(exp.Column)}
J=lambda a,b: len(a&b)/max(1,len(a|b))
for name in ('cache_dev_e313b','cache_dev_e316cfz'):
    T=json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    by=defaultdict(dict)
    for i,t in enumerate(T): by[t['did']][t['tid']]=i
    q=np.array([bool(S.select(t,prune=False,use_route=False)['ok']) for t in T])
    ok=np.array([[c['ok'] for c in t['cands']] for t in T])
    sig=[[(S.exq(c['sql'],t['db']) or {}).get('sig') for c in t['cands']] for t in T]
    cat={}
    for d,m in by.items():
        for j in m:
            if j==0: continue
            g=feat(T[m[j]]['gold']); s=[J(g,feat(T[m[h]]['gold'])) for h in range(j) if h in m]
            if not s: continue
            mx=max(s); cat[m[j]]='无依赖' if mx<0.2 else ('上一轮' if s[-1]>=mx-1e-9 else '更早轮')
    NM=['P1结构词面','P2先规划','P3最小编辑','P4结构语义','P5非思考','P6先定操作','P7自足改写','P8结构编辑']
    print('==',name)
    for c in ('上一轮','更早轮','无依赖'):
        idx=[i for i,v in cat.items() if v==c]
        acc=ok[idx].mean(0)
        wrong=[i for i in idx if not q[i]]
        minor=[i for i in wrong if ok[i].any()]
        print(f'  {c} n={len(idx)} 投票 {100*q[idx].mean():.1f} | 逐链 '+' '.join(f'{NM[k]} {100*acc[k]:.0f}' for k in range(8)))
        print(f'     投票错 {len(wrong)} 轮,其中池内有正解 {len(minor)};正解来自各链次数 '+' '.join(f'{NM[k]}:{int(ok[minor,k].sum())}' for k in range(8)))
