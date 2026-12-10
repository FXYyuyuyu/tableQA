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
    D=[sorted(m.values(), key=lambda i:T[i]['tid']) for m in by.values()]
    IM=lambda x: 100*np.mean([x[v].all() for v in D])
    na=[i for i,v in cat.items() if v!='上一轮']
    q1=q.copy(); q1[na]=ok[na].any(1)
    q2=q.copy(); q2[na]=True
    print(f'{name}: 现 QM {100*q.mean():.2f} IM {IM(q):.2f} | 非上一轮锚点轮 {len(na)} 取 pass@8: QM {100*q1.mean():.2f} IM {IM(q1):.2f} | 全对上限: QM {100*q2.mean():.2f} IM {IM(q2):.2f}')
