import json, os, sys, itertools
import numpy as np
from collections import defaultdict
REPO='/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0]=[REPO,'src','src/experiments/e273_select_train','src/experiments/e316_paper_runs']
import sel as S, p0_core as P
for name in ('cache_dev_e313b','cache_dev_e316cfz'):
    T=json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    q=np.array([bool(S.select(t,prune=False,use_route=False)['ok']) for t in T])
    ok=np.array([[c['ok'] for c in t['cands']] for t in T]); tid=np.array([t['tid'] for t in T])
    sig=[[(S.exq(c['sql'],t['db']) or {}).get('sig') for c in t['cands']] for t in T]
    D=P.dlgs(T); first=np.array([q[v[0]] for v in D]); allok=np.array([q[v].all() for v in D])
    fail=[v for v in D if not q[v].all()]; nerr=np.mean([(~q[v]).sum() for v in fail])
    print(f'== {name}: QM {100*q.mean():.2f} IM {100*allok.mean():.2f} | 首轮 {100*first.mean():.2f} × P(其余全对|首轮对) {100*allok[first].mean():.2f}')
    print(f'   失败段 {len(fail)},平均错轮 {nerr:.2f};只错 1 轮段 {sum((~q[v]).sum()==1 for v in fail)},其中只错首轮 {sum((~q[v]).sum()==1 and not q[v[0]] for v in fail)}')
    for nm,m in (('首轮',tid==0),('追问',tid>0)):
        idx=np.where(m)[0]
        agree=np.mean([np.mean([sig[i][a] is not None and sig[i][a]==sig[i][b] for a,b in itertools.combinations(range(8),2)]) for i in idx])
        single=ok[idx].mean(0); 
        print(f'   {nm}: 单链 均值 {100*single.mean():.1f} 最强 {100*single.max():.1f} | 投票 {100*q[idx].mean():.1f} | pass@8 {100*ok[idx].any(1).mean():.1f} | 两两一致 {100*agree:.1f}% | 8 链全同 {100*np.mean([len(set(sig[i]))==1 for i in idx]):.1f}%')
