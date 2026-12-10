"""低共识轮追加候选:池最大簇 ≤τ 票时,把 8 条储备 8B 通道的答案加入再投票(16 选)。零 GPU,SParC dev,复刻栈。"""
import json, os, sys, copy
import numpy as np
REPO='/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0]=[REPO,'src','src/experiments/e273_select_train','src/experiments/e316_paper_runs']
import sel as S, p0_core as P
RES=['e160d_shape','e120_e057_fp_embed','e121b_e020_local','e142_nl_det','e118c_exechist','e117a_linkprune','e139_e007','e139_rewrite']
T=json.load(open('src/experiments/e273_select_train/cache_dev_e313b.json'))
R=S.prepare('dev', None, runs=RES, tag='resv8_e322')
assert [(t['did'],t['tid']) for t in T]==[(t['did'],t['tid']) for t in R]
sel=lambda t: bool(S.select(t,prune=False,use_route=False)['ok'])
base=np.array([sel(t) for t in T])
def top(t):
    g={}
    for c in t['cands']:
        e=S.exq(c['sql'],t['db'])
        if e: g[e['sig']]=g.get(e['sig'],0)+1
    return max(g.values()) if g else 0
v=np.array([top(t) for t in T]); ok_res=np.array([[c['ok'] for c in r['cands']] for r in R])
print(f'基线 {P.fmt(P.metr(T,base))};储备 8 链单链均值 {100*ok_res.mean():.1f}')
for tau in (8,4,3,2):
    q=[]
    for t,r,vv in zip(T,R,v):
        if vv<=tau:
            t2=copy.deepcopy(t); t2['cands']=t['cands']+[dict(c,slot=8+c['slot']) for c in r['cands']]; q.append(sel(t2))
        else: q.append(sel(t))
    q=np.array(q); m=P.metr(T,q); w=P.wl(T,base,q)
    print(f'τ={tau}(作用 {int((v<=tau).sum())} 轮) {P.fmt(m)} | 轮 {w[0]}/{w[1]} 段 {w[2]}/{w[3]}')
