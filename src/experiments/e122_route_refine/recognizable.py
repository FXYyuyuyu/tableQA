"""在"现役 8 条全错"的轮次上,新路线带来的正解是否**可能被选择端识别**:
看正解签名有几条候选背书,以及此时旧池最大(错误)簇有多大。"""
import json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E
CH=json.load(open('/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e115/chan_eval.json',encoding='utf-8'))
NEW=['e118a_plan2','e118b_rewrite','e118c_exechist','e118d_compedit','e117b_edit','e117a_linkprune']
SH={'e118a_plan2':'两步规划','e118b_rewrite':'问题展开','e118c_exechist':'执行结果历史','e118d_compedit':'编辑词表','e117b_edit':'编辑式','e117a_linkprune':'链接前置'}
R=[json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl',encoding='utf-8')]
N=len(R); BASE=[c['name'] for c in R[0]['cands']]; NAMES=BASE+NEW
def sj(a):
    sql,db=a; e=E.executor.run(sql or '',db)
    if e.status!='ok': return a,None
    rows=tuple(sorted(map(tuple,e.rows),key=repr)); cols=tuple(c.lower() for c in e.columns)
    return a,((rows,len(cols)) if rows else ((),cols))
SQ=[[c['sql'] or '' for c in r['cands']]+[CH[n]['sql'].get(str(t),'') for n in NEW] for t,r in enumerate(R)]
TS=[[bool(c['ts']) for c in r['cands']]+[bool(CH[n]['ts'].get(str(t),False)) for n in NEW] for t,r in enumerate(R)]
jobs=sorted({(SQ[t][i],R[t]['db_id']) for t in range(N) for i in range(len(NAMES))})
with ProcessPoolExecutor(max_workers=20) as ex: EX=dict(ex.map(sj,jobs,chunksize=64))
SIG=[[EX[(SQ[t][i],R[t]['db_id'])] for i in range(len(NAMES))] for t in range(N)]
old=range(8); new=range(8,len(NAMES))
allwrong=[t for t in range(N) if not any(TS[t][i] for i in old)]
solved=[t for t in allwrong if any(TS[t][i] for i in new)]
print(f'现役 8 条全错 {len(allwrong)} 轮;新路线能解 {len(solved)} 轮(+{100*len(solved)/N:.2f}pp oracle)\n')
cnt=Counter(); big=Counter(); winnable=0; rows=[]
for t in solved:
    corr={SIG[t][i] for i in new if TS[t][i]}
    votes=max(sum(1 for i in range(len(NAMES)) if SIG[t][i]==s) for s in corr)   # 正解签名最多有几票
    g=defaultdict(int)
    for i in old:
        if SIG[t][i] is not None: g[SIG[t][i]]+=1
    mx=max(g.values()) if g else 0                                              # 旧池最大(错误)簇
    cnt[votes]+=1; big[mx]+=1
    if votes>=mx: winnable+=1
    rows.append((votes,mx))
print('正解签名的票数分布(在 14 条池里):'+', '.join(f'{k} 票 {v} 轮' for k,v in sorted(cnt.items())))
print('同轮旧池最大错误簇的大小分布:'+', '.join(f'{k} 条 {v} 轮' for k,v in sorted(big.items())))
print(f'\n**正解票数 ≥ 旧池最大错误簇** 的轮次:{winnable}/{len(solved)}  ⇒ 纯多数票最多能收 {winnable} 轮(+{100*winnable/N:.2f}pp)')
print(f'其余 {len(solved)-winnable} 轮即使正解进池,多数票也必然选不中。')
print('\n按新路线拆:每条在这些轮上"带背书(≥2 票)"的次数')
for k,n in enumerate(NEW):
    i=8+k
    a=sum(1 for t in solved if TS[t][i])
    b=sum(1 for t in solved if TS[t][i] and sum(1 for j in range(len(NAMES)) if SIG[t][j]==SIG[t][i])>=2)
    print(f'  {SH[n]:<10} 解出 {a:>3} 轮,其中有背书 {b:>3} 轮')
