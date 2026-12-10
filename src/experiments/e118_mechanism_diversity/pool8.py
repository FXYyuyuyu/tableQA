import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E
CH=json.load(open('/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e115/chan_eval.json',encoding='utf-8'))
NEW=['e118a_plan2','e118b_rewrite','e118c_exechist','e118d_compedit','e117b_edit','e117a_linkprune','e115b_first_pool_form']
R=[json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl',encoding='utf-8')]
N=len(R); BASE=[c['name'] for c in R[0]['cands']]; NAMES=BASE+NEW; IDX={n:i for i,n in enumerate(NAMES)}
def sj(a):
    sql,db=a; e=E.executor.run(sql or '',db)
    if e.status!='ok': return a,None
    rows=tuple(sorted(map(tuple,e.rows),key=repr)); cols=tuple(c.lower() for c in e.columns)
    return a,((rows,len(cols)) if rows else ((),cols),cols)
SQ=[[c['sql'] or '' for c in r['cands']]+[CH[n]['sql'].get(str(t),'') for n in NEW] for t,r in enumerate(R)]
TS=[[bool(c['ts']) for c in r['cands']]+[bool(CH[n]['ts'].get(str(t),False)) for n in NEW] for t,r in enumerate(R)]
jobs=sorted({(SQ[t][i],R[t]['db_id']) for t in range(N) for i in range(len(NAMES))})
with ProcessPoolExecutor(max_workers=20) as ex: EX=dict(ex.map(sj,jobs,chunksize=64))
SIG=[[(EX[(SQ[t][i],R[t]['db_id'])] or (None,None))[0] for i in range(len(NAMES))] for t in range(N)]
COL=[[(EX[(SQ[t][i],R[t]['db_id'])] or (None,None))[1] for i in range(len(NAMES))] for t in range(N)]
FRM=[[float(E.SIGN@E.form(SQ[t][i])) for i in range(len(NAMES))] for t in range(N)]
def pick(t,sub):
    g=defaultdict(list)
    for i in sub:
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return sub[0]
    s=max(g,key=lambda s:(len(g[s]),-min(g[s]))); mem=g[s]
    if len(mem)<2: return min(mem)
    lv=[i for i in mem if COL[t][i] is not None]
    if len(lv)>=2:
        cc=Counter(COL[t][i] for i in lv); top=max(cc.items(),key=lambda kv:kv[1])[0]; lv=[i for i in lv if COL[t][i]==top]
    else: lv=mem
    return max(lv,key=lambda i:(FRM[t][i],-i))
def rep(ch):
    sub=tuple(sorted(IDX[c] for c in ch))
    qm=100*sum(TS[t][pick(t,sub)] for t in range(N))/N
    orc=100*sum(any(TS[t][i] for i in sub) for t in range(N))/N
    solo=sum(1 for t in range(N) if sum(TS[t][i] for i in sub)==1 and any(TS[t][i] for i in sub))
    ag=[]
    for a,b in itertools.combinations(sub,2):
        ag.append(100*sum(1 for t in range(N) if SIG[t][a] is not None and SIG[t][a]==SIG[t][b])/N)
    cl=sum(len({SIG[t][i] for i in sub if SIG[t][i] is not None}) for t in range(N))/N
    return qm,orc,solo,sum(ag)/len(ag),cl
POOLS={
 '现役 8 条':BASE,
 '机制多样 8 条':['e055_retr_k6','e057_retr_embed','e020_think_iso_retrieval','e005_full_qwen','e007_mult_qwen','e117b_edit','e118b_rewrite','e118d_compedit'],
 '机制多样 8 条(含两步规划,去 e020)':['e055_retr_k6','e057_retr_embed','e118a_plan2','e005_full_qwen','e007_mult_qwen','e117b_edit','e118b_rewrite','e118d_compedit'],
 '现役 8 + 三条通过者(11)':BASE+['e118b_rewrite','e118d_compedit','e117b_edit'],
 '全部 15 条':NAMES,
}
print(f"{'池':<34}{'条数':>4}{'QM-TS':>8}{'oracle':>8}{'未收割':>8}{'独有正解':>9}{'平均相同率':>11}{'平均簇数':>9}")
for nm,ch in POOLS.items():
    q,o,s,a,c=rep(ch)
    print(f'{nm:<36}{len(ch):>4}{q:>8.2f}{o:>8.2f}{o-q:>8.2f}{s:>9}{a:>10.1f}%{c:>9.2f}')
