"""加入一条新路线后,原本选对的轮次为什么变错:分解为①新候选把某个错误簇顶成最大 ②新候选进了胜出簇改变代表 ③平票顺序变化。"""
import json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E
CH=json.load(open('/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e115/chan_eval.json',encoding='utf-8'))
NEW=['e117b_edit','e119a_edit_think','e118a_plan2']
R=[json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl',encoding='utf-8')]
N=len(R); BASE=[c['name'] for c in R[0]['cands']]; NAMES=BASE+NEW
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
CUR=tuple(range(8))
def sel(t,sub):
    g=defaultdict(list)
    for i in sub:
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return sub[0],None,g
    s=max(g,key=lambda s:(len(g[s]),-min(g[s]))); mem=g[s]
    if len(mem)<2: return min(mem),s,g
    lv=[i for i in mem if COL[t][i] is not None]
    if len(lv)>=2:
        cc=Counter(COL[t][i] for i in lv); top=max(cc.items(),key=lambda kv:kv[1])[0]; lv=[i for i in lv if COL[t][i]==top]
    else: lv=mem
    return max(lv,key=lambda i:(FRM[t][i],-i)),s,g
for k,n in enumerate(NEW):
    i=8+k; sub=CUR+(i,); cnt=Counter(); fix=0
    for t in range(N):
        a,sa,_=sel(t,CUR); b,sb,_=sel(t,sub)
        if TS[t][a] and not TS[t][b]:
            if sa!=sb: cnt['① 胜出簇被顶掉(新候选加入了另一个簇)']+=1
            elif a!=b and SIG[t][i]==sa: cnt['② 新候选进了胜出簇,改变了代表']+=1
            else: cnt['③ 其他']+=1
        elif TS[t][b] and not TS[t][a]: fix+=1
    print(f'{n}: 修好 {fix},改坏 {sum(cnt.values())} → '+'; '.join(f'{k2} {v}' for k2,v in cnt.most_common()))
