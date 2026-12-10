import json, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E
CH=json.load(open('/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e115/chan_eval.json',encoding='utf-8'))
NEW=['e119a_edit_think','e117b_edit','e118a_plan2','e118b_rewrite','e119b_rewrite_fp','e118d_compedit','e118c_exechist','e117a_linkprune']
SH={'e119a_edit_think':'编辑式+展开','e117b_edit':'编辑式(不展开)','e118a_plan2':'两步规划','e118b_rewrite':'问题展开',
    'e119b_rewrite_fp':'问题展开+首轮池','e118d_compedit':'编辑词表','e118c_exechist':'执行结果历史','e117a_linkprune':'链接前置'}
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
CUR=tuple(range(8)); ALL=tuple(range(len(NAMES)))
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
qm=lambda sub:100*sum(TS[t][pick(t,sub)] for t in range(N))/N
orc=lambda sub:100*sum(any(TS[t][i] for i in sub) for t in range(N))/N
bq,bo=qm(CUR),orc(CUR)
allwrong=[t for t in range(N) if not any(TS[t][i] for i in CUR)]
print(f'现役 8 条:QM-TS {bq:.2f},oracle {bo:.2f};全错 {len(allwrong)} 轮\n')
print(f"{'路线':<18}{'单链':>7}{'首轮':>7}{'补缺':>6}{'带背书':>7}{'独有':>6}{'相同率':>8}{'Δoracle':>9}{'单加后QM':>11}")
rows={}
for k,n in enumerate(NEW):
    i=8+k; sub=CUR+(i,)
    new=[t for t in allwrong if TS[t][i]]
    corr=sum(1 for t in new if sum(1 for j in ALL if SIG[t][j]==SIG[t][i])>=2)
    solo=sum(1 for t in range(N) if TS[t][i] and not any(TS[t][j] for j in CUR))
    agr=100*sum(sum(1 for t in range(N) if SIG[t][i] is not None and SIG[t][i]==SIG[t][j])/N for j in CUR)/8
    q=qm(sub); o=orc(sub)
    first=[t for t in range(N) if R[t]['turn_id']==0]
    fa=100*sum(TS[t][i] for t in first)/len(first)
    rows[n]=dict(single=100*sum(TS[t][i] for t in range(N))/N,first=fa,new=len(new),corr=corr,solo=solo,agree=agr,do=o-bo,q=q)
    d=rows[n]
    print(f"{SH[n]:<20}{d['single']:>7.2f}{d['first']:>7.2f}{d['new']:>6}{d['corr']:>7}{d['solo']:>6}{d['agree']:>7.1f}%{d['do']:>+9.2f}{d['q']:>8.2f}({d['q']-bq:+.2f})")
print(f'\n全部 16 条储备池:QM-TS {qm(ALL):.2f},oracle {orc(ALL):.2f}(现役 {bo:.2f})')
solved=[t for t in allwrong if any(TS[t][i] for i in range(8,len(NAMES)))]
win=0
for t in solved:
    corrs={SIG[t][i] for i in range(8,len(NAMES)) if TS[t][i]}
    v=max(sum(1 for i in ALL if SIG[t][i]==s) for s in corrs)
    g=defaultdict(int)
    for i in CUR:
        if SIG[t][i] is not None: g[SIG[t][i]]+=1
    if v>=(max(g.values()) if g else 0): win+=1
print(f'新路线合计补缺 {len(solved)} 轮(+{100*len(solved)/N:.2f}pp oracle);其中正解票数 ≥ 旧池最大错误簇的 {win} 轮(数票类上限 +{100*win/N:.2f}pp)')
