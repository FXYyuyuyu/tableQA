"""在储备池上检验:等权计数 vs 按候选可靠度加权。权重按**数据库分折**交叉验证估计(不在留出折上拟合)。"""
import json, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E
CH=json.load(open('/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e115/chan_eval.json',encoding='utf-8'))
NEW=['e119a_edit_think','e117b_edit','e118a_plan2','e118b_rewrite','e119b_rewrite_fp','e118d_compedit','e118c_exechist','e117a_linkprune']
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
DB=[R[t]['db_id'] for t in range(N)]; dbs=sorted(set(DB))
folds=[[d for j,d in enumerate(dbs) if j%5==f] for f in range(5)]
FT=[[t for t in range(N) if DB[t] in f] for f in folds]
def rep(t,mem):
    if len(mem)<2: return min(mem)
    lv=[i for i in mem if COL[t][i] is not None]
    if len(lv)>=2:
        cc=Counter(COL[t][i] for i in lv); top=max(cc.items(),key=lambda kv:kv[1])[0]; lv=[i for i in lv if COL[t][i]==top]
    else: lv=mem
    return max(lv,key=lambda i:(FRM[t][i],-i))
def run(sub,W=None,turns=None):
    turns=turns if turns is not None else range(N); ok=0
    for t in turns:
        g=defaultdict(list)
        for i in sub:
            if SIG[t][i] is not None: g[SIG[t][i]].append(i)
        if not g: continue
        if W is None: s=max(g,key=lambda s:(len(g[s]),-min(g[s])))
        else: s=max(g,key=lambda s:(sum(W[i] for i in g[s]),-min(g[s])))
        ok+=TS[t][rep(t,g[s])]
    return 100*ok/len(list(turns))
POOLS={'现役 8 条':tuple(range(8)),'储备池 16 条':tuple(range(len(NAMES))),
       '现役8+编辑式+展开编辑式+两步规划(11)':tuple(range(8))+(8,9,10)}
for nm,sub in POOLS.items():
    plain=run(sub)
    # 交叉验证权重:在其余 4 折上估计各候选准确率,应用到留出折
    ok=0; tot=0
    for f in range(5):
        tr=[t for g in range(5) if g!=f for t in FT[g]]
        W={i:sum(TS[t][i] for t in tr)/len(tr) for i in sub}
        for t in FT[f]:
            g=defaultdict(list)
            for i in sub:
                if SIG[t][i] is not None: g[SIG[t][i]].append(i)
            if not g: tot+=1; continue
            s=max(g,key=lambda s:(sum(W[i] for i in g[s]),-min(g[s])))
            ok+=TS[t][rep(t,g[s])]; tot+=1
    # 幂次加权(强调强候选):w = acc^p
    best=None
    for p in (2,4,8):
        ok2=0
        for f in range(5):
            tr=[t for g in range(5) if g!=f for t in FT[g]]
            W={i:(sum(TS[t][i] for t in tr)/len(tr))**p for i in sub}
            for t in FT[f]:
                g=defaultdict(list)
                for i in sub:
                    if SIG[t][i] is not None: g[SIG[t][i]].append(i)
                if not g: continue
                s=max(g,key=lambda s:(sum(W[i] for i in g[s]),-min(g[s])))
                ok2+=TS[t][rep(t,g[s])]
        if best is None or ok2>best[1]: best=(p,ok2)
    spread=max(100*sum(TS[t][i] for t in range(N))/N for i in sub)-min(100*sum(TS[t][i] for t in range(N))/N for i in sub)
    print(f'{nm:<34} 等权 {plain:6.2f} | CV 加权 {100*ok/tot:6.2f} | CV 幂加权(p={best[0]}) {100*best[1]/N:6.2f} | 强弱跨度 {spread:.1f}pp')
