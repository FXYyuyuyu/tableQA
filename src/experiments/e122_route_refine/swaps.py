import json, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E
CH=json.load(open('/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e115/chan_eval.json',encoding='utf-8'))
NEW=['e119a_edit_think','e117b_edit','e118a_plan2','e118b_rewrite','e119b_rewrite_fp','e118d_compedit','e118c_exechist','e117a_linkprune','e115b_first_pool_form']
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
def st(ch):
    sub=tuple(sorted(IDX[c] for c in ch))
    q=100*sum(TS[t][pick(t,sub)] for t in range(N))/N
    o=100*sum(any(TS[t][i] for i in sub) for t in range(N))/N
    return q,o
CUR=BASE
cases={'现役 8 条':CUR}
for old,new in [('e007_mult_qwen','e117b_edit'),('e007_mult_qwen','e119a_edit_think'),
                ('e005_full_qwen','e117b_edit'),('e056_retr_k8','e119a_edit_think'),
                ('e056_retr_k8','e118a_plan2'),('e054_retrieval','e117b_edit'),
                ('e020_think_iso_retrieval','e119a_edit_think')]:
    ch=[new if c==old else c for c in CUR]
    cases[f'{old}→{new}']=ch
cases['现役8+编辑式(9)']=CUR+['e117b_edit']
cases['现役8+编辑式+编辑式展开(10)']=CUR+['e117b_edit','e119a_edit_think']
print(f"{'池':<44}{'QM-TS':>8}{'oracle':>8}")
for nm,ch in cases.items():
    q,o=st(ch); print(f'{nm:<46}{q:>8.2f}{o:>8.2f}')
