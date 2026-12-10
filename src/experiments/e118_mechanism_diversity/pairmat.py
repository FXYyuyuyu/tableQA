import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
H='/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e117'
sys.path.insert(0,'/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E
EXTRA=json.load(open(f'{H}/extra_channels.json',encoding='utf-8'))
R=[json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl',encoding='utf-8')]
N=len(R); NAMES=[c['name'] for c in R[0]['cands']]+list(EXTRA)
SHORT={'e055_retr_k6':'e055·词面k6','e054_retrieval':'e054·词面k4','e056_retr_k8':'e056·词面k8','e057_retr_embed':'e057·向量k6',
 'e005_full_qwen':'e005·无示例(不展开)','e007_mult_qwen':'e007·多重性(不展开)','e020_think_iso_retrieval':'e020·同构k2',
 'NL_only':'NL·仅问句历史','e117a_linkprune':'e117a·链接前置','e117b_edit':'e117b·编辑式(不展开)','e115b_first_pool_form':'e115b·首轮池k6'}
def sj(a):
    sql,db=a; e=E.executor.run(sql or '',db)
    if e.status!='ok': return a,None
    return a,(tuple(sorted(map(tuple,e.rows),key=repr)),len(e.columns))
SQ=[[c['sql'] or '' for c in r['cands']]+[EXTRA[n]['sql'].get(str(t),'') for n in EXTRA] for t,r in enumerate(R)]
TS=[[bool(c['ts']) for c in r['cands']]+[bool(EXTRA[n]['ts'].get(str(t),False)) for n in EXTRA] for t,r in enumerate(R)]
jobs=sorted({(SQ[t][i],R[t]['db_id']) for t in range(N) for i in range(len(NAMES))})
with ProcessPoolExecutor(max_workers=20) as ex: EX=dict(ex.map(sj,jobs,chunksize=64))
SIG=[[EX[(SQ[t][i],R[t]['db_id'])] for i in range(len(NAMES))] for t in range(N)]
n=len(NAMES)
print('两两**执行结果相同率**(越高越像):')
print('           '+''.join(f'{i:>6}' for i in range(n)))
for i in range(n):
    row=''
    for j in range(n):
        if i==j: row+='     -'
        else:
            same=sum(1 for t in range(N) if SIG[t][i] is not None and SIG[t][i]==SIG[t][j])
            row+=f'{100*same/N:>6.1f}'
    print(f'{i:>2} {SHORT[NAMES[i]]:<22}'[:24]+row)
print('\n最像的 8 对(执行结果相同率):')
pr=[]
for i,j in itertools.combinations(range(n),2):
    same=sum(1 for t in range(N) if SIG[t][i] is not None and SIG[t][i]==SIG[t][j])
    bw=sum(1 for t in range(N) if not TS[t][i] and not TS[t][j] and SIG[t][i]==SIG[t][j])
    we=sum(1 for t in range(N) if not TS[t][i] or not TS[t][j])
    pr.append((100*same/N,100*bw/max(we,1),SHORT[NAMES[i]],SHORT[NAMES[j]]))
for a,b,x,y in sorted(pr,reverse=True)[:8]: print(f'  {x} ↔ {y}: 结果相同 {a:.1f}%,同错 {b:.1f}%')
print('\n最不像的 6 对:')
for a,b,x,y in sorted(pr)[:6]: print(f'  {x} ↔ {y}: 结果相同 {a:.1f}%,同错 {b:.1f}%')
