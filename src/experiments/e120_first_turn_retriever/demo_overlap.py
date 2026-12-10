"""四个检索通道拿到的示例集合,在首轮路径 vs 追问轮路径上的重合度。"""
import json, sys, itertools
sys.path.insert(0,'src'); sys.path.insert(0,'.')
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.planning.transition import TransitionIndex
from mtsql.data.loader import load_dialogues
ti=TransitionIndex('sparc'); dev=load_dialogues('sparc','dev')
CFG=[('e055 词面k6',6,False),('e054 词面k4',4,False),('e056 词面k8',8,False),('e057 向量k6',6,True)]
def key(e): return (e['cur_q'], e['cur_sql'])
first_q=[d['interaction'][0]['utterance'] for d in dev]
follow=[(d['interaction'][j-1]['utterance'], d['interaction'][j]['utterance']) for d in dev for j in range(1,len(d['interaction']))]
print(f'dev 首轮 {len(first_q)},追问轮 {len(follow)}\n')
print('=== 首轮路径(transition_turnaware:retrieve_first,form_bonus=0.2)===')
sets={}
for nm,k,emb in CFG:
    sets[nm]=[{key(e) for e in ti.retrieve_first(q,k=k,form_bonus=0.2)} for q in first_q]
for a,b in itertools.combinations([c[0] for c in CFG],2):
    j=sum(len(x&y)/max(len(x|y),1) for x,y in zip(sets[a],sets[b]))/len(first_q)
    inc=sum(1 for x,y in zip(sets[a],sets[b]) if x<=y or y<=x)/len(first_q)
    print(f'  {a:<12} ↔ {b:<12} 平均 Jaccard {j:.3f},一方完全包含另一方的轮次占 {100*inc:.1f}%')
print('\n=== 追问轮路径(retrieve:各自的检索器与 k)===')
sub=follow[:400]
sets2={}
for nm,k,emb in CFG:
    try:
        sets2[nm]=[{key(e) for e in ti.retrieve(cq,k,embed=emb,prev_q=pq)} for pq,cq in sub]
    except Exception as ex:
        print(f'  {nm}: 检索失败 {type(ex).__name__}: {str(ex)[:80]}'); sets2[nm]=None
ok=[c[0] for c in CFG if sets2.get(c[0])]
for a,b in itertools.combinations(ok,2):
    j=sum(len(x&y)/max(len(x|y),1) for x,y in zip(sets2[a],sets2[b]))/len(sub)
    inc=sum(1 for x,y in zip(sets2[a],sets2[b]) if x<=y or y<=x)/len(sub)
    print(f'  {a:<12} ↔ {b:<12} 平均 Jaccard {j:.3f},一方完全包含另一方的轮次占 {100*inc:.1f}%')
