"""Profile the original seven procedures on all follow-ups without changing them."""
from run import *
from collections import defaultdict,Counter
def kind(text):
    q=text.rsplit('|',1)[-1].lower()
    for cat,pat in [('度量','how many|number of|average|sum|total|mean'),('极值','most|least|highest|lowest|largest|smallest|top|sort|order'),('展示','name|names|id|ids|show|list|give')]:
        if re.search(r'\b(?:'+pat+r')\b',q):return cat
    return '其他'
def run():
    data={}
    for ds,split in itertools.product(('sparc','cosql'),('train','dev')):
        _,_,_,m=sources(ds,split);f=read(next(X.glob('e498*/features_'+split+'_'+ds+'.json')))
        groups=defaultdict(list)
        for row,x in zip(f,m):
            if row['tid']:groups[kind(x['q'])].append(row['flags'])
        data[ds+'_'+split]={k:dict(n=len(rows),correct=[sum(r[j] for r in rows) for j in range(7)],unique=[sum(r[j] and sum(r)==1 for r in rows) for j in range(7)]) for k,rows in groups.items()}
    (H/'profiles.json').write_text(json.dumps(data,indent=1))
    p=H/'PROFILES.md';ls=['# 原七链按追问用语的互补性','','按明确度量词、极值排序词、展示或字段词、其他顺序互斥分桶。CoSQL 含澄清时只取最后一个片段，简短确认可能落入其他桶。每格为该槽正确数 / 该槽为七链唯一正确的轮数。槽位差异混合了四个因素，不作流程因果归因。','','| 集合 | 问句线索 | 轮数 | P1 | P2 | P3 | P4 | P5 | P6 | P7 |','|---|---|---:|---|---|---|---|---|---|---|']
    for label,g in data.items():
        for cat,v in g.items():ls.append('| '+' | '.join([label,cat,str(v['n'])]+[f'{c}/{u}' for c,u in zip(v['correct'],v['unique'])])+' |')
    p.write_text('\n'.join(ls)+'\n')
if __name__=='__main__':run()
