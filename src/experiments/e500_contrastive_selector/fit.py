"""Train within-turn ranking; calibrate abstention on separate databases."""
import hashlib,random,sys,json,collections,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from encode import H,MODEL,path,dataset,AutoModelForSequenceClassification
torch.set_num_threads(2)
ROWS=dataset();SLICES=[];total=0
for sp,ds,r in ROWS:
    n=len(r['choices']);SLICES.append(slice(total,total+n));total+=n
def bucket(db):
    return int(hashlib.sha256(('e500/1/'+db).encode()).hexdigest(),16)%5
class Ranker(nn.Module):
    def __init__(self,mode):
        super().__init__()
        m=AutoModelForSequenceClassification.from_pretrained(MODEL)
        l=m.bert.encoder.layer[-1]
        self.att=l.attention.output;self.inter=l.intermediate;self.out=l.output
        self.pool=m.bert.pooler;self.classifier=m.classifier
        for param in self.parameters():param.requires_grad_(False)
        self.classifier.weight.requires_grad_(True)
        self.A=nn.Parameter(torch.randn(384,8)*.025,requires_grad=mode=='lora')
        self.B=nn.Parameter(torch.zeros(8,12,32),requires_grad=mode=='lora')
        self.eval()
    def forward(self,cache,idx):
        h,c,p=[x[idx].float() for x in cache[:3]]
        change=torch.einsum('bhr,rhd->bhd',p@self.A,self.B).flatten(1)
        v=self.att(c+change,h)
        v=self.out(self.inter(v),v)
        return self.classifier(self.pool(v[:,None])).flatten()
def train(cache,rows,mode):
    torch.manual_seed(500);m=Ranker(mode)
    p=[];weights=[]
    for i in rows:
        choices=ROWS[i][2]['choices'];o=SLICES[i].start
        discord=[j for j,c in enumerate(choices) if c['y']!=choices[0]['y']] if choices else []
        for j in discord:
            p.append([o,o+j] if choices[0]['y'] else [o+j,o]);weights.append(1/len(discord))
    pairs=torch.tensor(p);w=torch.tensor(weights)
    opt=torch.optim.AdamW([x for x in m.parameters() if x.requires_grad],lr=.001)
    for ep in range(8):
        for ids in torch.randperm(len(pairs)).split(48):
            pair=pairs[ids];pos,neg=m(cache,pair.flatten()).view(-1,2).T
            loss=(F.softplus(neg-pos)*w[ids]).sum()/w[ids].sum()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    with torch.no_grad():
        scores=torch.cat([m(cache,idx) for idx in torch.arange(total).split(128)]).numpy()
    return scores,{k:v.detach() for k,v in m.named_parameters() if v.requires_grad}
def decisions(scores,rows,threshold):
    sel={}
    for i in rows:
        v=scores[SLICES[i]];j=int(np.argmax(v)) if len(v) else 0
        sel[i]=j if j and v[j]-v[0]>threshold else 0
    return sel
def compare(picks):
    by=collections.defaultdict(list);qm=[0,0];events=[];changed=0
    for i,j in picks.items():
        sp,ds,r=ROWS[i];o=r['base'];y=r['choices'][j]['y'] if j else o
        if j:changed+=1
        if o!=y:
            qm[int(o)]+=1
            events.append([r['db'],r['did'],r['tid'],j,bool(y)])
        by[ds,r['did']].append((o,y))
    im=[0,0]
    for g in by.values():
        u,v=map(all,zip(*g))
        if u!=v:im[int(u)]+=1
    return dict(qm=qm,im=im,changed=changed,events=events)
def tune(scores,cal):
    choices=[0,.5,1,2,3,4,6,8,1000000]
    def utility(t):
        v=compare(decisions(scores,cal,t))
        return (v['qm'][0]-v['qm'][1],v['im'][0]-v['im'][1],-v['changed'],t)
    return max(choices,key=utility)
def main(arm):
    cache=torch.load(path(arm),map_location='cpu',weights_only=True)
    assert len(cache[0])==total
    # Check the CLS shortcut against the untouched full six-layer ranker.
    with torch.no_grad():err=(Ranker('head')(cache,torch.arange(96))-cache[-1][:96].float()).abs().max().item()
    assert err<.16,err
    trainids=[i for i,(s,_,_) in enumerate(ROWS) if s=='train']
    devids=[i for i,(s,_,_) in enumerate(ROWS) if s=='dev']
    devdb={ROWS[i][2]['db'] for i in devids}
    assert not {ROWS[i][2]['db'] for i in trainids}&devdb
    modes=['frozen','head','lora'];details={};final={}
    for mode in modes:
        oof={'cal':{},'raw':{}};folds=[]
        for fold in range(5):
            tr=[i for i in trainids if bucket(ROWS[i][2]['db']) not in (fold,(fold+1)%5)]
            cal=[i for i in trainids if bucket(ROWS[i][2]['db'])==(fold+1)%5]
            test=[i for i in trainids if bucket(ROWS[i][2]['db'])==fold]
            if mode=='frozen':scores=cache[-1].float().numpy();state={}
            else:scores,state=train(cache,tr,mode)
            threshold=tune(scores,cal);folds.append(threshold)
            for tag,t in [('cal',threshold),('raw',0)]:oof[tag].update(decisions(scores,test,t))
        # Final deployed model: same training/calibration database separation.
        cal=[i for i in trainids if bucket(ROWS[i][2]['db'])==0]
        tr=[i for i in trainids if bucket(ROWS[i][2]['db'])!=0]
        if mode!='frozen':scores,state=train(cache,tr,mode)
        threshold=tune(scores,cal)
        if mode!='frozen':torch.save(state,H/f'{arm}_{mode}.pt')
        details[mode]=dict(folds=folds,threshold=threshold,calibration=compare(decisions(scores,cal,threshold))['qm'])
        for tag,t in [('cal',threshold),('raw',0)]:
            groups={'oof':oof[tag], 'dev':decisions(scores,devids,t)}
            final[mode+'_'+tag]={s:{ds:compare({i:k for i,k in dec.items() if ROWS[i][1]==ds}) for ds in ['sparc','cosql']} for s,dec in groups.items()}
        print(arm,mode,threshold,flush=True)
    (H/f'result_{arm}.json').write_text(json.dumps(dict(scores=final,detail=details,max_reference_error=err)))
if __name__=='__main__':main(sys.argv[1])
