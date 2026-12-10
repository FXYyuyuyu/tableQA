"""Train an oriented veto/override comparator; separate vote prior and learned text."""
from fit import *
arm=sys.argv[1] if len(sys.argv)>1 else 'diff'
idx=json.loads((H/('pair_noprobe.json' if arm in ('noprobe','augnoprobe') else 'pair_index.json')).read_text())
rows=[];start=[]
for i,g in enumerate(idx):
    start.append(len(rows))
    for j,k,na,nb,same in g:
        a,b=ROWS[i][2]['choices'][0],ROWS[i][2]['choices'][j]
        rows.append((i,k,na,nb,same,int(b['y'])-int(a['y'])))
midx=torch.tensor([x[1] for x in rows])
vote=torch.tensor([[1,math.log1p(b)-math.log1p(a),a/7,b/7,s] for _,_,a,b,s,_ in rows],dtype=torch.float32)
target=torch.tensor([x[-1]>0 for x in rows],dtype=torch.float32)
def learn(cache,tr,mode,augdata=None):
    torch.manual_seed(500);m=Ranker('lora')
    prior=nn.Linear(5,1,bias=False);prior.weight.data[:]=torch.tensor([[-1.,1.,0.,0.,0.]])
    scale=nn.Parameter(torch.tensor(.15))
    def margin(ids):
        v=prior(vote[ids]).flatten()
        if mode=='vote':return v
        pos=midx[ids]
        return v+scale*(m(cache,pos+1)-m(cache,pos))
    if augdata is not None:
        ax,metadata=augdata;dbs={ROWS[i][2]['db'] for i in tr}
        allowed=torch.tensor([i for i,e in enumerate(metadata) if e['db'] in dbs])
        auxopt=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=.001)
        for ep in range(4):
            for z in allowed[torch.randperm(len(allowed))].split(48):
                pos,neg=m(ax,torch.stack((2*z,2*z+1),1).flatten()).view(-1,2).T
                l=F.softplus(neg-pos).mean();auxopt.zero_grad();l.backward();auxopt.step()
    ids=[n for n,r in enumerate(rows) if r[0] in tr and r[-1]]
    trainids=torch.tensor(ids)
    norm=collections.Counter(rows[n][0] for n in ids)
    weights=torch.tensor([1/norm[i] if i in norm else 0 for i,*_ in rows])
    groups=[dict(params=prior.parameters(),lr=.015)]
    if mode!='vote':groups+=[dict(params=[p for p in m.parameters() if p.requires_grad]+[scale],lr=.001)]
    optim=torch.optim.AdamW(groups)
    for ep in range(8):
        for ix in trainids[torch.randperm(len(trainids))].split(48):
            loss=F.binary_cross_entropy_with_logits(margin(ix),target[ix],weight=weights[ix],reduction='sum')/weights[ix].sum()
            optim.zero_grad();loss.backward();optim.step()
    with torch.no_grad():values=torch.cat([margin(ix) for ix in torch.arange(len(rows)).split(128)]).numpy()
    state={k:v.detach() for k,v in m.named_parameters() if v.requires_grad} if mode!='vote' else {}
    state.update(vote_prior=prior.weight.detach(),scale=scale.detach())
    return values,state
def policy(values,subset,threshold,gate):
    predictions={}
    for i in subset:
        best=0;score=threshold
        for h,(j,k,a,b,same) in enumerate(idx[i]):
            if gate=='close' and abs(a-b)>1:continue
            if gate=='tie' and a!=b:continue
            val=values[start[i]+h]
            if val>score:best,score=j,val
        predictions[i]=best
    return predictions
def calibrate(values,cal):
    def key(tt):
        t,g=tt;z=compare(policy(values,cal,t,g))
        return z['qm'][0]-z['qm'][1],z['im'][0]-z['im'][1],-z['changed'],t
    return max([(t,g) for t in [0,.5,1,2,3,4,6,1000000] for g in ['tie','close','all']],key=key)
def run():
    cache=torch.load(path('diff' if arm=='augdiff' else 'noprobe' if arm=='augnoprobe' else arm),map_location='cpu',weights_only=True)
    stats={};params={}
    augmentation=(torch.load(path('augnoprobe' if arm=='augnoprobe' else 'aug'),map_location='cpu',weights_only=True),json.loads((H/'aug.json').read_text())) if arm in ('augdiff','augnoprobe') else None
    for mode in (('vote','contrast') if arm=='diff' else ('contrast',)):
        saved={k:{} for k in ['cal','raw','tie']}
        for fold in range(6):
            trainids=[i for i,(s,_,r) in enumerate(ROWS) if s=='train']
            c=(fold+1)%5 if fold<5 else 0
            tr={i for i in trainids if bucket(ROWS[i][2]['db'])!=c and (fold==5 or bucket(ROWS[i][2]['db'])!=fold)}
            cal=[i for i in trainids if bucket(ROWS[i][2]['db'])==c]
            test=[i for i in trainids if bucket(ROWS[i][2]['db'])==fold] if fold<5 else [i for i,(s,_,_) in enumerate(ROWS) if s=='dev']
            values,state=learn(cache,tr,mode,augmentation);t,g=calibrate(values,cal);params[mode+str(fold)]=[t,g]
            for tag,th,gate in [('cal',t,g),('raw',0,'all'),('tie',0,'tie')]:
                p=policy(values,test,th,gate);saved[tag].update(p)
            if fold==5:torch.save(state,H/f'{arm}_{mode}.pt')
        for k,p in saved.items():
            stats[mode+'_'+k]={sp:{ds:compare({i:j for i,j in p.items() if ROWS[i][:2]==(sp,ds)}) for ds in ('sparc','cosql')} for sp in ('train','dev')}
    (H/f'result_{arm}.json').write_text(json.dumps(dict(scores=stats,thresholds=params)))
if __name__=='__main__':run()
