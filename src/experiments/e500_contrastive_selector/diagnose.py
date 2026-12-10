"""Sensitivity on the actual minority-correct and incumbent-correct validation pairs."""
from fit import *
from sklearn.metrics import roc_auc_score
index=json.loads((H/'pair_index.json').read_text())
def main():
    out={};picks={}
    for arm in ('noprobe','diff','augdiff','augnoprobe'):
        model=Ranker('lora')
        state=torch.load(H/f'{arm}_contrast.pt',weights_only=True)
        model.load_state_dict({k:v for k,v in state.items() if k not in ('vote_prior','scale')},strict=False)
        data=torch.load(path('noprobe' if arm in ('noprobe','augnoprobe') else 'diff'),weights_only=True)
        with torch.no_grad():scores=torch.cat([model(data,j) for j in torch.arange(len(data[0])).split(128)])
        for ds in ('sparc','cosql'):
            counts=collections.Counter();ys=[];margins=[]
            for i,(sp,d,r) in enumerate(ROWS):
                if sp!='dev' or d!=ds:continue
                high=0;chosen=0
                for j,k,a,b,s in index[i]:
                    if arm in ('noprobe','augnoprobe'):s=jsonidx[i][j-1][-1]
                    y=r['choices'][j]['y']
                    feat=torch.tensor([1,math.log1p(b)-math.log1p(a),a/7,b/7,s])
                    m=float(state['vote_prior'].flatten()@feat+state['scale']*(scores[k+1]-scores[k]))
                    if a==b and m>high:high=m;chosen=j
                    if y==r['base']:continue
                    ys.append(y);margins.append(m)
                    counts['positive' if y else 'negative']+=1
                    if m>0:counts['positive_accepted' if y else 'negative_accepted']+=1
                if arm=='augdiff' and chosen:picks[str(i)]=chosen
            out[arm+'_'+ds]=dict(counts=counts,auc=roc_auc_score(ys,margins))
    (H/'aug_dev_picks.json').write_text(json.dumps(picks))
    (H/'discrimination.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':
    jsonidx=json.loads((H/'pair_noprobe.json').read_text());main()
