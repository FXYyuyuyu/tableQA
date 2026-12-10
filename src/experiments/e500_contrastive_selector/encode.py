"""Cache sufficient statistics for exact last-layer value LoRA at CLS."""
import json,sys,math
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
H=Path(__file__).resolve().parent
MODEL='/data/fxy/models/cross-encoder-ms-marco-MiniLM-L-6-v2'
def dataset():
    return [(sp,ds,r) for sp in ['train','dev'] for ds in ['sparc','cosql'] for r in json.loads((H/f'{sp}_{ds}.json').read_text())]
def path(a):return Path('/tmp')/('e500_'+a+'.pt')
def encode(arm,comparisons=None):
    model=AutoModelForSequenceClassification.from_pretrained(MODEL).eval().cuda().half()
    tok=AutoTokenizer.from_pretrained(MODEL);ll=model.bert.encoder.layer[-1];sa=ll.attention.self
    rows=dataset(); texts=[]
    for _,_,r in rows:
        for c in r['choices']:
            q=r['q'][:360];sql=c['sql'][:600]
            if arm!='sql':q+=' Earlier: '+' / '.join(r['history'])[-240:]
            evidence='' if arm!='full' else c['evidence']+' . '
            tail='' if arm=='sql' else ' Previous SQL: '+r['prior'][:250]
            texts.append((q,evidence+sql+tail))
    if comparisons is not None:texts=comparisons
    hs=[];cs=[];ps=[];logits=[]
    with torch.inference_mode():
        for i in range(0,len(texts),8):
            t=tok(texts[i:i+8],padding=True,truncation='longest_first',max_length=192,return_tensors='pt').to('cuda')
            out=model(**t,output_hidden_states=True)
            h=out.hidden_states[-2];batch,n,dim=h.shape;heads=sa.num_attention_heads;d=dim//heads
            def project(layer):return layer(h).reshape(batch,n,heads,d).transpose(1,2)
            att=(project(sa.query)[:,:,:1]@project(sa.key).transpose(-1,-2))/math.sqrt(d)
            att=att.masked_fill(t.attention_mask[:,None,None,:]==0,-1e4).softmax(-1)
            ctx=(att@project(sa.value)).reshape(batch,dim)
            pooled=(att.squeeze(2)@h)
            hs.append(h[:,0].cpu());cs.append(ctx.cpu());ps.append(pooled.cpu());logits.append(out.logits.cpu().flatten())
    torch.save(tuple(torch.cat(x) for x in (hs,cs,ps,logits)),path(arm))
    print(arm,len(texts),flush=True)
if __name__=='__main__':encode(sys.argv[1])
