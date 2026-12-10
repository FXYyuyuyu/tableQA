"""Fit rank-eight low-rank weights inside Qwen3's last feed-forward block."""
import json
import math
import os
import torch
from torch import nn
from torch.nn import functional as F
from score518 import H, contexts, load, metrics, partition, replay, summary, swap


def main():
    torch.manual_seed(518)
    torch.set_num_threads(3)
    rows = load()
    databases = [{r['db'] for r in rows if partition(r)==p} for p in ('fit','cal','dev')]
    assert all(not a & b for i,a in enumerate(databases) for b in databases[i+1:])
    cache = torch.load(os.environ.get('SELECTOR_CACHE','/tmp/e518_cache.pt'),map_location='cpu',weights_only=True)
    keys = cache['keys']
    assert keys==list(contexts(rows)), 'Cached prompt identifiers differ from this corpus'
    x,h = cache['x'].float(),cache['h'].float()
    # The following is RMSNorm then the fixed difference of the two output-token rows.
    dtype = cache['h'].dtype
    residual = cache['residual']
    sign = torch.tensor([-1. if swap(rows[i]) else 1. for i,c in keys])
    a = nn.Linear(x.shape[1],8,bias=False)
    b = nn.Linear(8,h.shape[1],bias=False)
    nn.init.zeros_(b.weight)
    def margin(ids):
        v = ((h[ids]+b(a(x[ids]))).to(dtype)+residual[ids]).float()
        normalized = (v*torch.rsqrt(v.square().mean(-1,keepdim=True)+cache['eps'])).to(dtype)*cache['norm']
        logits = (normalized.float()@cache['head'].float().T).to(dtype).float()
        return sign[ids]*(logits[:,1]-logits[:,0])
    ids = torch.tensor([j for j,(i,c) in enumerate(keys) if partition(rows[i])=='fit' and rows[i]['execution_available']])
    labels = torch.zeros(len(keys))
    labels[ids] = torch.tensor([float(rows[keys[j][0]]['alt']) for j in ids])
    fixes = int(labels[ids].sum())
    keeps = len(ids)-fixes
    assert fixes and keeps
    # Effective mass of keep vs repair examples is 4:1, preserving every unique pair.
    weights = torch.where(labels==1,1/fixes,4/keeps)*len(ids)/5
    opt = torch.optim.AdamW([a.weight,b.weight],lr=0.0003)
    @torch.no_grad()
    def scores():
        values = margin(torch.arange(len(keys))).tolist()
        return {key:v for key,v in zip(keys,values) if rows[key[0]]['execution_available']}
    def repair_auc(scores, indices):
        # Fixed baseline history isolates pair discrimination from rollout effects.
        repairs = [scores[i,False] for i in indices if (i,False) in scores and not rows[i]['base'] and rows[i]['alt']]
        harms = [scores[i,False] for i in indices if (i,False) in scores and rows[i]['base'] and not rows[i]['alt']]
        wins = sum((x>y)+0.5*(x==y) for x in repairs for y in harms)
        return wins/(len(repairs)*len(harms)) if repairs and harms else None
    raw = scores()
    for epoch in range(8):
        for batch in ids[torch.randperm(len(ids))].split(32):
            loss = F.binary_cross_entropy_with_logits(margin(batch),labels[batch],weight=weights[batch])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([a.weight,b.weight],1.)
            opt.step()
    trained = scores()
    cal = [i for i,r in enumerate(rows) if partition(r)=='cal']
    def calibrate(s,harm_cost=2):
        best = None
        for threshold in sorted({float('inf'),0.,*(max(0.,v) for (i,c),v in s.items() if partition(rows[i])=='cal')}):
            m = metrics(rows,replay(rows,s,threshold),cal)
            criterion = (m['fix']-harm_cost*m['harm'],m['im_fix']-m['im_harm'],-m['changes'],threshold)
            if best is None or criterion>best[0]:
                best = criterion,threshold,m
        return best[1:]
    check_i = next(i for i,r in enumerate(rows) if partition(r)=='dev' and r.get('execution_available'))
    report = {}
    for name,s in [('frozen',raw),('lora',trained)]:
        threshold,cal_metrics = calibrate(s)
        unit,unit_cal = calibrate(s,harm_cost=1)
        picks = replay(rows,s,threshold)
        report[name] = dict(check=dict(i=check_i,margin=s[check_i,False]),threshold=threshold if math.isfinite(threshold) else 'abstain',cal=cal_metrics,
                            equal_cost=dict(threshold=unit if math.isfinite(unit) else 'abstain',
                                            cal=unit_cal,dev=summary(rows,s,unit)),
                            dev=summary(rows,s,threshold),uncalibrated=summary(rows,s,0),
                            auc={p:repair_auc(s,[i for i,r in enumerate(rows) if partition(r)==p])
                                 for p in ('fit','cal','dev')},
                            flips=[i for i,r in enumerate(rows) if picks[i] and partition(r)=='dev'])
    report['fit'] = dict(repair=fixes,keep=keeps,trainable=a.weight.numel()+b.weight.numel(),
                         databases=[len(d) for d in databases])
    # PEFT-compatible adapter, scale alpha/r = 1.
    from safetensors.torch import save_file
    from peft import LoraConfig
    adapter = H/'adapter'
    adapter.mkdir(exist_ok=True)
    layer = f"model.layers.{cache['layer']}.mlp.down_proj"
    LoraConfig(r=8,lora_alpha=8,target_modules=[layer],task_type='CAUSAL_LM',
               base_model_name_or_path=os.environ.get('SELECTOR_MODEL','/data/fxy/models/qwen3-4b'),
               inference_mode=True).save_pretrained(adapter)
    save_file({'base_model.model.'+layer+'.lora_'+k+'.weight':v.weight.detach()
               for k,v in [('A',a),('B',b)]},adapter/'adapter_model.safetensors')
    (H/'lora_results.json').write_text(json.dumps(report,indent=1))
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
