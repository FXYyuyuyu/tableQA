"""Layer-wise Qwen3 inference, caching exact operands for final MLP down_proj LoRA."""
import json
import os
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding
from evidence import prompt
from score518 import contexts, load, swap
from pathlib import Path

MODEL = Path(os.environ.get('SELECTOR_MODEL','/data/fxy/models/qwen3-4b'))
CACHE = Path(os.environ.get('SELECTOR_CACHE','/tmp/e518_cache.pt'))


@torch.inference_mode()
def encode(rows):
    torch.set_num_threads(2)
    cfg = AutoConfig.from_pretrained(MODEL)
    cfg._attn_implementation = 'sdpa'
    tok = AutoTokenizer.from_pretrained(MODEL)
    weights = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    def tensor(name):
        with safe_open(MODEL/weights[name],framework='pt') as f:
            return f.get_tensor(name)
    tokens = []
    keys = []
    for i,changed in contexts(rows):
        r,prev = rows[i],rows[i-1]
        text = prompt(r,prev['alt_sql' if changed else 'sql'],swap(r))
        ids = tok.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True,
                                      enable_thinking=False,tokenize=True)
        assert len(ids)<cfg.max_position_embeddings
        tokens.append(ids)
        keys.append((i,changed))
    print('encoded prompts',len(tokens),'max tokens',max(map(len,tokens)),flush=True)
    embed = tensor('model.embed_tokens.weight')
    label_ids = [tok.encode(c,add_special_tokens=False) for c in 'AB']
    assert all(len(ids)==1 for ids in label_ids) and cfg.tie_word_embeddings
    head = torch.stack([embed[ids[0]] for ids in label_ids])
    norm = tensor('model.norm.weight')
    # Right padding is causally invisible at every real position.
    batches = []
    ordered = sorted(range(len(keys)), key=lambda k:len(tokens[k]))
    while ordered:
        n = min(len(ordered),16,max(1,900//len(tokens[ordered[0]])))
        while n>1 and n*len(tokens[ordered[n-1]])>900:
            n -= 1
        ids,ordered = ordered[:n],ordered[n:]
        lens = [len(tokens[k]) for k in ids]
        token_ids = torch.tensor([tokens[k]+[0]*(max(lens)-len(tokens[k])) for k in ids])
        batches.append((ids,lens,embed[token_ids]))
    rope = Qwen3RotaryEmbedding(cfg,device='cuda')
    xs = torch.empty(len(keys),cfg.intermediate_size,dtype=embed.dtype)
    ys = torch.empty(len(keys),cfg.hidden_size,dtype=embed.dtype)
    residuals = torch.empty_like(ys)
    for layer in range(cfg.num_hidden_layers):
        with torch.device('meta'):
            block = Qwen3DecoderLayer(cfg,layer)
        prefix = f'model.layers.{layer}.'
        block.load_state_dict({k:tensor(prefix+k).cuda() for k in block.state_dict()},assign=True)
        block.eval()
        last = layer==cfg.num_hidden_layers-1
        for ids,lens,cpu in batches:
            length = cpu.shape[1]
            # A few unabridged histories need multiple prefill chunks on the shared GPU.
            step = 128 if length>900 else length
            kv = DynamicCache() if step<length else None
            for start in range(0,length,step):
                end = min(start+step,length)
                h = cpu[:,start:end].cuda()
                pos = torch.arange(start,end,device='cuda')[None,:]
                capture_last = last and end==length
                if capture_last:
                    positions = [v-start-1 for v in lens]
                    def capture(module,args,out):
                        xs[ids] = args[0][range(len(ids)),positions].cpu()
                        ys[ids] = out[range(len(ids)),positions].cpu()
                    def residual(module,args):
                        residuals[ids] = args[0][range(len(ids)),positions].cpu()
                    hook = block.mlp.down_proj.register_forward_hook(capture)
                    skip = block.post_attention_layernorm.register_forward_pre_hook(residual)
                mask = None if not start else (torch.arange(end,device='cuda')[None,:]<=pos.T)[None,None]
                h = block(h,position_embeddings=rope(h,pos),past_key_values=kv,attention_mask=mask)
                if capture_last:
                    hook.remove()
                    skip.remove()
                    assert torch.equal(ys[ids]+residuals[ids],h[range(len(ids)),positions].cpu())
                if not last:
                    cpu[:,start:end].copy_(h)
                del h
            del kv
        del block
        print('layer',layer+1,'/',cfg.num_hidden_layers,flush=True)
    torch.save(dict(keys=keys,x=xs,h=ys,residual=residuals,head=head,norm=norm,eps=cfg.rms_norm_eps,layer=layer),CACHE)


if __name__=='__main__':
    encode(load())
