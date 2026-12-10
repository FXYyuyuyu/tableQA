"""Exercise the ordinary Hugging Face + PEFT forward on one preselected dev turn."""
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from evidence import prompt
from score518 import H, load, swap


def main():
    torch.set_num_threads(4)
    model_path = os.environ.get('SELECTOR_MODEL','/data/fxy/models/qwen3-4b')
    rows = load()
    i = next(i for i,r in enumerate(rows) if r['split']=='dev' and r.get('execution_available'))
    row = rows[i]
    order = swap(row)
    text = prompt(row,rows[i-1]['sql'],order)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    ids = tokenizer.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True,
             enable_thinking=False,return_tensors='pt',return_dict=True)
    model = AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.bfloat16,
                attn_implementation='sdpa',low_cpu_mem_usage=True).eval()
    labels = [tokenizer.encode(x,add_special_tokens=False)[0] for x in 'AB']
    @torch.inference_mode()
    def margin(model):
        logits = model(**ids,use_cache=False,logits_to_keep=1).logits[0,-1,labels].float()
        return float(logits[1]-logits[0])*(-1 if order else 1)
    frozen = margin(model)
    print('HF baseline',i,frozen,flush=True)
    # The verifier can be launched concurrently with the experiment.
    deadline = time.monotonic()+3600
    while not (H/'lora_results.json').exists() and time.monotonic()<deadline:
        time.sleep(15)
    reference = json.loads((H/'lora_results.json').read_text())
    adapted = PeftModel.from_pretrained(model,H/'adapter').eval()
    score = margin(adapted)
    check = dict(i=i,device='cpu',frozen=frozen,lora=score)
    for name in ('frozen','lora'):
        assert reference[name]['check']['i']==i
        gpu_score = reference[name]['check']['margin']
        check[name+'_cached'] = gpu_score
        check[name+'_same_zero_threshold_decision'] = (gpu_score>0)==(check[name]>0)
        t = reference[name]['threshold']
        t = float('inf') if t=='abstain' else t
        check[name+'_same_decision'] = (gpu_score>t)==(check[name]>t)
    (H/'adapter_check.json').write_text(json.dumps(check,indent=1))
    print(check)


if __name__=='__main__':
    main()
