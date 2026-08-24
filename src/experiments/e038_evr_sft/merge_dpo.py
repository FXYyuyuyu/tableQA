import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
ap=argparse.ArgumentParser(); ap.add_argument('--adapter',required=True); ap.add_argument('--out',required=True)
a=ap.parse_args()
BASE='/data/fxy/models/b0_e2_merged'   # DPO LoRA sits on top of B0
tok=AutoTokenizer.from_pretrained(BASE)
m=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.bfloat16,device_map='cpu')
m=PeftModel.from_pretrained(m,a.adapter); m=m.merge_and_unload()
m.save_pretrained(a.out,safe_serialization=True); tok.save_pretrained(a.out)
print('merged DPO ->',a.out)
