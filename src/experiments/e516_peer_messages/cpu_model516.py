"""Greedy next-token A/B adjudication with locally loaded Qwen3-4B CPU weights."""
import os,sys,json,time
from pathlib import Path
import torch
from torch import nn
from transformers import AutoTokenizer,AutoModelForCausalLM
H=Path(__file__).resolve().parent
torch.set_num_threads(8);torch.set_num_interop_threads(1)
location='/data/fxy/models/qwen3-4b'
tok=AutoTokenizer.from_pretrained(location,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(location,local_files_only=True,torch_dtype=torch.float32,attn_implementation='sdpa').eval()
# Quantize blocks separately to avoid duplicating the full model in RAM.
for block in model.model.layers:
    torch.ao.quantization.quantize_dynamic(block,{nn.Linear},dtype=torch.qint8,inplace=True)
print('loaded',flush=True)
