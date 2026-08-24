#!/usr/bin/env python3
"""Merge a QLoRA adapter into the base and save a standalone bf16 model for clean vllm serving
(eliminates any train/serve numerical mismatch — the merged model is just a normal model).

Usage: CUDA_VISIBLE_DEVICES=1 python src/experiments/e034_sft/merge_lora.py \
          --adapter src/runs/sft_b0 --out /data/fxy/models/sft_b0_merged
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = '/data/fxy/models/qwen3-8b'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gpu', action='store_true',
                    help='load base bf16 streamed to GPU (low CPU-RAM peak) instead of CPU')
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE)
    dm = {'': 0} if a.gpu else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map=dm,
                                                 low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f'merged -> {a.out}')


if __name__ == '__main__':
    main()
